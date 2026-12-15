"""SIBI 사고유형 벡터 인덱스 v2 생성/갱신.

기존 accident_type_index, rag_chunks, rag_chunks_v2, accident_rules는 변경하지 않습니다.
accident_rules의 사고유형별 규칙과 rag_chunks_v2의 사고유형별 청크를 검증하여
accident_type_index_v2에 사고유형별 정확히 한 행을 적재합니다.

실행 (프로젝트 루트):
    python scripts/index_accident_types.py --dry-run
    python scripts/index_accident_types.py --apply --limit 5
    python scripts/index_accident_types.py --apply

OpenAI API 비용은 --apply에서 새/변경 검색 텍스트를 임베딩할 때만 발생합니다.
환경변수: env/.env 또는 .env 에 OPENAI_API_KEY, SUPABASE_URL, SUPABASE_SECRET_KEY
필요 패키지: openai, supabase, python-dotenv
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
TARGET_TABLE = "accident_type_index_v2"
RULE_TABLE = "accident_rules"
CHUNK_TABLE = "rag_chunks_v2"
MODEL = "text-embedding-3-large"
DIMENSIONS = 1536
MODEL_TAG = f"{MODEL}@{DIMENSIONS}"
PAGE_SIZE = 500
DEFAULT_BATCH_SIZE = 8
EXPECTED_RULE_COUNT = 216
EXPECTED_COUNTS = {"common_2023": 201, "roundabout_2025": 15}


def load_environment(explicit_path: str | None) -> None:
    """명시적으로 선택한 .env를 우선 적용 (OS에 남은 오래된 API 키 방지)."""
    from dotenv import load_dotenv

    paths = ([Path(explicit_path).expanduser()] if explicit_path else
             [ROOT / "env" / ".env", ROOT / ".env"])
    for path in paths:
        if path.is_file():
            load_dotenv(dotenv_path=path, override=True)
            print(f"환경변수 파일: {path.resolve()}")
            return
    if explicit_path:
        raise FileNotFoundError(f"지정한 환경변수 파일이 없습니다: {explicit_path}")
    print("환경변수 파일 없음: 시스템 환경변수 사용")


def connect_supabase():
    from supabase import create_client
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_SECRET_KEY") or os.getenv("SUPABASE_SERVICE_ROLE_KEY")
    if not url or not key:
        raise RuntimeError("SUPABASE_URL 및 SUPABASE_SECRET_KEY 환경변수가 필요합니다.")
    if key.startswith("sb_publishable_"):
        raise RuntimeError("publishable 키가 아닌 서버 전용 SECRET 키가 필요합니다.")
    return create_client(url, key)


def fetch_all(sb, table: str, columns: str, *, not_null_embedding: bool = False) -> list[dict]:
    """PostgREST 기본 응답 건수 제한을 피해 모든 행을 페이지별 조회."""
    result = []
    start = 0
    while True:
        query = sb.table(table).select(columns).order("corpus").order(
            "chunk_id" if table != RULE_TABLE else "accident_code"
        )
        if not_null_embedding:
            query = query.not_.is_("embedding", "null")
        page = query.range(start, start + PAGE_SIZE - 1).execute().data or []
        result.extend(page)
        if len(page) < PAGE_SIZE:
            break
        start += PAGE_SIZE
    return result


def clean(value) -> str:
    return str(value).strip() if value is not None else ""


def make_search_text(rule_row: dict, chunk_row: dict) -> str:
    """사고유형 분류용 텍스트. 과실 수치 자체는 accident_rules에서 조회한다."""
    rule = rule_row["rule"]
    code = rule_row["accident_code"]
    participants = rule.get("participants") or []
    scenarios = list(dict.fromkeys(
        clean(item.get("scenario"))
        for item in (rule.get("base_fault") or [])
        if isinstance(item, dict) and clean(item.get("scenario"))
    ))
    section = chunk_row.get("section_path") or []
    if isinstance(section, str):
        section = [section]
    lines = [
        f"사고유형 코드: {code}",
        f"사고유형 제목: {clean(rule.get('title')) or clean(chunk_row.get('title'))}",
        f"사고 구분: {clean(chunk_row.get('category'))}",
    ]
    if section:
        lines.append("사고 분류 경로: " + " > ".join(clean(s) for s in section if clean(s)))
    if participants:
        lines.append("사고 당사자 및 상황: " + " / ".join(clean(p) for p in participants if clean(p)))
    if scenarios:
        lines.append("조건별 사고 상황: " + " / ".join(scenarios))
    return "\n".join(lines)


def build_rows(rules: list[dict], chunks: list[dict], *, strict_counts: bool) -> list[dict]:
    """누락/중복/유형 불일치가 하나라도 있으면 적재 전에 중단."""
    if strict_counts:
        counts = Counter(r["corpus"] for r in rules)
        if len(rules) != EXPECTED_RULE_COUNT or dict(counts) != EXPECTED_COUNTS:
            raise ValueError(
                f"사고유형 수가 예상과 다릅니다: 총 {len(rules)}, {dict(counts)}; "
                f"예상 총 {EXPECTED_RULE_COUNT}, {EXPECTED_COUNTS}"
            )

    chunk_by_key = {}
    for chunk in chunks:
        key = (chunk["corpus"], chunk["chunk_id"])
        if key in chunk_by_key:
            raise ValueError(f"rag_chunks_v2 청크 키 중복: {key}")
        chunk_by_key[key] = chunk

    seen_rules = set()
    rows = []
    errors = []
    for item in rules:
        corpus, code = item["corpus"], item["accident_code"]
        key = (corpus, code)
        if key in seen_rules:
            errors.append(f"중복 사고유형: {key}")
            continue
        seen_rules.add(key)
        rule = item.get("rule")
        if not isinstance(rule, dict) or rule.get("accident_code") != code:
            errors.append(f"규칙 내부 사고유형 코드 불일치: {key}")
            continue
        if item.get("validation_status") != "PASS":
            errors.append(f"검수 미완료 규칙: {key}, {item.get('validation_status')}")
            continue

        # 공동 근거 / 일반 청크가 아닌 사고유형 전용 청크만 참조.
        chunk_id = f"{corpus}__{code}"
        chunk = chunk_by_key.get((corpus, chunk_id))
        if not chunk:
            errors.append(f"rag_chunks_v2에 FK 대상 청크가 없음: {corpus}/{chunk_id}")
            continue
        extra = chunk.get("extra") or {}
        if extra.get("chunk_role") != "accident_rule":
            errors.append(f"사고유형 전용 청크가 아님: {corpus}/{chunk_id}")
            continue
        if chunk.get("codes") != [code]:
            errors.append(f"사고유형 코드 배열 불일치: {chunk_id} / {chunk.get('codes')}")
            continue
        if extra.get("rule_key") != f"{corpus}:{code}":
            errors.append(f"rule_key 불일치: {chunk_id}")
            continue
        title = clean(chunk.get("title")) or f"[{code}] {clean(rule.get('title'))}"
        search_text = make_search_text(item, chunk)
        if not title or not search_text.strip():
            errors.append(f"제목 또는 검색 본문이 비어 있음: {chunk_id}")
            continue
        rows.append({
            "corpus": corpus,
            "chunk_id": chunk_id,
            "codes": [code],
            "title": title,
            "category": chunk.get("category"),
            "search_text": search_text,
        })

    if errors:
        examples = "\n".join(" - " + e for e in errors[:20])
        raise ValueError(f"원본/대상 연결 검증 실패 {len(errors)}건:\n{examples}")
    return rows


def plan(rows: list[dict], existing: list[dict], embedded: list[dict], force: bool):
    old_by_key = {(r["corpus"], r["chunk_id"]): r for r in existing}
    embedded_keys = {(r["corpus"], r["chunk_id"]) for r in embedded}
    to_embed, skipped = [], 0
    for row in rows:
        key = (row["corpus"], row["chunk_id"])
        old = old_by_key.get(key)
        # 검색 본문이 달라졌다면 기존 임베딩을 재사용하지 않는다.
        if (not force and old and key in embedded_keys
                and old.get("search_text") == row["search_text"]
                and old.get("embedding_model") == MODEL_TAG
                and old.get("title") == row["title"]
                and old.get("category") == row["category"]
                and old.get("codes") == row["codes"]):
            skipped += 1
        else:
            to_embed.append(row)
    return to_embed, skipped


def embed_batch(oa, texts: list[str]) -> list[list[float]]:
    response = oa.embeddings.create(model=MODEL, dimensions=DIMENSIONS, input=texts)
    vectors = [d.embedding for d in sorted(response.data, key=lambda d: d.index)]
    if len(vectors) != len(texts) or any(len(v) != DIMENSIONS for v in vectors):
        raise RuntimeError("OpenAI 임베딩 결과 건수/차원이 맞지 않습니다.")
    return vectors


def main() -> None:
    parser = argparse.ArgumentParser(description="SIBI 사고유형 벡터 인덱스 v2 적재")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="조회/검증만 진행, API 비용 및 DB 변경 없음")
    mode.add_argument("--apply", action="store_true", help="v2 인덱스 임베딩 및 UPSERT 실행")
    parser.add_argument("--limit", type=int, help="임베딩/적재할 최대 행 수 (테스트용)")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--env-file", help=".env 파일 명시")
    parser.add_argument("--force", action="store_true", help="v2의 기존 정상 임베딩도 다시 생성")
    parser.add_argument("--allow-count-mismatch", action="store_true",
                        help="전체 216개 규칙 수 검사를 생략 (특수 환경용)")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 값은 1 이상이어야 합니다.")
    if args.batch_size < 1 or args.batch_size > 64:
        parser.error("--batch-size는 1~64여야 합니다.")
    if args.force and args.dry_run:
        parser.error("--force는 --apply에서만 사용 가능합니다.")

    load_environment(args.env_file)
    sb = connect_supabase()

    rules = fetch_all(sb, RULE_TABLE,
                      "corpus,accident_code,validation_status,rule")
    chunks = fetch_all(sb, CHUNK_TABLE,
                       "corpus,chunk_id,codes,title,category,section_path,extra")
    existing = fetch_all(sb, TARGET_TABLE,
                         "corpus,chunk_id,codes,title,category,search_text,embedding_model")
    embedded = fetch_all(sb, TARGET_TABLE, "corpus,chunk_id", not_null_embedding=True)

    rows = build_rows(rules, chunks, strict_counts=not args.allow_count_mismatch)
    todo, skipped = plan(rows, existing, embedded, force=args.force)
    print("\n=== 사고유형 v2 인덱스 현황 ===")
    print(f"사고유형 규칙: {len(rules)}개")
    print(f"v2 RAG 청크: {len(chunks)}개")
    print(f"v2 인덱스 기존 행: {len(existing)}개")
    print(f"정상 임베딩 SKIP: {skipped}개")
    print(f"신규/변경 임베딩 대상: {len(todo)}개")
    for corpus, n in sorted(Counter(r["corpus"] for r in rows).items()):
        print(f"  {corpus}: {n}개")
    if todo:
        print("대상 예시:", ", ".join(r["chunk_id"] for r in todo[:5]))
    if args.dry_run:
        print("\n[dry-run] DB 쓰기 및 OpenAI API 호출 없음")
        return

    if not todo:
        print("모든 사고유형이 최신 상태입니다. 추가 작업 없음.")
        return

    from openai import OpenAI
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY 환경변수가 필요합니다.")
    oa = OpenAI(api_key=api_key, max_retries=5)
    selected = todo[:args.limit] if args.limit else todo
    for start in range(0, len(selected), args.batch_size):
        batch = selected[start:start + args.batch_size]
        began = time.monotonic()
        vectors = embed_batch(oa, [r["search_text"] for r in batch])
        payload = [
            {**row, "embedding": vector, "embedding_model": MODEL_TAG}
            for row, vector in zip(batch, vectors)
        ]
        sb.table(TARGET_TABLE).upsert(payload, on_conflict="corpus,chunk_id").execute()
        print(f"[v2 적재] {min(start + len(batch), len(selected))}/{len(selected)} "
              f"({time.monotonic() - began:.1f}초)")

    # 최종 현재 저장 행 수 확인. --limit이면 나머지는 다음 실행에 이어서 적재.
    result = sb.table(TARGET_TABLE).select("pk", count="exact").limit(1).execute()
    print(f"\n완료: 이번 실행 {len(selected)}개, 현재 v2 인덱스 총 {result.count}개")
    if args.limit:
        print("테스트 적재 모드입니다. 전체 적재는 --apply만 실행하세요.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n[오류] {exc}", file=sys.stderr)
        raise SystemExit(1)
