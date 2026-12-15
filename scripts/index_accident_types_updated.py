"""
SIBI 사고유형 인덱스 보완 및 임베딩.
- accident_rules (216개 사고유형)을 기준으로 accident_type_index 누락 코드를 추가.
- 이미 기존 인덱스의 codes 배열에 들어있는 사고유형은 중복 생성하지 않음.
- embedding IS NULL인 인덱스 행만 OpenAI로 임베딩하여 갱신.
- 원래 인덱스 행을 삭제하거나 강제로 덮어쓰지 않음.

사용:
    python scripts/index_accident_types.py --dry-run
    python scripts/index_accident_types.py --apply --limit 5
    python scripts/index_accident_types.py --apply

주의: --apply는 DB에 행을 등록하고 OpenAI 임베딩 API를 호출하여 비용이 발생함.
"""
from __future__ import annotations

import argparse
import os
import time
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from supabase import create_client

ROOT = Path(__file__).resolve().parents[1]
MODEL = "text-embedding-3-large"
DIMENSIONS = 1536
MODEL_TAG = f"{MODEL}@{DIMENSIONS}"
BATCH_SIZE = 16
PAGE_SIZE = 500


def get_clients(need_openai: bool):
    """프로젝트 환경변수를 읽고 필요한 클라이언트 생성."""
    load_dotenv(ROOT / "env" / ".env")
    key = os.getenv("SUPABASE_SECRET_KEY") or os.getenv("SUPABASE_SERVICE_ROLE_KEY")
    if not key or key.startswith("sb_publishable_"):
        raise RuntimeError("서버용 SUPABASE_SECRET_KEY가 필요합니다.")
    if not os.getenv("SUPABASE_URL"):
        raise RuntimeError("SUPABASE_URL 환경변수가 없습니다.")
    sb = create_client(os.environ["SUPABASE_URL"], key)
    oa = None
    if need_openai:
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY 환경변수가 없습니다.")
        oa = OpenAI(api_key=os.environ["OPENAI_API_KEY"], max_retries=5)
    return sb, oa


def fetch_all(sb, table: str, columns: str, *, filters=None) -> list[dict]:
    """Supabase 기본 응답 행 제한을 넘어도 전체 레코드를 조회."""
    rows = []
    offset = 0
    while True:
        query = sb.table(table).select(columns)
        if filters:
            query = filters(query)
        batch = query.range(offset, offset + PAGE_SIZE - 1).execute().data or []
        rows.extend(batch)
        if len(batch) < PAGE_SIZE:
            break
        offset += PAGE_SIZE
    return rows


def category_for(corpus: str, code: str) -> str:
    """현재 PDF 코퍼스와 사고유형 코드 접두어로 카테고리 지정."""
    if corpus == "roundabout_2025" or code.startswith("회전-"):
        return "자동차-자동차"
    if code.startswith("보"):
        return "자동차-보행자"
    if code.startswith("거"):
        return "자동차-자전거"
    if code.startswith("차"):
        return "자동차-자동차"
    raise ValueError(f"알 수 없는 사고유형 코드: {corpus}:{code}")


def build_search_text(record: dict) -> str:
    """검수 완료된 사고 규칙에서 유사 사고 분류용 검색 텍스트 생성.

    기본 비율의 숫자는 검색에 필수적이지 않으므로 여기서는 조건 의미를 우선 기록.
    정확한 수치 계산에는 accident_rules.rule JSON을 사용한다.
    """
    rule = record["rule"]
    lines = [
        f"사고유형: {record['accident_code']}",
        f"제목: {rule.get('title', '')}",
        f"사고 분류: {category_for(record['corpus'], record['accident_code'])}",
    ]
    participants = [str(x).strip() for x in (rule.get("participants") or []) if str(x).strip()]
    if participants:
        lines.append("사고 당사자 및 진행 상황: " + " / ".join(participants))
    scenarios = list(dict.fromkeys(
        str(f["scenario"]).strip()
        for f in (rule.get("base_fault") or [])
        if isinstance(f, dict) and f.get("scenario")
    ))
    if scenarios:
        lines.append("조건별 사고 상황: " + " / ".join(scenarios))
    return "\n".join(lines)


def build_missing_rows(rules: list[dict], indexed_rows: list[dict]) -> list[dict]:
    """기존 codes 배열 전체를 고려하여 누락된 사고유형만 신규 행 생성."""
    indexed = set()
    used_keys = set()
    for item in indexed_rows:
        corpus = item["corpus"]
        used_keys.add((corpus, item["chunk_id"]))
        for code in item.get("codes") or []:
            indexed.add((corpus, str(code)))

    result = []
    seen_rule_keys = set()
    for rec in rules:
        corpus, code = rec["corpus"], rec["accident_code"]
        key = (corpus, code)
        if key in seen_rule_keys:
            raise ValueError(f"accident_rules 중복 코드: {key}")
        seen_rule_keys.add(key)
        if key in indexed:
            continue
        # 기존 인덱스의 chunk_id와 충돌하지 않는, 사고유형 전용 식별자.
        chunk_id = f"{corpus}__{code}"
        if (corpus, chunk_id) in used_keys:
            raise ValueError(f"새 chunk_id 충돌: {corpus}/{chunk_id}")
        used_keys.add((corpus, chunk_id))
        result.append({
            "corpus": corpus,
            "chunk_id": chunk_id,
            "codes": [code],
            "title": f"[{code}] {rec['rule'].get('title') or code}",
            "category": category_for(corpus, code),
            "search_text": build_search_text(rec),
        })
    return result


def add_missing_rows(sb, missing: list[dict]):
    """누락 행만 등록. UNIQUE(corpus,chunk_id) 충돌 시 오류를 발생시켜 확인."""
    for start in range(0, len(missing), BATCH_SIZE):
        batch = missing[start:start + BATCH_SIZE]
        # 이미 존재하는 행을 의도치 않게 변경하지 않으므로 INSERT 사용.
        sb.table("accident_type_index").insert(batch).execute()
        print(f"[신규 등록] {min(start + BATCH_SIZE, len(missing))}/{len(missing)}")


def embed_missing(sb, oa, limit: int | None = None):
    """기존 행을 포함해 embedding이 비어 있는 행만 벡터 생성."""
    todo = fetch_all(
        sb,
        "accident_type_index",
        "corpus,chunk_id,codes,title,category,search_text",
        filters=lambda q: q.is_("embedding", "null").order("corpus").order("chunk_id"),
    )
    if limit is not None:
        todo = todo[:limit]
    print(f"임베딩할 행: {len(todo)}개")
    for start in range(0, len(todo), BATCH_SIZE):
        batch = todo[start:start + BATCH_SIZE]
        texts = [item.get("search_text") for item in batch]
        if not all(isinstance(t, str) and t.strip() for t in texts):
            raise ValueError("search_text가 빈 행이 있어 임베딩을 중단합니다.")
        t0 = time.time()
        response = oa.embeddings.create(model=MODEL, input=texts, dimensions=DIMENSIONS)
        vectors = [x.embedding for x in sorted(response.data, key=lambda x: x.index)]
        if len(vectors) != len(batch) or any(len(v) != DIMENSIONS for v in vectors):
            raise ValueError("임베딩 벡터 개수/차원이 일치하지 않습니다.")
        payload = [
            {**item, "embedding": v, "embedding_model": MODEL_TAG}
            for item, v in zip(batch, vectors)
        ]
        sb.table("accident_type_index").upsert(
            payload, on_conflict="corpus,chunk_id"
        ).execute()
        print(f"[임베딩] {min(start + BATCH_SIZE, len(todo))}/{len(todo)} ({time.time()-t0:.1f}s)")


def main():
    ap = argparse.ArgumentParser(description="사고유형 검색 인덱스 누락 보완 + 임베딩")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="조회와 누락 계산만 수행 (쓰기/API 비용 없음)")
    mode.add_argument("--apply", action="store_true", help="누락 행 등록 및 미임베딩 행 임베딩")
    ap.add_argument("--limit", type=int, help="테스트용 최대 신규 등록 및 임베딩 행 수")
    args = ap.parse_args()
    if args.limit is not None and args.limit <= 0:
        ap.error("--limit 값은 1 이상이어야 합니다.")

    sb, oa = get_clients(need_openai=args.apply)
    rules = fetch_all(sb, "accident_rules", "corpus,accident_code,rule")
    existing = fetch_all(sb, "accident_type_index", "corpus,chunk_id,codes")
    missing = build_missing_rows(rules, existing)

    print(f"accident_rules 사고유형: {len(rules)}개")
    print(f"기존 인덱스 행: {len(existing)}개")
    print(f"누락된 사고유형: {len(missing)}개")
    by_corpus = defaultdict(int)
    for row in missing:
        by_corpus[row["corpus"]] += 1
    for corpus, count in sorted(by_corpus.items()):
        print(f"  {corpus}: {count}개")
    for row in missing[:10]:
        print(f"  예: {row['corpus']} / {row['codes'][0]}")

    if args.dry_run:
        print("\n[dry-run] DB 변경 및 OpenAI API 호출 없음")
        return

    selected = missing if args.limit is None else missing[:args.limit]
    if selected:
        add_missing_rows(sb, selected)
    else:
        print("신규 등록할 행 없음")
    # 참고: --limit 옵션은 테스트에 사용하는 신규 행 수와 임베딩 행 수를 각각 제한.
    embed_missing(sb, oa, args.limit)
    print("\n완료. 전체 코드 커버리지와 임베딩 상태는 DB SQL로 확인하세요.")


if __name__ == "__main__":
    main()
