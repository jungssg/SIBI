"""
SIBI: rag/chunks_v2 의 280개 검색 청크를 public.rag_chunks_v2에 임베딩/적재.

    python scripts/index_rag_v2.py --dry-run
    python scripts/index_rag_v2.py --limit 5
    python scripts/index_rag_v2.py

- 기존 rag_chunks / accident_type_index / accident_rules는 수정하지 않음.
- (corpus, chunk_id) 기준 UPSERT, 동일 텍스트+모델의 기존 임베딩 재사용.
- 상대경로는 스크립트 위치를 기준으로 계산.
- OpenAI API는 --dry-run에서 호출하지 않음.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLE = "rag_chunks_v2"
MODEL = "text-embedding-3-large"
DIMENSIONS = 1536
MODEL_TAG = f"{MODEL}@{DIMENSIONS}"
INPUT_FILES = {
    "common_2023": ROOT / "rag/chunks_v2/common_2023/chunks_v2.jsonl",
    "roundabout_2025": ROOT / "rag/chunks_v2/roundabout_2025/chunks_v2.jsonl",
}
DIRECT_FIELDS = {
    "title", "doc_type", "category", "codes", "priority", "section_path",
    "pdf_pages", "printed_pages", "source", "url", "text", "char_count",
}


def clean_str(value):
    if value is None:
        return None
    if isinstance(value, str):
        return value.replace("\x00", "").strip() or None
    return str(value)


def to_db_row(rec: dict, corpus: str, line: int) -> dict:
    """chunks_v2.jsonl 한 행을 기존 rag_chunks 호환 형식으로 변환."""
    rid = str(rec.get("id") or "").strip()
    content = (rec.get("text") or "").replace("\x00", "")
    if not rid or not content.strip():
        raise ValueError(f"{corpus} {line}행: id 또는 text 누락")
    if rec.get("corpus") not in (None, corpus):
        raise ValueError(f"{corpus} {line}행: corpus 충돌: {rec['corpus']}")
    role = rec.get("chunk_role")
    if role not in {"general", "accident_rule", "shared_context"}:
        raise ValueError(f"{corpus} {line}행: 알 수 없는 chunk_role: {role}")
    codes = rec.get("codes") or []
    related = rec.get("related_chunk_ids") or []
    if not isinstance(codes, list) or not isinstance(related, list):
        raise ValueError(f"{corpus} {line}행: codes/related_chunk_ids는 배열이어야 합니다")
    if role == "accident_rule" and len(codes) != 1:
        raise ValueError(f"{corpus} {line}행: 사고유형별 청크 codes는 한 개여야 합니다")
    if role != "accident_rule" and codes:
        raise ValueError(f"{corpus} {line}행: 일반/공동 근거 청크의 codes는 비어 있어야 합니다")
    section = rec.get("section_path") or []
    if not isinstance(section, list):
        raise ValueError(f"{corpus} {line}행: section_path는 배열이어야 합니다")
    # 저장할 수 있는 명시적인 컬럼을 제외한 필드들은 extra에 보관.
    extra = {
        k: v for k, v in rec.items()
        if k not in DIRECT_FIELDS and k not in {"id", "corpus"}
    }
    # 직접 컬럼에 담지 않은 필드를 유실하지 않고 보관.
    return {
        "corpus": corpus,
        "chunk_id": rid,
        "title": clean_str(rec.get("title")),
        "doc_type": clean_str(rec.get("doc_type")),
        "category": clean_str(rec.get("category")),
        "codes": [str(c) for c in codes],
        "priority": clean_str(rec.get("priority")),
        "section_path": [str(s) for s in section],
        "pdf_pages": clean_str(rec.get("pdf_pages")),
        "printed_pages": clean_str(rec.get("printed_pages")),
        "source": clean_str(rec.get("source")),
        "url": clean_str(rec.get("url")),
        "extra": extra,
        "text": content,
        "char_count": len(content),
    }


def load_all(selected: list[str]) -> dict[str, list[dict]]:
    loaded = {}
    unique_keys = set()
    for corpus in selected:
        path = INPUT_FILES[corpus]
        if not path.is_file():
            raise FileNotFoundError(f"생성된 chunks_v2 JSONL이 없습니다: {path}")
        rows = []
        for no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            row = to_db_row(record, corpus, no)
            key = (corpus, row["chunk_id"])
            if key in unique_keys:
                raise ValueError(f"중복된 청크 ID: {key}")
            unique_keys.add(key)
            rows.append(row)
        loaded[corpus] = rows
    # 공동 근거 연결 대상 누락 검증 (전체 2개 코퍼스를 읽은 경우만)
    if set(selected) == set(INPUT_FILES):
        for corpus, rows in loaded.items():
            for row in rows:
                for rid in row["extra"].get("related_chunk_ids") or []:
                    if (corpus, rid) not in unique_keys:
                        raise ValueError(f"공동 근거 연결 대상 없음: {row['chunk_id']} → {rid}")
    return loaded


def load_env(path: str | None) -> None:
    from dotenv import load_dotenv
    file = Path(path).expanduser().resolve() if path else ROOT / "env/.env"
    if not file.is_file() and path is None:
        file = ROOT / ".env"
    if file.is_file():
        load_dotenv(file, override=False)
        print(f"환경변수 파일: {file}")


def fetch_existing(sb, corpus: str) -> dict[str, tuple[str, str]]:
    """이미 정상 임베딩이 있는 행만 조회. 그 외는 새로 처리."""
    existing = {}
    start, batch_size = 0, 500
    while True:
        response = (
            sb.table(TABLE)
            .select("chunk_id,text,embedding_model")
            .eq("corpus", corpus)
            .not_.is_("embedding", "null")
            .range(start, start + batch_size - 1)
            .execute()
        )
        items = response.data or []
        for item in items:
            existing[item["chunk_id"]] = (item["text"], item["embedding_model"])
        if len(items) < batch_size:
            break
        start += batch_size
    return existing


def embed(client, texts: list[str]) -> list[list[float]]:
    response = client.embeddings.create(model=MODEL, dimensions=DIMENSIONS, input=texts)
    vectors = [x.embedding for x in sorted(response.data, key=lambda x: x.index)]
    if len(vectors) != len(texts) or any(len(v) != DIMENSIONS for v in vectors):
        raise RuntimeError("임베딩 개수 또는 벡터 차원이 올바르지 않습니다")
    return vectors


def main():
    parser = argparse.ArgumentParser(description="SIBI chunks_v2 → Supabase rag_chunks_v2")
    parser.add_argument("--dry-run", action="store_true", help="JSONL 검사만 수행, API/DB 호출 없음")
    parser.add_argument("--limit", type=int, default=None, help="전체 목록에서 처음 N개만 적재")
    parser.add_argument("--batch-size", type=int, default=8, help="임베딩 요청당 청크 수 (기본 8)")
    parser.add_argument("--corpus", choices=INPUT_FILES.keys(), action="append", help="선택 코퍼스만 처리")
    parser.add_argument("--env-file", type=str, help="환경변수 파일 경로")
    parser.add_argument("--force", action="store_true", help="동일 본문도 재임베딩 (비용 발생)")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit는 1 이상이어야 합니다")
    if args.batch_size < 1:
        parser.error("--batch-size는 1 이상이어야 합니다")
    selected = list(dict.fromkeys(args.corpus or list(INPUT_FILES)))
    loaded = load_all(selected)
    for corpus, rows in loaded.items():
        roles = Counter(x["extra"]["chunk_role"] for x in rows)
        print(f"[{corpus}] 입력 {len(rows)}개 / 역할 {dict(roles)}")
    print("입력 파일 검증: OK")
    all_rows = [x for corpus in selected for x in loaded[corpus]]
    if len(selected) == 2 and len(all_rows) != 280:
        print(f"[주의] 예상 280개와 다릅니다: {len(all_rows)}개")
    if args.limit is not None:
        all_rows = all_rows[:args.limit]
    print(f"이번 실행 대상: {len(all_rows)}개")
    if args.dry_run:
        print("[DRY RUN] DB 및 OpenAI 호출 없이 종료")
        return
    load_env(args.env_file)
    key = os.getenv("SUPABASE_SECRET_KEY") or os.getenv("SUPABASE_SERVICE_ROLE_KEY")
    if not os.getenv("OPENAI_API_KEY") or not os.getenv("SUPABASE_URL") or not key:
        raise RuntimeError("OPENAI_API_KEY, SUPABASE_URL, SUPABASE_SECRET_KEY 환경변수를 확인하세요")
    if key.startswith("sb_publishable_"):
        raise RuntimeError("SUPABASE_SECRET_KEY에 publishable 키를 사용하면 안 됩니다")
    from openai import OpenAI
    from supabase import create_client
    client = OpenAI(max_retries=5)
    sb = create_client(os.environ["SUPABASE_URL"], key)
    existing_by_corpus = {corpus: fetch_existing(sb, corpus) for corpus in selected}
    todo = [x for x in all_rows if args.force or existing_by_corpus[x["corpus"]].get(x["chunk_id"]) != (x["text"], MODEL_TAG)]
    print(f"이미 정상 임베딩이 있어 SKIP: {len(all_rows)-len(todo)}개")
    print(f"새로 임베딩 및 적재: {len(todo)}개")
    completed = 0
    for i in range(0, len(todo), args.batch_size):
        batch = todo[i:i + args.batch_size]
        start = time.monotonic()
        vectors = embed(client, [r["text"] for r in batch])
        payload = [{**r, "embedding": v, "embedding_model": MODEL_TAG} for r,v in zip(batch, vectors)]
        sb.table(TABLE).upsert(payload, on_conflict="corpus,chunk_id").execute()
        completed += len(batch)
        print(f"[OK] {completed}/{len(todo)} / {time.monotonic()-start:.1f}초")
    print("\n=== v2 적재 완료 ===")
    for corpus in selected:
        res = sb.table(TABLE).select("pk", count="exact").eq("corpus", corpus).not_.is_("embedding", "null").limit(1).execute()
        print(f"{corpus}: 임베딩된 DB 행 {res.count}개")
    print("기존 rag_chunks 및 accident_type_index 테이블은 수정하지 않았습니다.")


if __name__ == "__main__":
    main()
