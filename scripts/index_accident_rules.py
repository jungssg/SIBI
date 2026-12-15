"""
검수된 accident_rules.jsonl -> Supabase public.accident_rules 적재.

실행:
  python scripts/index_accident_rules.py --dry-run
  python scripts/index_accident_rules.py --limit 5
  python scripts/index_accident_rules.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "rag" / "chunks_v2" / "accident_rules.jsonl"
TABLE = "accident_rules"
CORPORA = {"common_2023", "roundabout_2025"}
REQUIRED = {
    "corpus", "accident_code", "rule_key", "origin_chunk_id",
    "pdf_page", "vision_json", "validation_status", "rule",
}
RULE_FIELDS = ("accident_code", "title", "participants", "base_fault", "adjustments", "uncertainties")


def parse_jsonl(path: Path) -> list[dict]:
    """JSONL 전체를 먼저 검증한다. 오류가 있으면 DB 요청 전에 중단한다."""
    if not path.is_file():
        raise FileNotFoundError(f"입력 JSONL 파일이 없습니다: {path}")
    rows: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for line_no, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            rec = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no} JSON 파싱 실패: {exc}") from exc
        if not isinstance(rec, dict):
            raise ValueError(f"{line_no}행: JSON 객체가 아닙니다")
        missing = REQUIRED - rec.keys()
        if missing:
            raise ValueError(f"{line_no}행: 필수 필드 누락 {sorted(missing)}")
        # 생성 컬럼(title, base_fault 등)은 DB에 직접 INSERT하지 않는다.
        rec = {name: rec[name] for name in REQUIRED}
        corpus, code = rec["corpus"], rec["accident_code"]
        if corpus not in CORPORA or not isinstance(code, str) or not code.strip():
            raise ValueError(f"{line_no}행: 잘못된 corpus/accident_code: {corpus!r}, {code!r}")
        if rec["rule_key"] != f"{corpus}:{code}":
            raise ValueError(f"{line_no}행: rule_key 불일치 ({rec['rule_key']})")
        key = (corpus, code)
        if key in seen:
            raise ValueError(f"{line_no}행: 중복 사고유형 {key}")
        seen.add(key)
        if not isinstance(rec["pdf_page"], int) or rec["pdf_page"] < 1:
            raise ValueError(f"{line_no}행: PDF 페이지 번호가 잘못됨")
        if not all(isinstance(rec[f], str) and rec[f] for f in ("origin_chunk_id", "vision_json", "validation_status")):
            raise ValueError(f"{line_no}행: 출처/검증 정보 누락")
        if rec["validation_status"] != "PASS":
            raise ValueError(f"{line_no}행: 검증 상태가 PASS가 아님: {rec['validation_status']}")
        rule = rec["rule"]
        if not isinstance(rule, dict) or rule.get("accident_code") != code:
            raise ValueError(f"{line_no}행: rule.accident_code 불일치")
        for f in RULE_FIELDS:
            if f not in rule:
                raise ValueError(f"{line_no}행: rule.{f} 누락")
        for f in ("participants", "base_fault", "adjustments", "uncertainties"):
            if not isinstance(rule[f], list):
                raise ValueError(f"{line_no}행: rule.{f}가 배열이 아님")
        if not rule["base_fault"]:
            raise ValueError(f"{line_no}행: 기본 과실비율 정보 없음")
        rows.append(rec)
    if not rows:
        raise ValueError("적재할 JSONL 데이터가 없습니다")
    return rows


def load_credentials(env_file: str | None) -> tuple[str, str]:
    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise RuntimeError("python-dotenv 설치 필요: pip install python-dotenv") from exc
    if env_file:
        path = Path(env_file).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"환경변수 파일이 없습니다: {path}")
        load_dotenv(path, override=False)
    else:
        for path in (ROOT / "env" / ".env", ROOT / ".env"):
            if path.is_file():
                load_dotenv(path, override=False)
                break
    url = os.getenv("SUPABASE_URL", "").strip()
    key = (os.getenv("SUPABASE_SECRET_KEY") or os.getenv("SUPABASE_SERVICE_ROLE_KEY") or "").strip()
    if not url or not key:
        raise RuntimeError("SUPABASE_URL / SUPABASE_SECRET_KEY 환경변수를 확인하세요")
    if key.startswith(("sb_publishable_", "eyJ")) and key == os.getenv("SUPABASE_ANON_KEY"):
        raise RuntimeError("공개용 anon 키 대신 서버용 secret 키를 설정하세요")
    if key.startswith("sb_publishable_"):
        raise RuntimeError("sb_publishable 키는 적재용으로 사용할 수 없습니다")
    return url, key


def read_db_keys(sb) -> set[tuple[str, str]]:
    """1000행 페이지네이션으로 DB에 존재하는 코드 집합을 읽는다."""
    keys = set()
    start, page_size = 0, 1000
    while True:
        data = (sb.table(TABLE).select("corpus,accident_code")
                .order("pk").range(start, start + page_size - 1).execute()).data or []
        keys.update((x["corpus"], x["accident_code"]) for x in data)
        if len(data) < page_size:
            return keys
        start += page_size


def main() -> None:
    parser = argparse.ArgumentParser(description="검수 완료 사고유형 216개를 accident_rules에 적재")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="JSONL 파일 경로")
    parser.add_argument("--dry-run", action="store_true", help="파일 검증만 수행. DB에 접속하지 않음")
    parser.add_argument("--limit", type=int, help="앞에서 N개만 적재(테스트)")
    parser.add_argument("--batch-size", type=int, default=20, help="UPSERT 1회당 데이터 개수")
    parser.add_argument("--env-file", help="환경변수 파일 경로")
    parser.add_argument("--no-verify", action="store_true", help="적재 후 전체 키 목록 비교 생략")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit는 1 이상이어야 합니다")
    if args.batch_size <= 0:
        parser.error("--batch-size는 1 이상이어야 합니다")

    rows = parse_jsonl(args.input)
    totals = Counter(rec["corpus"] for rec in rows)
    print(f"[입력 검증] {args.input}")
    print(f"전체 규칙 {len(rows)}개 / 코퍼스별: {dict(totals)}")
    print("[검증 완료] 중복 없음, 기본 비율·JSON 구조·키 관계·PASS 상태 확인")
    if args.dry_run:
        print("[DRY-RUN] DB 접속이나 데이터 수정 없이 종료합니다")
        return

    to_upload = rows[:args.limit] if args.limit else rows
    url, key = load_credentials(args.env_file)
    try:
        from supabase import create_client
    except ImportError as exc:
        raise RuntimeError("supabase 설치 필요: pip install supabase") from exc
    sb = create_client(url, key)

    # 기존 행이 있다면 (corpus,accident_code) 기준으로 UPDATE, 없으면 INSERT.
    # pk / 생성 컬럼 / created_at / updated_at은 건드리지 않는다.
    completed = 0
    for i in range(0, len(to_upload), args.batch_size):
        batch = to_upload[i:i + args.batch_size]
        sb.table(TABLE).upsert(batch, on_conflict="corpus,accident_code").execute()
        completed += len(batch)
        print(f"[UPSERT] {completed}/{len(to_upload)}개 처리")

    if not args.no_verify:
        expected = {(r["corpus"], r["accident_code"]) for r in to_upload}
        present = read_db_keys(sb)
        missing = expected - present
        print(f"[DB 확인] 테이블 고유 사고유형 {len(present)}개 / 이번 대상 누락 {len(missing)}개")
        if missing:
            print("[검증 실패]", sorted(missing)[:20])
            raise SystemExit(1)
    print(f"[완료] {TABLE}: {len(to_upload)}개 UPSERT")
    if args.limit:
        print("[안내] --limit 테스트 실행입니다. 전체 적재는 옵션 없이 다시 실행하세요")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        raise SystemExit(1)
