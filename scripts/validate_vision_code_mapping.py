"""
기존 RAG 청크 ↔ 검수된 Vision JSON 사고유형 코드 매핑 검사.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAG_INPUTS = {
    "common_2023": ROOT / "rag/common_rag/common_chunks.jsonl",
    "roundabout_2025": ROOT / "rag/roundabout_rag/round_chunks.jsonl",
}
VISION_DIR = ROOT / "rag/vision/results_scenario_full_v1"
MANIFEST_PATH = ROOT / "rag/vision/page_manifest.json"
REPORT_DIR = ROOT / "rag/validation/code_mapping_v1"


def load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"RAG JSONL 파일이 없습니다: {path}")
    records = []
    with path.open(encoding="utf-8-sig") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: JSON 문법 오류: {exc}") from exc
    return records


def get_codes(item: dict) -> list[str]:
    codes = item.get("codes") or []
    if not isinstance(codes, list):
        raise ValueError(f"codes가 list가 아닙니다: {item.get('id', item.get('chunk_id'))}")
    return [str(x).strip() for x in codes if str(x).strip()]


def main() -> None:
    # 1. 원본 청크의 코드를 사고유형별로 역색인한다.
    rag_map: dict[tuple[str, str], list[dict]] = defaultdict(list)
    chunks_by_corpus = Counter()
    multicode_chunks = []
    duplicated_codes_in_chunk = []
    for corpus, filepath in RAG_INPUTS.items():
        records = load_jsonl(filepath)
        chunks_by_corpus[corpus] = len(records)
        for chunk in records:
            chunk_codes = get_codes(chunk)
            chunk_id = str(chunk.get("id") or "")
            if len(chunk_codes) > len(set(chunk_codes)):
                duplicated_codes_in_chunk.append({"corpus": corpus, "chunk_id": chunk_id})
            if len(set(chunk_codes)) > 1:
                multicode_chunks.append({"corpus": corpus, "chunk_id": chunk_id, "codes": chunk_codes})
            for code in set(chunk_codes):
                rag_map[(corpus, code)].append({
                    "chunk_id": chunk_id,
                    "source_path": str(filepath.relative_to(ROOT)),
                    "title": chunk.get("title"),
                    "pdf_pages": chunk.get("pdf_pages"),
                    "doc_type": chunk.get("doc_type"),
                    "category": chunk.get("category"),
                })

    # 2. Manifest는 '후보 시작 페이지'이므로 매핑 검사에만 사용한다.
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"manifest가 없습니다: {MANIFEST_PATH}")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8-sig"))
    manifest_map: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for chunk in manifest.get("accident_type_chunks", []):
        for code in get_codes(chunk):
            manifest_map[(chunk["corpus"], code)].append({
                "chunk_id": chunk.get("chunk_id"),
                "start_page": chunk.get("start_page"),
                "all_pages": chunk.get("all_pages", []),
            })

    # 3. Vision JSON에서 추출된 실제 accident_code 기준으로 매핑한다.
    if not VISION_DIR.is_dir():
        raise FileNotFoundError(f"Vision 결과 폴더가 없습니다: {VISION_DIR}")
    vision_map: dict[tuple[str, str], list[dict]] = defaultdict(list)
    vision_files = sorted(VISION_DIR.glob("*.json"))
    issues = []
    status_counts = Counter()
    for filepath in vision_files:
        try:
            data = json.loads(filepath.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            issues.append({"type": "INVALID_JSON", "file": filepath.name, "detail": str(exc)})
            continue
        corpus = data.get("corpus")
        pdf_page = data.get("pdf_page")
        status = data.get("validation", {}).get("status", "UNKNOWN")
        status_counts[status] += 1
        accidents = data.get("extraction", {}).get("accidents", [])
        if not isinstance(accidents, list):
            issues.append({"type": "INVALID_ACCIDENTS", "file": filepath.name})
            continue
        requested = set(get_codes(data))
        actual = [str(a.get("accident_code", "")).strip() for a in accidents if isinstance(a, dict)]
        for code in sorted(requested - set(actual)):
            issues.append({"type": "MISSING_IN_PAGE", "file": filepath.name, "code": code})
        for code in sorted(set(actual) - requested):
            issues.append({"type": "UNEXPECTED_IN_PAGE", "file": filepath.name, "code": code})
        for code, count in Counter(actual).items():
            if count > 1:
                issues.append({"type": "DUPLICATE_IN_PAGE", "file": filepath.name, "code": code, "count": count})
        for accident in accidents:
            if not isinstance(accident, dict) or not accident.get("accident_code"):
                continue
            code = str(accident["accident_code"]).strip()
            base = accident.get("base_fault") or []
            vision_map[(corpus, code)].append({
                "json_path": str(filepath.relative_to(ROOT)),
                "pdf_page": pdf_page,
                "status": status,
                "base_fault_count": len(base),
                "scenario_count": sum(1 for x in base if isinstance(x, dict) and x.get("scenario") not in (None, "")),
                "adjustment_count": len(accident.get("adjustments") or []),
            })

    # 4. 모든 코드를 corpus + code 조합으로 비교한다 (서로 다른 PDF 간 코드 충돌 방지).
    all_keys = sorted(set(rag_map) | set(vision_map) | set(manifest_map))
    rows = []
    match_counts = Counter()
    for corpus, code in all_keys:
        rag = rag_map.get((corpus, code), [])
        vision = vision_map.get((corpus, code), [])
        manifest_items = manifest_map.get((corpus, code), [])
        if not rag:
            status = "NO_RAG_CHUNK"
        elif not vision:
            status = "NO_VISION_RULE"
        elif len(vision) != 1:
            status = "DUPLICATE_VISION_RULE"
        elif len(rag) != 1:
            status = "MULTIPLE_RAG_CHUNKS"
        elif not manifest_items:
            status = "NO_MANIFEST"
        else:
            status = "MATCH"
        match_counts[status] += 1
        rows.append({
            "corpus": corpus,
            "accident_code": code,
            "mapping_status": status,
            "rag_chunk_ids": " | ".join(x["chunk_id"] for x in rag),
            "rag_pdf_pages": " | ".join(str(x["pdf_pages"]) for x in rag),
            "vision_json_paths": " | ".join(x["json_path"] for x in vision),
            "vision_pdf_pages": " | ".join(str(x["pdf_page"]) for x in vision),
            "vision_validation_status": " | ".join(str(x["status"]) for x in vision),
            "base_fault_count": " | ".join(str(x["base_fault_count"]) for x in vision),
            "scenario_count": " | ".join(str(x["scenario_count"]) for x in vision),
            "adjustment_count": " | ".join(str(x["adjustment_count"]) for x in vision),
            "manifest_start_pages": " | ".join(str(x["start_page"]) for x in manifest_items),
        })

    # 5. CSV와 JSON 보고서만 출력한다. 어떤 원본 파일도 수정하지 않는다.
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    mapping_path = REPORT_DIR / "accident_code_mapping.csv"
    with mapping_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["corpus", "accident_code"])
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "rag_chunks_by_corpus": dict(chunks_by_corpus),
        "rag_unique_accident_codes": len(rag_map),
        "manifest_unique_accident_codes": len(manifest_map),
        "vision_json_file_count": len(vision_files),
        "vision_unique_accident_codes": len(vision_map),
        "vision_validation_status_counts": dict(status_counts),
        "mapping_status_counts": dict(match_counts),
        "multi_code_chunk_count": len(multicode_chunks),
        "multi_code_chunks": multicode_chunks,
        "duplicate_code_within_rag_chunk": duplicated_codes_in_chunk,
        "page_level_issues": issues,
        "unmatched_codes": [row for row in rows if row["mapping_status"] != "MATCH"],
        "notes": [
            "MATCH는 코드 연결의 일치만 의미하며 PDF 원문 정확도를 보증하지 않음.",
            "scenario_count는 null 아닌 scenario가 저장된 기본 비율 항목 수임.",
            "multi_code_chunk_count는 RAG 재구성 시 사고유형별 분리 후보임.",
            "PDF 시작 페이지는 표 전체의 페이지를 보증하지 않음.",
        ],
    }
    report_path = REPORT_DIR / "mapping_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== SIBI 사고유형 코드 매핑 검사 ===")
    print("RAG 청크:", dict(chunks_by_corpus))
    print(f"RAG 고유 코드: {len(rag_map)}개 | Manifest: {len(manifest_map)}개 | Vision: {len(vision_map)}개")
    print(f"Vision JSON: {len(vision_files)}개 | 상태: {dict(status_counts)}")
    print(f"여러 코드가 묶인 청크: {len(multicode_chunks)}개")
    print("코드 매핑 결과:", dict(match_counts))
    print(f"페이지 단위 이상: {len(issues)}건")
    for row in report["unmatched_codes"][:25]:
        print(f"[점검] {row['mapping_status']}: {row['corpus']} / {row['accident_code']}")
    for issue in issues[:15]:
        print(f"[페이지 점검] {issue}")
    print(f"\nCSV: {mapping_path}")
    print(f"JSON: {report_path}")


if __name__ == "__main__":
    main()
