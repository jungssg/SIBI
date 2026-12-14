
import json
from pathlib import Path

# 프로젝트 최상위 경로
ROOT = Path(__file__).resolve().parents[1]

# Vision LLM 결과 JSON 저장 폴더
RESULT_DIR = ROOT / "rag" / "vision" / "results_prompt_v2"

# 결과 파일 전체 검색
json_files = sorted(RESULT_DIR.glob("*.json"))

print(f"전체 JSON 파일: {len(json_files)}개")

# FAIL 또는 REVIEW인 결과만 확인
for file_path in json_files:

    with file_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    validation = data.get("validation", {})
    status = validation.get("status")

    if status not in {"FAIL", "REVIEW"}:
        continue

    print("\n" + "=" * 60)
    print(f"상태: {status}")
    print(f"파일명: {file_path.name}")
    print(f"코퍼스: {data.get('corpus')}")
    print(f"PDF 페이지: {data.get('pdf_page')}")
    print(f"요청 코드: {validation.get('expected_codes')}")
    print(f"추출 코드: {validation.get('extracted_codes')}")

    print("\n오류 목록:")
    for error in validation.get("errors", []):
        print(f"  - {error}")

    print("\n확인 필요 항목:")
    for warning in validation.get("warnings", []):
        print(f"  - {warning}")
