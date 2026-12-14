import json
import pymupdf
import os
import base64

from pathlib import Path
from collections import defaultdict
from typing import Literal
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from openai import OpenAI
from collections import Counter



# ==================================================
# 1. 프로젝트 경로 설정
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

# page_manifest.json 경로
MANIFEST_PATH = ROOT / "rag" / "vision" / "page_manifest.json"

# ============================================================
# 1-1. PDF 파일 경로 설정
# ============================================================

# corpus별 원본 PDF 파일 경로
PDF_PATHS = {
    "common_2023": ROOT / "raw" / "pdf" / "230630_자동차사고 과실비율 인정기준_최종.pdf",

    "roundabout_2025": ROOT / "raw" / "pdf" / "250624_2차로형 회전교차로사고 과실비율 비정형기준.pdf"
}

# PDF에서 변환한 이미지를 저장할 폴더
IMAGE_DIR = ROOT / "rag" / "vision" / "images"

# 이미지 렌더링 배율
IMAGE_SCALE = 2.0

# 테스트할 페이지 개수
TEST_LIMIT = None
IMAGE_TEST_LIMIT = 5

# Vision LLM 추출 결과 저장 폴더
# RESULT_DIR = ROOT / "rag" / "vision" / "results"
RESULT_DIR = ROOT / "rag" / "vision" / "results_scenario_full_v1"

# ============================================================
# 1-2. OpenAI API 환경변수 설정
# ============================================================

load_dotenv(ROOT / "env" / ".env")

# OpenAI API 키
API_KEY = os.getenv("OPENAI_API_KEY")

if not API_KEY:
    raise ValueError("OPENAI_API_KEY 설정 에러")

# OpenAI 클라이언트
client = OpenAI(api_key=API_KEY)

# Vision LLM 모델
MODEL = "gpt-6-luna"


# ==================================================
# 2. page_manifest.json 불러오기
# ==================================================

def load_manifest(path:Path) -> dict:
    """
    page_manifest.json 파일을 읽고
    Python 딕셔너리로 반환
    """
    
    if not path.is_file():
        raise FileNotFoundError( f'파일을 찾을 수 없습니다.: {path}')
    
    # json 파일 읽기
    with path.open('r', encoding='utf-8') as f:
        data = json.load(f)
    
    return data

# ==================================================
# 3. PDF 페이지별 사고유형 정리
# ==================================================

def group_by_page(manifest: dict)-> list[dict]:
    """
    accident_type_chunks에서 다음 정보를 가져온다.

    - corpus
    - start_page
    - codes
    - chunk_id

    동일한 PDF 페이지에 존재하는 사고유형을 하나의 그룹으로 정리
    """

    # 같은 페이지의 사고유형을 묶기 위한 딕셔너리
    grouped = defaultdict(
        lambda: {
            "codes": [],
            "chunk_ids": []
        }
    )

    # 사고유형 청크 목록
    chunks = manifest["accident_type_chunks"]

    for chunk in chunks:
        # PDF 문서 구분
        corpus = chunk["corpus"]

        # 사고유형 시작 페이지
        page = chunk["start_page"]

        # 사고유형 코드 목록
        codes = chunk["codes"]

        # 원본 chunk_id
        chunk_id = chunk["chunk_id"]

        # corpus와 페이지 번호를 그룹 키로 사용
        key = (corpus, page)

        # 사고유형 코드 중복 제거
        for code in codes:
            if code not in grouped[key]["codes"]:
                grouped[key]["codes"].append(code)
        
        # 청크 ID 중복 제거
        if chunk_id not in grouped[key]["chunk_ids"]:
            grouped[key]["chunk_ids"].append(chunk_id)

    # 딕셔너리를 리스트로
    result = []

    
    for (corpus, page), values in grouped.items():
        result.append({
            "corpus": corpus,
            "pdf_page": page,
            "codes": values["codes"],
            "chunk_ids": values["chunk_ids"]
        })

    # PDF 문서명과 페이지 번호 순서로 정렬
    result.sort(
        key= lambda x:(x["corpus"], x["pdf_page"])
    )

    return result

# ============================================================
# 5. corpus에 해당하는 PDF 파일 선택
# ============================================================

def get_pdf_path(corpus: str) -> Path:
    """
    corpus를 이용해 원본 PDF 파일 경로를 반환

    예시:
    common_2023
    → 자동차사고 과실비율 인정기준 PDF
    """

    # PDF_PATHS에 corpus가 존재하는지 확인
    if corpus not in PDF_PATHS:
        raise ValueError(
            f"지원하지 않는 corpus: {corpus!r}"
        )

    # corpus에 해당하는 PDF 경로 가져오기
    pdf_path = PDF_PATHS[corpus]

    # 실제 PDF 파일이 존재하는지 확인
    if not pdf_path.is_file():
        raise FileNotFoundError(
            f"PDF 파일을 찾을 수 없습니다: {pdf_path}"
        )

    return pdf_path

# ============================================================
# 6. PDF 페이지를 PNG 이미지로 변환
# ============================================================

def render_pdf_page(pdf_path: Path, pdf_page: int, output_path: Path) -> Path:
    
    """
    PDF의 특정 페이지를 PNG 이미지로 변환
    
    매개변수:
        pdf_path : 원본 PDF 파일 경로
        pdf_page : PDF 페이지 번호(1부터 시작)\
        output_path : 변환된 이미지저장 경로
    반환값: 저장된 이미지 파일 경로
    """

    # 이미지 저장 폴더 생성
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # PDF 파일 열기
    with pymupdf.open(pdf_path) as doc:
        total_pages = len(doc)

        if not 1 <= pdf_page <= total_pages:
            raise ValueError(
                f"잘못된 PDF 페이지 번호: {pdf_page}"
                f"(전체 페이지: {total_pages})"
            )
        
        # pymupdf 는 페이지 인덱스가 0부터 시작
        page = doc[pdf_page -1]

        # 이미지 확대 배율 설정
        matrix = pymupdf.Matrix(
            IMAGE_SCALE,
            IMAGE_SCALE
        )

        # PDF 페이지 이미지로 렌더링
        pix = page.get_pixmap(
            matrix=matrix,
            alpha=False
        )

        # 이미지 저장
        pix.save(str(output_path))

    return output_path


# ============================================================
# 7. Vision LLM JSON 출력 구조 정의
# ============================================================

class FaultRatio(BaseModel):
    """
    원본 PDF에 표시된 당사자별 기본 과실비율
    """

    party: str = Field(
        description= "원문에 표시된 당사자 구분(A, B, 보행자 등)"
    )

    # 기본 과실비율을 구분하는 사고 조건
    scenario: str | None = Field(
        default=None,
        description="(가), (나), (다) 등의 조건과 해당 상황"
    )

    # 해당 조건의 기본 과실 비율
    value: int = Field(
        description= "원본 표에 표시된 기본 과실비율"
    )

    # 원문 표의 값
    original_value: str | None = Field(
        default=None,
        description= "30, 0, - 등 PDF 원문 표시"
    )

    # 다른 사고유형 기준을 참조하는 경우
    reference_code: str | None = Field(
        default=None,
        description="기준 통합 또는 준용 대상 사고유형 코드"
    )


class Adjustment(BaseModel):
    """
    사고유형별 과실비율 수정요소
    """

    party: str = Field(
        description= "수정요소가 적용되는 당사자"
    )

    condition: str = Field(
        description= "수정요소 이름. 차량 표시와 항목 번호 제외"
    )

    value: int|None = Field(
        description= "조정값. 가산은 양수, 감산은 음수"
    )

    original_text: str = Field(
        description= "원본 표의 수정요소 이름과 번호"
    )

    value_status: Literal[
        "적용값",
        "비적용",
        "공란",
        "확인불가"
    ] = Field(
        description= "원본 표에서 조정값이 표시된 상태"
    )


class AccidentRule(BaseModel):
    """
    사고유형 하나에 대한 추출 결과.
    """

    accident_code: str = Field(
        description= "사고유형 코드"
    )

    title: str = Field(
        description= "사고유형 제목"
    )

    participants: list[str] = Field(
        description= "원본에 표시된 사고 당사자와 진행 상황"
    )

    base_fault: list[FaultRatio] = Field(
        description= "당사자별 기본 과실비율"
    )

    adjustments: list[Adjustment] = Field(
        description= "원본 표의 순서대로 정리한 수정요소"
    )

    uncertainties: list[str] = Field(
        description= "읽기 어렵거나 확인할 수 없는 정보"
    )


class PageExtraction(BaseModel):
    """
    PDF 한 페이지에서 추출한 여러 사고유형.

    예시:
    PDF 47페이지 => 보3, 보4
    """

    accidents: list[AccidentRule]=Field(
        description= "페이지에 포함된 사고유형별 추출 결과"
    )

    page_uncertainties: list[str]=Field(
        description= "페이지 전체에서 확인이 필요한 내용"
    )


# ============================================================
# 8. Vision LLM 시스템 프롬프트
# ============================================================

SYSTEM_PROMPT = """
너는 자동차사고 과실비율 인정기준 PDF의
사고 그림과 과실비율 표를 분석하는 데이터 추출 전문가다.

[분석 목적]
PDF 페이지 이미지에 포함된 사고유형별 기준을
각각 독립적인 데이터로 추출한다.

[1. 사고유형 구분]
- 한 페이지에 여러 사고유형이 있을 수 있다.
- 사용자 메시지에서 지정한 사고유형 코드를 대상으로 분석한다.
- 각 사고유형을 독립적으로 추출한다.
- 서로 다른 사고유형의 기본 과실비율과 수정요소를 혼합하지 않는다.
- 요청한 사고유형이 이미지에서 확인되지 않으면 추측해서 생성하지 않는다.
- 확인된 사고유형은 각각 accidents 배열에 저장한다.

[2. 사고 그림 분석]
- 각 사고유형의 그림을 독립적으로 분석한다.
- 사고 당사자와 진행 방향을 확인한다.
- 그림에 없는 내용을 임의로 추측하지 않는다.

[3. 기본 과실비율 추출]
- 기본 과실비율은 원본 표에 표시된 숫자 그대로 추출한다.
- 당사자 구분을 혼동하지 않는다.
- 자동차-자동차 사고는 A/B 비율을 확인한다.
- 자동차-보행자 사고처럼 한쪽 비율만 표시된 경우
  표시된 비율만 추출한다.
- 표시되지 않은 상대방 비율을 임의로 계산하지 않는다.

[4. 수정요소 표 추출]
- 각 사고유형의 수정요소 표를 따로 분석한다.
- 첫 번째 행부터 마지막 행까지 빠짐없이 확인한다.
- 번호가 있는 항목과 번호가 없는 항목을 모두 추출한다.
- 같은 수정요소가 서로 다른 당사자에게 적용되면
  별개의 항목으로 추출한다.
- 수정요소 이름을 임의로 수정하거나 바꾸지 않는다.
- 그림에서 인식한 사고 상황으로 표의 원문을 변경하지 않는다.
- 조정값의 +와 - 부호를 정확하게 구분한다.
- condition에는 당사자 표시와 항목 번호를 제외한 이름을 기록한다.
- original_text에는 원본 표의 항목 번호와 명칭을 보존한다.
- 조정값이 표시된 경우 value_status를 '적용값'으로 기록한다.
- '비적용'과 빈 셀을 구분한다.
- 확인할 수 없는 조정값은 추측하지 않는다.

[수정요소 명칭 정확도]
- 수정요소의 명칭은 원본 PDF 표에 인쇄된 문자 그대로 추출한다.
- 익숙한 교통 용어로 추측하거나 바꾸지 않는다.
- 특히 '정지·후퇴·ㄹ자 보행'은 '정지·후퇴·교차 보행',
  '정지·후퇴·급차 보행'과 다른 명칭이다.
- 한글 자모 'ㄹ'을 한글 음절이나 다른 단어로 바꾸지 않는다.
- condition과 original_text 모두 원문 명칭을 정확히 보존한다.
- 문자를 확실하게 읽지 못했다면 추측하지 않고 uncertainties에 기록한다.

[표의 병합 셀 해석]
- 수정요소 표를 단순한 텍스트 목록이 아닌 행과 열이 있는 표로 분석한다.
- 조정값 열의 셀이 여러 행에 걸쳐 병합되어 있는지 확인한다.
- '비적용' 셀이 여러 수정요소 행에 걸쳐 병합되어 있다면
  해당하는 모든 행의 value_status를 '비적용'으로 기록한다.
- 이 경우 모든 해당 행의 value는 null로 기록한다.
- 병합 셀 안에서 글자가 없는 행을 '공란'이나 '확인불가'로
  잘못 분류하지 않는다.
- 단, 실제 병합 여부를 확인할 수 없는 경우에는
  임의로 '비적용'을 확장하지 않는다.
- '공란'은 실제로 조정값 셀이 비어 있는 경우에만 사용한다.
- '확인불가'는 이미지에서 해당 정보를 판독할 수 없는 경우에만 사용한다.

[최종 대조]
- 수정요소 표의 행 개수와 추출한 adjustments 개수를 비교한다.
- 각 행의 명칭, 조정값, 부호, 적용 상태를 다시 비교한다.
- 병합된 조정값이 모든 관련 행에 반영되었는지 확인한다.

[5. 누락 방지]
- 사고유형마다 수정요소 표를 처음부터 끝까지 확인한다.
- 추출한 항목을 원본 표와 다시 대조한다.
- 다른 사고유형의 항목이 섞이지 않았는지 확인한다.
- 읽을 수 없는 항목은 uncertainties에 기록한다.
- 요청된 사고유형을 확인할 수 없으면
  page_uncertainties에 해당 코드와 이유를 기록한다.

[6. 출력 원칙]
- 원본 PDF에 존재하는 정보만 추출한다.
- 추출 결과의 정확성이 불확실하면 추측하지 않는다.
- 사고유형별 정보를 각각 독립적으로 반환한다.

[조건별 기본 과실비율]
- 기본 과실비율이 (가), (나), (다) 등으로 구분되어 있으면
  각 조건을 독립적으로 추출한다.
- 각 조건의 의미를 scenario에 기록한다.
- 같은 사고유형 내의 여러 기본 비율을 하나로 합산하지 않는다.
- A/B 차량 모두에 기본 비율이 표시되어 있다면
  동일한 scenario에 해당하는 A와 B를 각각 추출한다.
- 조건별로 기본 과실비율이 달라도 수정요소 표가 공통이라면
  adjustments는 중복 생성하지 않는다.

[기준 통합 및 원문 기호]
- 원문에서 숫자 대신 '-'가 표시되어 있으면
  임의로 0으로 변환하지 않는다.
- 기본 과실비율의 원문 표시를 original_value에 기록한다.
- 다른 사고유형 기준과 통합하거나 준용한다는 설명이
  확인되는 경우 reference_code에 해당 코드를 기록한다.
- 기준 통합 여부를 확인할 수 없다면 임의로 추측하지 않는다.

[수정요소 번호와 명칭]
- 번호 셀이 여러 행에 걸쳐 병합되어 있으면
  동일 번호가 관련된 모든 수정요소에 대응함을 인식한다.
- 수정요소의 문구에 원문에 없는 단어를 삽입하지 않는다.
- 행의 세부 조건을 임의로 생략하거나 다른 행과 합치지 않는다.
- 확실하게 판독한 정보에 단순한 설명을 추가하기 위해
  uncertainties를 사용하지 않는다.
- uncertainties에는 실제 판독 불확실성만 기록한다.
"""

# ============================================================
# 9. Vision LLM 페이지별 분석 함수
# ============================================================

def extract_page_rules(image_path: Path, codes: list[str]) -> tuple[PageExtraction, object]:
    """
    하나의 PDF 페이지 이미지를 Vision LLM에 전달하과,
    해당 페이지의 모든 사고유형을 JSON으로 추출한다.

    예:
    image_path = commoon_2023_page_0047.png
    codes = ['보3', '보4']

    API 호출 횟수: 1회
    """

    # 이미지 파일을 Base64 answkduffh qusghks
    image_bytes = image_path.read_bytes()

    base64_image = base64.b64encode(image_bytes).decode("utf-8")

    # 사고유형 코드 목록을 프롬프트에 전달
    codes_text = ", ".join(codes)

    user_prompt = f"""
    첨부된 PDF 페이지 이미지에서 다음 사고유형을 추출해.

    추출 대상 사고유형 코드: {codes_text}

    규칙:
    1. 지정된 사고유형만 추출한다.
    2. 사고유형마다 기본 과실비율과 수정요소를 독립적으로 추출한다.
    3. 서로 다른 사고유형의 내용을 혼합하지 않는다.
    4. 지정된 사고유형이 이미지에서 확인되지 않으면 생성하지 않는다.
    5. 확인할 수 없는 사고유형은 page_uncertainties에 기록한다.
    """

    # Vision LLM 호출
    response = client.responses.parse(
        model = MODEL,
        reasoning={
            'effort': 'low'
        },
        input = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": user_prompt
                    },
                    {
                        "type": "input_image",
                        "image_url": (f"data:image/png;base64,{base64_image}"),
                        "detail": "high"
                    }
                ]
                
            }
        ],
        text_format=PageExtraction
    )

    # Pydantic 모델로 변환된 결과
    result = response.output_parsed

    if result is None:
        raise RuntimeError(
            "Vision LLM 구조화 결과가 없습니다."
            f"응답 상태: {response.status}"
        )
    
    return result, response

# ============================================================
# 10. Vision LLM 추출 결과 검증 함수
# ============================================================

def validate_page_extraction(
    expected_codes: list[str],
    result: PageExtraction
) -> dict:
    """
    Vision LLM으로 추출한 사고유형별 JSON을 검증한다.

    PASS   : 기본적인 데이터 검증 통과
    REVIEW : 불확실한 정보가 있어 원문 확인 필요
    FAIL   : 명확한 데이터 오류 발견

    주의:
    PASS는 PDF 원문과 완전히 일치한다는 의미가 아니다.
    """

    errors = []
    warnings = []

    # 1. 사고유형 코드 확인
    extracted_codes = [
        accident.accident_code
        for accident in result.accidents
    ]

    missing_codes = set(expected_codes) - set(extracted_codes)
    extra_codes = set(extracted_codes) - set(expected_codes)

    if missing_codes:
        errors.append(
            f"누락된 사고유형: {sorted(missing_codes)}"
        )

    if extra_codes:
        errors.append(
            f"예상하지 않은 사고유형: {sorted(extra_codes)}"
        )

    # 같은 사고유형이 중복 추출됐는지 확인
    code_counts = Counter(extracted_codes)

    duplicates = [
        code
        for code, count in code_counts.items()
        if count > 1
    ]

    if duplicates:
        errors.append(
            f"중복된 사고유형: {duplicates}"
        )

    # 2. 사고유형별 데이터 검증
    for accident in result.accidents:

        code = accident.accident_code

        # 기본 과실비율 존재 여부
        if not accident.base_fault:
            errors.append(
                f"{code}: 기본 과실비율 누락"
            )

        # 기본 과실비율 범위 확인
        for fault in accident.base_fault:
            if fault.value is None:
                if fault.reference_code:
                    # 다른 기준을 참조하므로 검증 보류
                    warnings.append(
                        f"{code}: {fault.reference_code} 기준 참조 확인 필요"
                    )
                else:
                    # 수치와 참조 정보가 모두 없다면 확인 필요
                    warnings.append(
                        f'{code}: 기본 과실비율 수치 확인 필요'
                    )
                continue

            # 기본 과실비율 범위 검증
            if not 0 <= fault.value <= 100:
                errors.append(
                    f"{code}: 기본 과실비율 범위 오류 "
                    f"({fault.party}: {fault.value})"
                )

        # A/B 비율이 모두 있을 때 합계 검증
        fault_parties = {
            fault.party: fault.value
            for fault in accident.base_fault
        }

        if (
            set(fault_parties) == {"A", "B"}
            and len(accident.base_fault) == 2
        ):
            if fault_parties["A"] + fault_parties["B"] != 100:
                errors.append(
                    f"{code}: A/B 기본 과실비율 합계 오류"
                )

        # 3. 수정요소 검증
        for index, adjustment in enumerate(
            accident.adjustments,
            start=1
        ):

            # 수정요소 이름 확인
            if not adjustment.condition.strip():
                errors.append(
                    f"{code}: {index}번 수정요소 이름 누락"
                )

            # 적용 당사자 확인
            if not adjustment.party.strip():
                errors.append(
                    f"{code}: {index}번 적용 당사자 누락"
                )

            # 조정값과 상태의 일치 여부
            if adjustment.value_status == "적용값":

                if adjustment.value is None:
                    errors.append(
                        f"{code}: {index}번 조정값 누락"
                    )

            elif adjustment.value_status in {
                "비적용", "공란", "확인불가"
            }:

                if adjustment.value is not None:
                    errors.append(
                        f"{code}: {index}번 조정값 상태 불일치"
                    )

            if adjustment.value_status == "확인불가":
                warnings.append(
                    f"{code}: {index}번 조정값 확인 필요"
                )

        # 4. 불확실한 정보 확인
        if accident.uncertainties:
            warnings.append(
                f"{code}: 확인 불가 항목 "
                f"{accident.uncertainties}"
            )

    # 페이지 전체 불확실성 확인
    if result.page_uncertainties:
        warnings.extend(result.page_uncertainties)

    # 5. 최종 검증 상태 결정
    if errors:
        status = "FAIL"

    elif warnings:
        status = "REVIEW"

    else:
        status = "PASS"

    return {
        "status": status,
        "expected_codes": expected_codes,
        "extracted_codes": extracted_codes,
        "errors": errors,
        "warnings": warnings
    }

# ============================================================
# 11. 여러 PDF 페이지를 순차적으로 분석
# ============================================================

def process_vision_pages(pages: list[dict], limit: int = TEST_LIMIT) -> None:
    """
    page_manifest.json에서 정리한 페이지 목록을 순차적으로
    vision LLM으로 분석한다.

    매개변수:
        pages: group_by_page() 결과
        limit: 이번 실행에서 처리할 최대 페이지 수
    
    기존 JSON 파일이 있으면 재분석하지 않는다.
    """

    # 분석 댓아 페이지 선택
    target_pages = pages[:TEST_LIMIT]

    # 실행 결과 집계
    counts = {
        'PASS':0,
        'REVIEW':0,
        'FAIL':0,
        'SKIP':0,
        'ERROR':0
    }

    # 결과 저장 폴더 생성
    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n=== 7단계: 여러 페이지 자동 분석 ===")
    print(f"분석 대상 페이지 수: {len(target_pages)}")

    # 페이지별 순차 처리
    for index, page_info in enumerate(target_pages, start=1):
        # manifest에서 추출한 정보
        corpus = page_info['corpus']
        pdf_page = page_info['pdf_page']
        codes = page_info['codes']
        chunk_ids = page_info['chunk_ids']

        # 이미지 파일 경로
        image_path = IMAGE_DIR / f'{corpus}_page_{pdf_page:04d}.png'

        # JSON 파일 경로
        output_file = RESULT_DIR / f'{corpus}_page_{pdf_page:04d}.json'

        print("\n" + "=" * 50)
        print(f"진행: {index}/{len(target_pages)}")
        print(f"코퍼스: {corpus}")
        print(f"PDF 페이지: {pdf_page}")
        print(f"사고유형 코드: {codes}")

        # 1. 이미 분석한 JSON 파일이 있으면 건너뛰기
        if output_file.exists():
            print("[SKIP] 기존 JSON 파일 존재")
            counts['SKIP'] += 1
            continue
        
        try:
            # 2. 이미지 파일이 없으면 PDF에서 생성
            if not image_path.is_file():
                pdf_path = get_pdf_path(corpus)

                render_pdf_page(
                    pdf_path = pdf_path,
                    pdf_page = pdf_page,
                    output_path = image_path
                )

                print("[IMAGE] PDF 이미지 생성")
            
            # 3. Vision LLM 분석
            result, response = extract_page_rules(
                image_path = image_path,
                codes=codes
            )

            # 4. JSON 추출 결과 검증
            validation = validate_page_extraction(
                expected_codes = codes,
                result = result
            )

            status = validation['status']
            
            # 5. 토큰 사용량 정리
            usage = None

            if response.usage:
                usage = {
                    'input_tokens': response.usage.input_tokens,
                    'output_tokens': response.usage.output_tokens,
                    'total_tokens': response.usage.total_tokens
                }

            # 6. 추출 데이터 + 검증 결과 생성
            output_data = {
                'corpus' : corpus,
                'pdf_page' : pdf_page,
                'codes' : codes,
                'chunk_ids' : chunk_ids,
                'extraction': result.model_dump(),
                'validation': validation,
                'usage': usage
            }

            # 7. JSON 파일 저장
            with output_file.open('w', encoding='utf-8') as f:
                json.dump(output_data, f, ensure_ascii=False, indent=2)
            
            # 8. 결과 출력
            counts[status] += 1
            print(f"검증 상태: {status}")
            print(f"추출 코드: {validation['extracted_codes']}")
            print(f"JSON 저장: {output_file}")

             # 확인이 필요한 항목 출력
            for warning in validation["warnings"]:
                print(f"[REVIEW] {warning}")

            # 데이터 오류 출력
            for error in validation["errors"]:
                print(f"[FAIL] {error}")

            if usage:
                print(f"총 토큰: {usage['total_tokens']}")

        except Exception as e:
            # 한 페이지에서 오류가 발생하더라도
            # 다음 페이지 분석은 계속 진행
            counts["ERROR"] += 1

            print(
                f"[ERROR] {corpus} "
                f"{pdf_page}페이지: {type(e).__name__}: {e}"
            )

    # 전체 실행 결과 요약
    print("\n=== 7단계 실행 결과 ===")

    for status, count in counts.items():
        print(f"{status}: {count}개")

    print("\n=== 7단계 테스트 완료 ===")



# ============================================================
# 4. 테스트 실행
# 2단계 테스트: PDF 페이지 이비지 변환
# 3단계 테스트: Pydantic 출력 구조 확인
# 4단계 테스트: 페이지별 Vision LLM API 호출
# ============================================================

if __name__ == "__main__":
    # 1단계 테스트
    print("=== page_manifest.json 읽기 ===")

    # JSON 파일 읽기
    manifest = load_manifest(MANIFEST_PATH)

    # 페이지별 사고유형 저리
    pages = group_by_page(manifest)

    print(f"전체 처리 대상 페이지: {len(pages)}개")

    print("\n=== 페이지별 사고유형 확인(5개)===")

    for page in pages[:5]:
        print('='*50)

        print(f"코퍼스: {page['corpus']}")
        print(f"PDF 페이지: {page['pdf_page']}")
        print(f"사고유형 코드: {page['codes']}")
        print(f"원본 청크 ID: {page['chunk_ids']}")
    
    print("1단계 TEST 완료")

    # 2단계 테스트
    
    test_pages = pages[:IMAGE_TEST_LIMIT]

    for index, page_info in enumerate(test_pages, start=1):
        
        # manifest에서 추출한 정보
        corpus = page_info['corpus']
        pdf_page = page_info['pdf_page']
        codes = page_info['codes']

        # corpus로 PDF 파일 선택
        pdf_path = get_pdf_path(corpus)

        # 저장할 이미지 파일명 생성
        image_name = f"{corpus}_page_{pdf_page:04d}.png"

        # 이미지 저장 경로
        output_path = IMAGE_DIR / image_name

        # PDF 페이지 PNG 이미지로 변환
        saved_path = render_pdf_page(
            pdf_path = pdf_path,
            pdf_page = pdf_page,
            output_path= output_path
        )

        print("=" * 50)
        print(f"진행: {index}/{len(test_pages)}")
        print(f"코퍼스: {corpus}")
        print(f"PDF 페이지: {pdf_page}")
        print(f"사고유형 코드: {codes}")
        print(f"저장 경로: {saved_path}")
    
    print("\n=== 2단계 테스트 완료 ===")

    # 3단계 테스트
    print("\n=== 3단계: JSON 출력 구조 확인 ===")

    print("출력 모델:", PageExtraction.__name__)

    print(
        "최상위 필드:",
        list(PageExtraction.model_fields.keys())
    )

    print(
        "사고유형 필드:",
        list(AccidentRule.model_fields.keys())
    )

    print(
        "수정요소 필드:",
        list(Adjustment.model_fields.keys())
    )

    print("\n=== 3단계 테스트 완료 ===")

    # # 4단계 테스트
    # print("\n=== 4단계: Vision LLM 페이지별 분석 ===")

    # # target_page 디버깅
    # print("\n=== 47페이지 검색 디버깅 ===")

    # print("pages 자료형:", type(pages))
    # print("pages 개수:", len(pages))

    # for page in pages:
    #     if str(page["pdf_page"]) == "47":

    #         print("찾은 페이지:", page)
    #         print("corpus:", repr(page["corpus"]))
    #         print("pdf_page:", repr(page["pdf_page"]))
    #         print("pdf_page 자료형:", type(page["pdf_page"]))

    # # PDF 47페이지에 해당하는 데이터 선택(보3, 보4)
    # target_page = next(
    #     (
    #         page
    #         for page in pages
    #         if (
    #             page["corpus"] == "common_2023"
    #             and page["pdf_page"] == 47
    #         )
    #     ),
    #     None
    # )

    # if target_page is None:
    #     raise ValueError("PDF 47페이지 데이터를 찾지 못했습니다.")

    # # 47페이지 PNG 이미지
    # image_path = IMAGE_DIR / "common_2023_page_0047.png"

    # if not image_path.is_file():
    #     raise FileNotFoundError("이미지 파일이 없습니다.")

    # # 한 페이지 이미지를 전달하고
    # # 보3, 보4를 동시에 추출
    # result, response = extract_page_rules(
    #     image_path=image_path,
    #     codes= target_page["codes"]
    # )

    # # 추출 결과
    # print("\n=== Vision LLM JSON 결과 ===")

    # print(result.model_dump_json(indent=2))

    # # 요청한 사고유형과 실제 추출된 사고유형 비교
    # expected_codes = set(target_page["codes"])

    # extracted_codes = {
    #     rule.accident_code for rule in result.accidents
    # }

    # print("\n=== 사고유형 코드 확인 ===")
    # print(f"요청 코드: {sorted(expected_codes)}")
    # print(f"추출 코드: {sorted(extracted_codes)}")

    # if expected_codes == extracted_codes:
    #     print("[검증 통과] 사고유형 코드 일치")
    # else:
    #     print("[검증 실패] 사고유형 코드 불일치")

    # # 토큰사용량
    # if response.usage:
    #     print("\n=== 토큰 사용량 ===")
    #     print(f"입력 토큰: {response.usage.input_tokens}")
    #     print(f"출력 토큰: {response.usage.output_tokens}")
    #     print(f"총 토큰: {response.usage.total_tokens}")

    # print("\n=== 4단계 테스트 완료 ===")

    # # ========================================================
    # # 5단계 테스트: JSON 데이터 검증
    # # ========================================================

    # print("\n=== 5단계: 추출 결과 검증 ===")

    # validation = validate_page_extraction(
    #     expected_codes=target_page["codes"],
    #     result=result
    # )

    # print("검증 상태:", validation["status"])
    # print("요청 코드:", validation["expected_codes"])
    # print("추출 코드:", validation["extracted_codes"])

    # print("\n오류 목록:")
    # if validation["errors"]:
    #     for error in validation["errors"]:
    #         print("-", error)
    # else:
    #     print("없음")

    # print("\n확인 필요 항목:")
    # if validation["warnings"]:
    #     for warning in validation["warnings"]:
    #         print("-", warning)
    # else:
    #     print("없음")

    # print("\n=== 5단계 TEST 완료 ===")

    # # ========================================================
    # # 6단계: Vision LLM 추출 결과 JSON 저장
    # # ========================================================

    # # 저장 폴더 생성
    # RESULT_DIR.mkdir(parents=True, exist_ok=True)

    # # JSON 파일명 생성
    # output_file = RESULT_DIR / (
    #     f"{target_page['corpus']}_page_{target_page['pdf_page']:04d}.json"
    # )

    # # 추출 결과와 검증 결과 함께 저장
    # output_data = {
    #     "corpus": target_page["corpus"],
    #     "pdf_page": target_page["pdf_page"],
    #     "chunk_ids": target_page["chunk_ids"],
    #     "extraction": result.model_dump(),
    #     "validation": validation
    # }

    # # JSON 파일 저장
    # with output_file.open("w", encoding="utf-8") as f:
    #     json.dump(
    #         output_data,
    #         f,
    #         ensure_ascii=False,
    #         indent=2
    #     )

    # print(f"\nJSON 저장 완료: {output_file}")

    # ========================================================
    # 테스트: 여러 페이지 자동 분석
    # ========================================================

    process_vision_pages(
        pages=pages,
        limit=5
    )