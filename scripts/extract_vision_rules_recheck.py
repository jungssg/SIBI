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

# 검토가 필요한 7개 페이지만 재분석 (기존 전체 결과는 유지)
RECHECK_PAGES = {
    ("common_2023", 90),   # 보22: 조건별 기본 과실
    ("common_2023", 114),  # 보31·보32: 통합 기준 및 - 표시
    ("common_2023", 214),  # 차5-1: B 신호별 기본 과실
    ("common_2023", 232),  # 차8-1: 서행불이행 명칭
    ("common_2023", 340),  # 차32-1: 번호 병합 셀
    ("common_2023", 445),  # 차54-3: 수정요소 명칭
    ("common_2023", 563),  # 거10-3·거10-4: 자전거도로 항목
}

# 보31의 기준 통합 관계: PDF의 이어지는 해설과 대조해 사용하는 검토용 메타데이터
KNOWN_REFERENCES = {"보31": "보32"}

# Vision LLM 추출 결과 저장 폴더
# RESULT_DIR = ROOT / "rag" / "vision" / "results"
RESULT_DIR = ROOT / "rag" / "vision" / "results_recheck_v1"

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
    value: int | None = Field(
        description="원본 표의 과실비율('-'는 숫자로 변환하지 않고 null)"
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
        "확인불가",
        "기준통합"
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

[조건별 기본 과실비율 — 중요]
- 기본 과실비율이 (가), (나), (다)처럼 여러 열/행으로 분리되면,
  각 조건의 당사자별 숫자를 독립된 base_fault 항목으로 추출한다.
- party는 A, B, 보행자처럼 당사자만 저장하고, 조건은 scenario에 별도로 적는다.
- 예컨대 B차량 진입 시 녹색·황색·적색 조건이 있으면
  A와 B의 동일 조건에 완전히 같은 scenario 문자열을 지정한다.
- 각 조건의 의미는 그림과 표의 사고 설명을 보고 원문대로 적는다.
- 공통 수정요소는 조건별로 중복 생성하지 않는다.

[대시 기호와 통합 기준 — 중요]
- 기본 과실이 '-'라고 표기되어 있으면 value=null, original_value='-'로 기록한다.
- 원문의 '-'는 숫자 0을 뜻한다고 가정하지 않는다.
- 이 페이지에서 통합·준용 대상이 확인되지 않는다면 reference_code를 추측하지 않는다.
- 수정요소의 '-'가 기준 통합으로 인해 사용되지 않는 항목이면
  value=null, value_status='기준통합'으로 표시한다.
- 조정값이 0인 경우는 원문에 명시된 숫자 0일 때만 사용한다.
- 행 번호가 세로로 병합돼 있으면 해당 번호가 여러 행에 공통임을 인식한다.
- 조정값이나 명칭이 분명하면 단순 설명을 uncertainties로 작성하지 않는다.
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
    """요청 코드, 조건별 과실, 수정요소의 구조를 검사한다.

    PASS는 데이터 구조 검사 통과일 뿐, PDF 원문 대조를 대신하지 않는다.
    통합/준용 기준은 참조값 확인이 필요하므로 REVIEW 상태를 유지한다.
    """
    errors: list[str] = []
    warnings: list[str] = []
    extracted_codes = [item.accident_code for item in result.accidents]

    missing_codes = sorted(set(expected_codes) - set(extracted_codes))
    extra_codes = sorted(set(extracted_codes) - set(expected_codes))
    duplicate_codes = sorted(
        code for code, count in Counter(extracted_codes).items() if count > 1
    )

    if missing_codes:
        errors.append(f"누락된 사고유형: {missing_codes}")
    if extra_codes:
        errors.append(f"예상하지 않은 사고유형: {extra_codes}")
    if duplicate_codes:
        errors.append(f"중복된 사고유형: {duplicate_codes}")

    for accident in result.accidents:
        code = accident.accident_code
        if not accident.base_fault:
            errors.append(f"{code}: 기본 과실비율 항목 자체가 누락됨")

        # scenario별 A/B 합계를 별도로 확인한다. 같은 시나리오의 당사자 중복도 검사.
        scenario_groups: dict[str, dict[str, int]] = defaultdict(dict)
        for fault in accident.base_fault:
            if not fault.party.strip():
                errors.append(f"{code}: 기본 과실비율의 당사자 누락")
                continue
            if fault.value is None:
                if fault.original_value == "-":
                    if fault.reference_code:
                        warnings.append(
                            f"{code}: '-' 표시, {fault.reference_code} 참조 기준 검토 필요"
                        )
                    else:
                        warnings.append(f"{code}: '-' 표시, 적용 기준 검토 필요")
                else:
                    warnings.append(f"{code}: 기본 과실비율 수치 확인 필요")
                continue
            if not 0 <= fault.value <= 100:
                errors.append(f"{code}: 기본 비율 범위 오류 ({fault.party}: {fault.value})")
            group_key = (fault.scenario or "").strip()
            if fault.party in scenario_groups[group_key]:
                errors.append(f"{code}: {group_key or '기본'} 조건의 {fault.party} 중복")
            scenario_groups[group_key][fault.party] = fault.value

        # 조건이 2개 이상인데 모두 scenario가 비어 있다면 각 비율이 섞일 수 있다.
        if len(accident.base_fault) > 2 and all(
            not f.scenario for f in accident.base_fault
        ):
            warnings.append(f"{code}: 여러 기본 비율에 scenario가 없음")

        for scenario, parties in scenario_groups.items():
            # 보행자는 한쪽 값만 있을 수 있으므로 A/B가 둘 다 있을 때만 합계 검사
            if "A" in parties and "B" in parties and parties["A"] + parties["B"] != 100:
                errors.append(
                    f"{code}: {scenario or '기본'} A/B 합계 오류 "
                    f"({parties['A']}+{parties['B']})"
                )

        for index, adj in enumerate(accident.adjustments, start=1):
            if not adj.party.strip():
                errors.append(f"{code}: {index}번 수정요소 당사자 누락")
            if not adj.condition.strip():
                errors.append(f"{code}: {index}번 수정요소 명칭 누락")
            if adj.value_status == "적용값":
                if adj.value is None:
                    errors.append(f"{code}: {index}번 적용값인데 숫자가 없음")
            elif adj.value is not None:
                errors.append(
                    f"{code}: {index}번 상태={adj.value_status}, 값={adj.value} 불일치"
                )
            if adj.value_status == "확인불가":
                warnings.append(f"{code}: {index}번 수정요소 조정값 판독 필요")
            elif adj.value_status == "기준통합":
                warnings.append(f"{code}: {index}번 수정요소 기준 통합 확인 필요")

        for message in accident.uncertainties:
            warnings.append(f"{code}: {message}")

    warnings.extend(result.page_uncertainties)
    status = "FAIL" if errors else "REVIEW" if warnings else "PASS"
    return {
        "status": status,
        "expected_codes": expected_codes,
        "extracted_codes": extracted_codes,
        "errors": errors,
        "warnings": warnings,
    }


def enrich_known_references(result: PageExtraction) -> None:
    """이미 PDF 해설에서 확인된 참조관계를 수치 변경 없이 보완한다.

    보31의 '-'를 0으로 바꾸지 않고, 참조 관계만 부여한다.
    """
    for accident in result.accidents:
        reference = KNOWN_REFERENCES.get(accident.accident_code)
        if not reference:
            continue
        for fault in accident.base_fault:
            if fault.value is None and fault.original_value == "-":
                if fault.reference_code is None:
                    fault.reference_code = reference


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
    target_pages = pages[:limit]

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

            # 4. PDF 해설에 확인된 참조 관계를 수치 변경 없이 연결
            enrich_known_references(result)

            # 5. JSON 추출 결과 검증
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
    # 1. 기존 manifest를 읽어서 전체 178개 페이지 그룹을 구성
    manifest = load_manifest(MANIFEST_PATH)
    pages = group_by_page(manifest)
    print(f"전체 처리 대상: {len(pages)}페이지")

    # 2. 이번에 확인이 필요한 7개 페이지만 선택
    recheck_pages = [
        page for page in pages
        if (page["corpus"], page["pdf_page"]) in RECHECK_PAGES
    ]
    print(f"재분석 대상: {len(recheck_pages)}페이지")
    for page in recheck_pages:
        print(f"- {page['corpus']} / {page['pdf_page']}페이지 / {page['codes']}")

    if len(recheck_pages) != len(RECHECK_PAGES):
        found = {(p["corpus"], p["pdf_page"]) for p in recheck_pages}
        raise ValueError(f"manifest에 없는 재분석 대상: {RECHECK_PAGES - found}")

    # 3. 기존 전체 결과는 건드리지 않고 별도 결과 폴더에 저장
    #    같은 폴더에 결과가 있으면 재호출하지 않고 SKIP한다.
    process_vision_pages(pages=recheck_pages, limit=len(recheck_pages))
