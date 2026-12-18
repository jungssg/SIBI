from http import client
import os
import secrets

from time import monotonic
from threading import Lock
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from supabase import create_client
from pwdlib import PasswordHash
from pydantic import Field
from fastapi import HTTPException

from fastapi import Request
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# from backend.test_supabase import response

app = FastAPI(title="SIBI API")


# 프로젝트 최상위의 env/.env 사용
BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR.parent / "env" / ".env"

load_dotenv(ENV_PATH)

supabase = create_client(
    os.environ["SUPABASE_URL"],
    os.environ["SUPABASE_SECRET_KEY"]
)

password_hasher = PasswordHash.recommended()

# 사건 조회 인증 제한
MAX_FAILED_ATTEMPTS = 10
LIMIT_SECONDS = 15*60

# (사건번호, IP)별 인증 실패 기록
failed_lookups = {}
lookup_lock = Lock()


# 실패시 기록, 처리
def check_lookup_limit(key):
    now = monotonic()

    with lookup_lock:
        attempts = failed_lookups.get(key, [])
        # 최근 15분 이내의 실패만 남김
        attempts = [
            t for t in attempts
            if now - t < LIMIT_SECONDS
        ]

        if attempts:
            failed_lookups[key] = attempts
        else:
            failed_lookups.pop(key, None)
        
        # 10회 실패했으면 차단
        if len(attempts) >= MAX_FAILED_ATTEMPTS:
            remaining = int(LIMIT_SECONDS - (now - attempts[-1]) + 1)

            raise HTTPException(
                status_code = 429,
                detail = "조회 시도 횟수를 초과했습니다. 15분 후 다시 시도해주세요.",
                headers = {"Retry-After": str(remaining)}
            )

def record_lookup_failure(key):
    now = monotonic()

    with lookup_lock:
        attempts = failed_lookups.get(key, [])

        attempts = [
            t for t in attempts
            if now - t < LIMIT_SECONDS
        ]

        attempts.append(now)
        failed_lookups[key] = attempts


def clear_lookup_failure(key):
    with lookup_lock:
        failed_lookups.pop(key, None)



# React 개발 서버의 요청 허용
app.add_middleware(
    CORSMiddleware,
    allow_origins=['http://localhost:5173'],
    allow_credentials=False,
    allow_methods=['GET', 'POST'],
    allow_headers=['Content-Type'],
)


class TestRequest(BaseModel):  #테스트
    message: str


# 사건 정보 형식
class AccidentForm(BaseModel):
    date: str
    time: str =""
    roadType: str
    weather: str = ""
    location: str = ""
    accidentType: str

    aDirection: str
    bDirection: str
    aSignal: str
    bSignal: str
    aSpeed: str = ""
    bSpeed: str = ""

    collision: str
    impactA: str = ""
    impactB: str = ""
    description: str

    dashcam: str = ""
    evidence: str = ""


class AccidentTestRequest(BaseModel):
    form: AccidentForm


# 사건 등록 요청
class CaseCreateRequest(BaseModel):
    form: AccidentForm
    password: str = Field(min_length=8, max_length=128)


# 사건 조회 요청
class CaseLookupRequest(BaseModel):
    case_number: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=128)



@app.get("/health")
def health():
    return {'status': 'ok'}

@app.post("/api/v1/test")
def test_connection(data: TestRequest):
    print('React에서 받은 데이터:', data.message)

    return {
        'success': True,
        'received_message': data.message,
        'reply': 'FastAPI가 React의 요청을 정상적으로 받았습니다.'
    }

@app.post("/api/v1/test/accident")
def test_accident(data: AccidentTestRequest):
    accident = data.form

    print("==== 사고 데이터 수신 ====")
    print(accident.model_dump_json(indent=2))

    return {
        "success": True,
        "message": '사고 정보를 정상적으로 수신했습니다.',
        "received_fields": len(accident.model_fields_set),
        "accident_summary": {
            'date': accident.date,
            'road_type': accident.roadType,
            'accident_type': accident.accidentType,
            'a_direction': accident.aDirection,
            'b_direction': accident.bDirection,
            'description': accident.description
        }
    }

@app.post("/api/v1/cases", status_code=201)
def create_case(data: CaseCreateRequest):
    # 1. 사건번호 생성
    year = datetime.now(timezone.utc).year

    case_number = (
        f"SIBI-{year}-"
        f"{secrets.token_hex(8).upper()}"
    )

    # 2. 비밀번호 해시 생성
    hashed_password = password_hasher.hash(
        data.password
    )

    # 3. Supabase에 저장할 데이터
    record = {
        "case_number": case_number,
        "password_hash": hashed_password,
        "accident_data": data.form.model_dump(),
        "status": "RECEIVED",
        "input_version": 1
    }

    # 4. Supabase INSERT
    try:
        response = (
            supabase.table("sibi_cases")
            .insert(record)
            .execute()
        )

        if not response.data:
            raise RuntimeError("INSERT 결과가 없습니다.")

    except Exception:
        # DB 오류 세부정보는 사용자 노출X
        raise HTTPException(
            status_code=500,
            detail = "사건 저장 중 오류가 발생했습니다."
        )

    # 5. React에 반환할 응답
    saved = response.data[0]

    return {
        "success": True,
        "message": "사건이 정상적으로 등록되었습니다.",
        "case_id": saved["id"],
        "case_number": saved["case_number"],
        "status": saved["status"],
        "input_version": saved["input_version"]
    }


@app.post("/api/v1/cases/lookup")
def lookup_case(data: CaseLookupRequest, request: Request):
    # 1. 사건번호 정리
    case_number = data.case_number.strip().upper()

    # 2. 요청자 IP 확인
    client_ip = (
        request.client.host
        if request.client
        else "unknown"
    )

    # 3. 인증 실패 기록의 구분값
    lookup_key = (case_number, client_ip)

    # 4. 조회 시도 횟수 검사
    check_lookup_limit(lookup_key)

    # 5. Supabase 사건 조회
    try:
        response = (
            supabase.table("sibi_cases")
            .select(
                "id, case_number, password_hash, "
                "accident_data, status, input_version, "
                "created_at, updated_at"
            )
            .eq("case_number", case_number)
            .limit(1)
            .execute()
        )
    except Exception as e:
        print("===== Supabase 조회 오류 =====")
        print(type(e).__name__)
        print(str(e))
        
        raise HTTPException(
            status_code=500,
            detail = "사건 조회 중 서버 오류가 발생했습니다."
        ) from e
    
    # 6. 조회 결과
    saved_case = (
        response.data[0]
        if response.data
        else None
    )

    # 7. 비밀번호 검증
    password_valid = False

    if saved_case:
        password_valid = password_hasher.verify(
            data.password,
            saved_case["password_hash"]
        )
    
    # 8. 인증 실패
    if not password_valid:
        record_lookup_failure(lookup_key)

        raise HTTPException(
            status_code = 401,
            detail = "사건번호 또는 비밀번호가 일치하지 않습니다."
        )
    
    # 9. 인증 성공 시 실패 기록 초기화
    clear_lookup_failure(lookup_key)

    # 10. 비밀번호 해시를 제외한 사건 정보 반환
    return {
        "success": True,
        "message": "사건 조회에 성공했습니다.",
        "case": {
            "id": saved_case["id"],
            "case_number": saved_case["case_number"],
            "accident_data": saved_case["accident_data"],
            "status": saved_case["status"],
            "input_version": saved_case["input_version"],
            "created_at": saved_case["created_at"],
            "updated_at": saved_case["updated_at"]
        }
    }


