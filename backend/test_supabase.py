import os
from pathlib import Path

from dotenv import load_dotenv
from supabase import create_client

# 1. 현재 위치
BASE_DIR = Path(__file__).resolve().parent

# 2. 프로젝트 최상위 env/.env 경로
ENV_PATH = BASE_DIR.parent / "env" / ".env"

# 3. 환경변수
load_dotenv(ENV_PATH)

# 4. Supabase 연결 정보
supabase_url = os.environ["SUPABASE_URL"]
supabase_key = os.environ["SUPABASE_SECRET_KEY"]

# 5. Supabase 클라이언트 생성
supabase = create_client(
    supabase_url,
    supabase_key
)

# 6. sibi_cases 테이블 조회
response = (
    supabase.table('sibi_cases')
    .select("id, case_number")
    .limit(1)
    .execute()
)


print("Supabase 연결 및 Select")
print("조회 결과:", response.data)