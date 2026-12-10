#!/usr/bin/env bash
# 현재 로그인된 사용자와 회원가입자 목록을 출력한다. 접속 정보는 루트 .env에서 읽는다.
#   ./tools/db_users.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
set -a; source "$ROOT/.env"; set +a

PSQL="$(command -v psql || echo /opt/homebrew/opt/postgresql@17/bin/psql)"
export PGPASSWORD="$DB_PASSWORD"
q() { "$PSQL" -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" -d "$DB_NAME" -v ON_ERROR_STOP=1 -P footer=off -c "$1"; }

# 유효한 세션(main.py get_session_user와 같은 조건) 중 3분 안에 heartbeat(1분 간격)가 온 것만 접속 중으로 본다
echo "== 현재 로그인된 사용자 =="
q "SELECT u.email, u.display_name,
          COUNT(*)                                             AS 탭수,
          to_char(MAX(s.created_at), 'YYYY-MM-DD HH24:MI')       AS 최근로그인,
          to_char(MAX(s.last_activity_at), 'YYYY-MM-DD HH24:MI:SS') AS 마지막활동
   FROM user_sessions s JOIN users u USING (user_id)
   WHERE s.revoked_at IS NULL AND s.expires_at > NOW()
     AND s.last_activity_at > NOW() - INTERVAL '3 minutes'
   GROUP BY u.email, u.display_name
   ORDER BY 최근로그인 DESC;"

echo "== 회원가입자 목록 =="
q "SELECT email, display_name, to_char(created_at, 'YYYY-MM-DD HH24:MI') AS 가입일
   FROM users ORDER BY created_at;"
