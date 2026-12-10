#!/usr/bin/env bash
# 회의 기록(생성·종료 시각, 유지 시간, 개설자, 참가자)을 출력한다. 접속 정보는 루트 .env에서 읽는다.
#   ./tools/db_meetings.sh            최근 회의 목록
#   ./tools/db_meetings.sh 6dd2d9     그 코드 회의들의 참가자별 입장·퇴장 기록
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
set -a; source "$ROOT/.env"; set +a

PSQL="$(command -v psql || echo /opt/homebrew/opt/postgresql@17/bin/psql)"
export PGPASSWORD="$DB_PASSWORD"
q() { "$PSQL" -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" -d "$DB_NAME" -v ON_ERROR_STOP=1 -P footer=off "$@"; }

# 유지 시간: 진행 중이면 지금까지
if [[ $# -eq 0 ]]; then
  echo "== 회의 기록 (최근 50개) =="
  q <<'SQL'
SELECT m.code AS 코드, h.display_name AS 개설자,
               to_char(m.created_at, 'YYYY-MM-DD HH24:MI:SS') AS 생성,
               COALESCE(to_char(m.ended_at, 'YYYY-MM-DD HH24:MI:SS'), '진행 중') AS 종료,
               date_trunc('second', COALESCE(m.ended_at, NOW()) - m.created_at) AS 유지시간,
               COUNT(DISTINCT p.user_id) AS 참가자수,
               COALESCE(string_agg(DISTINCT u.display_name, ', '), '-') AS 참가자
        FROM meetings m
        JOIN users h ON h.user_id = m.host_user_id
        LEFT JOIN meeting_participants p USING (meeting_id)
        LEFT JOIN users u ON u.user_id = p.user_id
        GROUP BY m.meeting_id, h.display_name
        ORDER BY m.created_at DESC
        LIMIT 50;
SQL
else
  # 코드는 지난 회의와 겹칠 수 있어서 생성 시각으로 구분해 보여 준다
  echo "== 회의 $1 참가 기록 =="
  q -v code="$1" <<'SQL'
SELECT to_char(m.created_at, 'MM-DD HH24:MI') AS 회의생성, u.display_name AS 참가자, u.email AS 이메일,
               to_char(p.joined_at, 'YYYY-MM-DD HH24:MI:SS') AS 입장,
               COALESCE(to_char(p.left_at, 'YYYY-MM-DD HH24:MI:SS'), '참여 중') AS 퇴장,
               date_trunc('second', COALESCE(p.left_at, NOW()) - p.joined_at) AS 머문시간
        FROM meetings m
        JOIN meeting_participants p USING (meeting_id)
        JOIN users u ON u.user_id = p.user_id
        WHERE m.code = :'code'
        ORDER BY m.created_at DESC, p.joined_at;
SQL
fi
