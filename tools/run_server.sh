#!/usr/bin/env bash
# config.toml의 주소·포트·런타임(기본 KERNIX)으로 서버를 띄우고, 한 화면에서 PostgreSQL 상태와 서버 로그를 계속 보여 준다.
# Ctrl+C면 서버와 이 컴퓨터의 PostgreSQL도 함께 끈다. 브라우저로 더 자세히 보려면 관리자 페이지 /admin
#   ./tools/run_server.sh                         config.toml대로
#   MODEL_RUNTIME=tflite ./tools/run_server.sh    TFLite로 (KERNIX를 못 쓰는 컴퓨터는 서버가 알아서 TFLite)
#   HOST=0.0.0.0 PORT=8443 ./tools/run_server.sh --ssl-keyfile certs/key.pem --ssl-certfile certs/cert.pem
#                                                 (뒤에 붙인 인자는 uvicorn에 그대로 넘긴다)
#   INTERVAL=5 LOG_LINES=30 ./tools/run_server.sh 화면 갱신 간격(초)과 보여 줄 로그 줄 수
# 로그는 logs/server.log에 계속 쌓인다 (실행마다 구분선). 다른 창에서 전체 로그: tail -f logs/server.log
set -euo pipefail
[[ -n "${LC_ALL:-}" ]] || export LC_CTYPE=UTF-8  # 한글 로그를 글자 단위로 자르고, 변수 이름 뒤 한글을 이름으로 읽지 않게

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
set -a; source .env; set +a

# 주소·포트 기본값은 config.toml [server] (없으면 127.0.0.1:8000)
read -r CFG_HOST CFG_PORT < <(uv run --quiet python -c '
import tomllib, pathlib
p = pathlib.Path("config.toml")
s = tomllib.loads(p.read_text(encoding="utf-8")).get("server", {}) if p.exists() else {}
print(s.get("host", "127.0.0.1"), s.get("port", 8000))')
HOST="${HOST:-$CFG_HOST}" PORT="${PORT:-$CFG_PORT}" INTERVAL="${INTERVAL:-2}" LOG_LINES="${LOG_LINES:-15}"
LOG="$ROOT/logs/server.log"
PG_BIN=/opt/homebrew/opt/postgresql@17/bin
PSQL="$(command -v psql || echo "$PG_BIN/psql")"
PG_ISREADY="$(command -v pg_isready || echo "$PG_BIN/pg_isready")"
export PGPASSWORD="$DB_PASSWORD" PYTHONUNBUFFERED=1  # print가 로그 파일에 바로 쓰이게
q() { "$PSQL" -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" -d "$DB_NAME" -v ON_ERROR_STOP=1 -P footer=off -c "$1" 2>&1 || true; }
pg_up() { "$PG_ISREADY" -q -h "$DB_HOST" -p "$DB_PORT"; }
db_is_local() { [[ "$DB_HOST" == localhost || "$DB_HOST" == 127.0.0.1 ]]; }
stop_db() {
  db_is_local && pg_up || return 0
  # 다른 프로그램(psql 등)이 연결돼 있으면 그대로 둔다. 연결이 남은 채 끄면 정상 종료가 안 된다
  local others
  others="$("$PSQL" -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" -d "$DB_NAME" -Atc "SELECT count(*) FROM pg_stat_activity WHERE backend_type = 'client backend' AND pid <> pg_backend_pid()" 2>/dev/null)"
  if [[ "$others" != 0 ]]; then
    echo "PostgreSQL은 켜 둡니다 (다른 연결: ${others:-확인 못 함}). 끄려면: brew services stop postgresql@17"
  elif brew services stop postgresql@17 >/dev/null; then
    echo "PostgreSQL도 껐습니다."
  else
    echo "PostgreSQL을 끄지 못했습니다: brew services info postgresql@17" >&2
  fi
}

# 1. 런타임은 서버(main.py)가 정한다: MODEL_RUNTIME 환경변수 > config.toml > tflite, KERNIX를 못 쓰면 tflite

# 2. PostgreSQL: 이 컴퓨터의 DB가 꺼져 있으면 Homebrew 서비스로 켠다 (run: 로그인할 때 저절로 켜지게 등록하지 않는다)
if ! pg_up; then
  db_is_local || { echo "PostgreSQL($DB_HOST:$DB_PORT)에 연결할 수 없습니다." >&2; exit 1; }
  echo "PostgreSQL이 꺼져 있어 켭니다..."
  brew services run postgresql@17 >/dev/null
  for _ in $(seq 20); do pg_up && break; sleep 0.5; done
  pg_up || { echo "PostgreSQL을 켜지 못했습니다: brew services info postgresql@17" >&2; exit 1; }
fi

# 3. 포트가 이미 쓰이고 있으면 멈춘다 (다른 서버가 떠 있는 경우)
if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "포트 ${PORT}를 이미 쓰고 있습니다:" >&2; lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >&2; exit 1
fi

# 4. 서버 시작. 로그는 파일로 보내고, 이번 실행의 로그는 FROM번째 줄부터다
mkdir -p logs
echo "===== $(date '+%F %T') 시작: $HOST:$PORT =====" >> "$LOG"
FROM=$(( $(wc -l < "$LOG") + 1 ))
uv run uvicorn model_api_test.main:app --app-dir src --host "$HOST" --port "$PORT" "$@" >> "$LOG" 2>&1 &
SERVER=$!
STARTED="$(date '+%F %T')"
stop_server() {
  set +e  # 종료된 서버의 wait는 143을 돌려준다. set -e면 거기서 멈춰 안내 문구가 안 나온다
  trap '' INT TERM HUP  # 끄는 중에 Ctrl+C를 또 눌러도 끝까지 끈다
  kill "$SERVER" 2>/dev/null
  wait "$SERVER" 2>/dev/null
  echo; echo "서버를 껐습니다. 로그: $LOG"
  stop_db
}
trap stop_server EXIT
trap 'exit 0' INT TERM HUP

echo "서버 시작 중 (모델 로딩에 몇 초 걸립니다)..."
until tail -n +"$FROM" "$LOG" | grep -q "Application startup complete"; do
  kill -0 "$SERVER" 2>/dev/null || { echo "서버가 시작하지 못했습니다:" >&2; tail -n +"$FROM" "$LOG" | tail -n 20 >&2; trap - EXIT; stop_db; exit 1; }
  sleep 0.5
done

# 서버가 실제로 고른 런타임 (시작 로그의 "KERNIX Model" / "TFLite Model")
RUNTIME=tflite; tail -n +"$FROM" "$LOG" | grep -q "KERNIX Model" && RUNTIME=kernix

# 5. 모니터링: INTERVAL초마다 DB 상태와 로그 끝부분을 다시 그린다
scheme=http; [[ " $* " == *" --ssl-certfile "* ]] && scheme=https
while kill -0 "$SERVER" 2>/dev/null; do
  cols=$(tput cols 2>/dev/null || echo 160)
  screen="$(
    echo "SORI 서버 $scheme://$HOST:$PORT (관리자 페이지 /admin) | 런타임 $RUNTIME | PID $SERVER | 시작 $STARTED | 갱신 $(date '+%T') | Ctrl+C 종료"
    echo
    if pg_up; then
      echo "== PostgreSQL ($DB_HOST:$DB_PORT/$DB_NAME) 연결됨 =="
      q "SELECT pg_size_pretty(pg_database_size(current_database())) AS \"DB 크기\",
                (SELECT count(*) FROM pg_stat_activity WHERE datname = current_database()) AS \"DB 연결 수\",
                (SELECT count(*) FROM users) AS \"회원 수\",
                (SELECT count(*) FROM meetings WHERE created_at >= CURRENT_DATE) AS \"오늘 회의\";"
      # 접속 판정은 tools/db_users.sh와 같다: 유효한 세션 중 3분 안에 heartbeat가 온 것
      echo "== 접속 중인 사용자 =="
      q "SELECT u.email, u.display_name AS 이름, COUNT(*) AS 탭수,
                to_char(MAX(s.last_activity_at), 'HH24:MI:SS') AS 마지막활동
         FROM user_sessions s JOIN users u USING (user_id)
         WHERE s.revoked_at IS NULL AND s.expires_at > NOW() AND s.last_activity_at > NOW() - INTERVAL '3 minutes'
         GROUP BY u.email, u.display_name ORDER BY 마지막활동 DESC;"
      echo "== 진행 중인 회의 =="
      q "SELECT m.code AS 코드, h.display_name AS 개설자, to_char(m.created_at, 'HH24:MI:SS') AS 생성,
                date_trunc('second', NOW() - m.created_at) AS 유지시간,
                COALESCE(string_agg(u.display_name, ', ') FILTER (WHERE p.left_at IS NULL), '-') AS 참가자
         FROM meetings m JOIN users h ON h.user_id = m.host_user_id
         LEFT JOIN meeting_participants p USING (meeting_id) LEFT JOIN users u ON u.user_id = p.user_id
         WHERE m.ended_at IS NULL GROUP BY m.meeting_id, h.display_name ORDER BY m.created_at;"
    else
      echo "== PostgreSQL ($DB_HOST:$DB_PORT) 연결 안 됨 =="
      echo
    fi
    echo "== 서버 로그 (최근 ${LOG_LINES}줄, 전체: $LOG) =="
    tail -n +"$FROM" "$LOG" | tail -n "$LOG_LINES" | cut -c1-"$cols"
  )"
  printf '\033[H\033[2J'  # 화면 지우기 (clear는 TERM이 없으면 실패)
  printf '%s\n' "$screen"
  sleep "$INTERVAL"
done

echo "서버가 종료되었습니다. 마지막 로그:"
tail -n +"$FROM" "$LOG" | tail -n 20
exit 1
