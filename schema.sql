-- 회원가입/로그인 테이블 (main.py의 SQL과 맞춘다). 여러 번 실행해도 안전하다.
--   psql -d sori -f schema.sql

CREATE TABLE IF NOT EXISTS users (
    user_id       UUID PRIMARY KEY,
    email         TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    display_name  TEXT NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 마이페이지(/api/me)용 컬럼. 이미 만든 DB에도 추가되게 ALTER로 둔다
ALTER TABLE users ADD COLUMN IF NOT EXISTS language_code TEXT NOT NULL DEFAULT 'ko-KR';
ALTER TABLE users ADD COLUMN IF NOT EXISTS profile_image TEXT;

CREATE TABLE IF NOT EXISTS user_sessions (
    session_id       UUID PRIMARY KEY,
    user_id          UUID NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    token_hash       TEXT NOT NULL UNIQUE,
    created_at       TIMESTAMPTZ NOT NULL,
    last_activity_at TIMESTAMPTZ NOT NULL,
    expires_at       TIMESTAMPTZ NOT NULL,
    revoked_at       TIMESTAMPTZ
);

-- 회의 기록. 실시간 연결(WebSocket)은 서버 메모리(main.py rooms)에만 있다.
-- 코드는 6자리라 지난 회의와 겹칠 수 있어서, 진행 중(ended_at IS NULL)인 회의끼리만 겹치지 않게 한다.
CREATE TABLE IF NOT EXISTS meetings (
    meeting_id   UUID PRIMARY KEY,
    code         TEXT NOT NULL,
    host_user_id UUID NOT NULL REFERENCES users(user_id),
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    ended_at     TIMESTAMPTZ
);
CREATE UNIQUE INDEX IF NOT EXISTS meetings_open_code ON meetings(code) WHERE ended_at IS NULL;

-- 참가 기록: 입장할 때 한 행, 나갈 때 left_at
CREATE TABLE IF NOT EXISTS meeting_participants (
    participant_id BIGSERIAL PRIMARY KEY,
    meeting_id     UUID NOT NULL REFERENCES meetings(meeting_id),
    user_id        UUID NOT NULL REFERENCES users(user_id),
    joined_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    left_at        TIMESTAMPTZ
);
