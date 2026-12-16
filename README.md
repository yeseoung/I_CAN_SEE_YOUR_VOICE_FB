# SORI (소리)

**수어사용자와 비수어사용자의 글로벌 협업을 위한 플랫폼.** 웹캠에 보이는 지문자(손가락으로 쓰는 글자)를 실시간으로 읽어 화상회의 자막으로 띄우는 웹 앱입니다.

- **한글 지문자 31자**(자음·모음)와 **영어 지문자 A–Z**(미국 수어, ASL)를 인식합니다.
- 손 찾기는 브라우저에서 합니다. 인식 서버로는 **영상이 아니라 손 관절 좌표만** 보냅니다.
- 화상과 음성은 참가자끼리 직접 주고받습니다(WebRTC). 서버는 연결 정보와 자막만 중계합니다.
- 왼손과 오른손 모두 쓸 수 있습니다.

> **졸업 프로젝트 프로토타입입니다.** 실제 서비스로 공개하기 전에 [알려진 한계](#알려진-한계)를 확인하세요.

## 목차

- [전체 구조](#전체-구조)
- [인식 모델](#인식-모델)
- [실행하기](#실행하기)
- [외부에서 접속하기 (Cloudflare Tunnel)](#외부에서-접속하기-cloudflare-tunnel)
- [사용법](#사용법)
- [설정](#설정)
- [데이터베이스](#데이터베이스)
- [API](#api)
- [프로젝트 구성](#프로젝트-구성)
- [테스트](#테스트)
- [알려진 한계](#알려진-한계)

## 전체 구조

```mermaid
flowchart LR
    subgraph A["브라우저 A"]
        CAM["웹캠"] --> MP["MediaPipe<br/>손 관절 21개"]
        UI["회의 화면<br/>자모 조합, 자막"]
    end
    B["브라우저 B"]
    CF["Cloudflare Tunnel<br/>(외부 접속용, 선택)"]
    subgraph S["서버 (FastAPI, 8000번 포트)"]
        SIGN["/ws/sign<br/>특징 계산, 글자 확정"] --> RT["지문자 모델<br/>KERNIX 또는 TFLite"]
        ROOM["/ws/room<br/>연결 정보, 자막 중계"]
        REST["REST API"]
    end
    DB[("PostgreSQL")]
    MP -- "좌표(JSON)" --> CF --> SIGN
    SIGN -- "확정된 글자" --> UI
    UI --> ROOM --> B
    REST --> DB
    ROOM --> DB
    A <-. "영상·음성 (WebRTC, 직접 연결)" .-> B
```

| 부분 | 사용 기술 |
|---|---|
| 화면 | React 19와 htm(esm.sh에서 받음, 빌드 과정 없음), CSS |
| 손 찾기 | MediaPipe HandLandmarker(`@mediapipe/tasks-vision` 1.1.1), 브라우저에서 실행 |
| 서버 | Python 3.12, FastAPI, uvicorn, WebSocket |
| 모델 실행 | [KERNIX](https://github.com/yeseoung/KERNIX)(Apple Silicon) 또는 TensorFlow Lite |
| 데이터베이스 | PostgreSQL 17, SQLAlchemy, psycopg 3 |
| 로그인 | Argon2 비밀번호 해시, 서버에는 토큰의 SHA-256 해시만 저장 |
| 화상 연결 | WebRTC, Google 공개 STUN 서버 |
| 외부 접속 | Cloudflare Tunnel(`cloudflared`) |

### 글자 하나가 자막이 되기까지

1. 브라우저가 33ms마다(최대 초당 30번) 손 관절 21개의 좌표를 찾아 서버로 보냅니다. 응답을 기다리지 않고 3장까지 이어 보냅니다.
2. 서버가 글자를 쓰는 손을 고르고, 왼손이면 좌우를 뒤집습니다.
3. 좌표를 손의 크기와 위치에 영향받지 않는 특징 75개로 바꿉니다.
4. 모델이 글자별 확률을 계산합니다.
5. 같은 글자가 기준 이상의 확률로 3번 이어지면 글자를 확정합니다.
6. 브라우저가 자모를 한글로 조합해 내 화면과 상대 화면에 자막으로 띄웁니다.

## 인식 모델

모델 파일은 5종이고, 서버는 기본으로 `v2.1`, `v3`, `asl`을 올립니다.

| 서버 이름 | 화면 표시 | 글자 | 구조 | 입력(프레임 × 특징) | 파라미터 | 특징 |
|---|---|---|---|---|---:|---|
| `v1` | | 한글 31자 | LSTM | 10 × 55 | 33,823 | 첫 모델. 한 사람의 영상으로 학습해 다른 사람의 손은 잘 읽지 못함 |
| `v2` | | 한글 31자 | Conv1D | 10 × 75 | 30,966 | 17명의 데이터로 학습. 손가락 길이 특징 추가 |
| **`v2.1`** | **V2 (기본)** | 한글 31자 | Conv1D | 10 × 75 | 30,966 | v2에 직접 녹화한 70클립을 더해 다시 학습. 움직임까지 보고 판단 |
| **`v3`** | **V3** | 한글 31자 | Dense | 1 × 75 | 56,502 | 장면 하나로 판단해 10프레임을 기다리지 않음. 빠르게 이어 쓰면 글자가 빠짐 |
| **`asl`** | **영어** | A–Z 26자 | Dense | 1 × 75 | 55,857 | 사진과 직접 녹화로 학습. 겹침 글자(`LL`) 입력 지원 |

### 구조

```
v1        입력 (10, 55) → LSTM 64 → Dense 32 (ReLU) → Dense 31 (softmax)

v2, v2.1  입력 (10, 75) → Normalization
          → Conv1D 64, 커널 3 (ReLU) → Conv1D 64, 커널 3 (ReLU)
          → [평균 풀링 + 최대 풀링] → Dropout 0.3 → Dense 31 (softmax)

v3, asl   입력 (1, 75) → Normalization → Flatten
          → Dense 256 (ReLU) → Dropout 0.3
          → Dense 128 (ReLU) → Dropout 0.3
          → Dense 31 (v3) 또는 Dense 26 (asl) (softmax)
```

### 입력 특징

| 특징 | 개수 | 내용 | 사용 모델 |
|---|---:|---|---|
| 뼈 방향 | 40 | 손 뼈 20개가 향하는 방향 (x, y) | 전체 |
| 관절 각도 | 15 | 이어진 뼈 사이의 각도 | 전체 |
| 뼈 길이 비율 | 20 | 뼈 길이 ÷ 손바닥 길이. 카메라 쪽으로 향해 짧아 보이는 손가락을 알려 줌 | `v1` 제외 |

### 글자 확정 규칙

| | `v1` | `v2`, `v2.1` | `v3` | `asl` |
|---|---|---|---|---|
| 글자를 쓰는 손 | 오른손 우선 | 더 높이 든 손 | 더 높이 든 손 | 더 높이 든 손 |
| 확률 기준 | 0.9 | 0.8 | 0.8 | 0.8 |
| 같은 글자 반복 | 3번 | 3번 | 3번, 0.25초 이상 유지 | 3번 |
| 같은 글자 연속 입력 | 안 됨 | 안 됨 | 안 됨 | 됨 |

- 기준보다 낮은 예측은 건너뜁니다. 같은 글자를 계속 들고 있으면 한 번만 입력됩니다.
- `v3`의 0.25초는 손 모양을 바꾸는 도중의 모양이 글자로 나가는 것을 막습니다(예: ㅠ를 만들다 ㅅ).
- **영어 겹침 글자:** `HELLO`의 `LL`은 글자를 든 채 손을 옆으로 손바닥 길이만큼 빠르게 밀거나, 손을 0.3초 이상 내렸다 다시 올려 입력합니다. 원래 움직이는 글자인 `J`와 `Z`는 손을 내렸다 올리는 방법만 됩니다.

### 학습 데이터

| 모델 | 데이터 |
|---|---|
| `v1` | 한 사람의 지문자 영상 |
| `v2` | AI Hub 수어 영상 데이터의 지문자(CROWD) 17명 13,709클립, 글자 영상 32개 |
| `v2.1` | `v2` 데이터 + 직접 녹화 70클립 |
| `v3` | `v2.1`과 같은 종류의 데이터에 직접 녹화한 한글 31자를 더해 한 프레임씩 나눠 학습 |
| `asl` | [ASLNow!](https://huggingface.co/datasets/sid220/asl-now-fingerspelling)(MIT) 손 좌표 2,122장 + 직접 녹화 160개(3,200프레임) |

학습 코드는 [I_CAN_SEE_YOUR_VOICE](https://github.com/yeseoung/I_CAN_SEE_YOUR_VOICE) 저장소에 있습니다. `v3`와 영어 모델의 최신 학습 코드는 아직 그 저장소에 올리지 않았습니다.

### 정확도

**한글:** 학습에 쓰지 않은 두 사람(CROWD 18·19번, 1,616클립)이 단어를 이어 쓴 영상에서 잰 자모 오류율입니다. 낮을수록 좋습니다.

| 모델 | 자모 오류율 |
|---|---:|
| `v1` | 75.5% |
| `v2` | 17.9% |
| `v2.1` | 17.4% |
| `v3` | 16.6% |

- 학습 프로젝트의 평가 코드로 쟀습니다. 손 좌표를 찾는 도구(OpenPose)와 확정 규칙이 이 서버와 달라서, **웹캠에서의 정확도와는 다릅니다.** 특히 서버의 `v3`에는 0.25초 유지 규칙이 더 있습니다.

**영어:** 무작위로 떼어 둔 20%에서 99.1%입니다. 같은 사람의 비슷한 장면이 학습과 검증에 섞여 있어 **실제보다 높게 나온 값**입니다. 처음 보는 사람으로는 재지 않았습니다.

### 추론 속도

Apple M1에서 한 번 추론하는 시간의 중앙값입니다(모델마다 무작위 입력 2,000개).

| 모델 | TFLite | KERNIX | 파일 크기(TFLite) |
|---|---:|---:|---:|
| `v1` | 67.9 µs | 13.1 µs | 147 KB |
| `v2` | 11.4 µs | 7.2 µs | 128 KB |
| `v2.1` | 11.2 µs | 7.0 µs | 128 KB |
| `v3` | 4.7 µs | 6.7 µs | 228 KB |
| `asl` | 5.0 µs | 6.5 µs | 226 KB |

- 두 런타임이 고른 글자는 모델마다 입력 300개에서 모두 같았습니다(확률 차이 최대 0.000004).
- 어느 모델이든 추론은 0.1ms보다 짧습니다. 체감 속도는 브라우저의 손 찾기, 네트워크, 글자를 확정하는 데 필요한 프레임 수가 정합니다. `v3`가 빠르게 느껴지는 이유도 추론이 아니라 10프레임을 기다리지 않기 때문입니다.

## 실행하기

### 개발과 시연에 쓴 환경

| 항목 | 내용 |
|---|---|
| 컴퓨터 | Apple M1, 메모리 16GB, macOS 27 |
| Python | 3.12, 패키지 관리는 [uv](https://docs.astral.sh/uv/) |
| 데이터베이스 | PostgreSQL 17(Homebrew), 같은 컴퓨터에서 실행 |
| 모델 실행 | KERNIX v0.2.2 이후 개발 버전 |
| 서버 | uvicorn, `127.0.0.1:8000` |
| 외부 접속 | cloudflared 2026.12.0, Quick Tunnel |

KERNIX를 쓸 수 없는 컴퓨터에서는 서버가 알아서 TFLite로 실행합니다.

### 1. 설치

Homebrew가 있는 macOS 기준입니다.

```bash
brew install uv postgresql@17
brew services run postgresql@17
export PATH="$(brew --prefix postgresql@17)/bin:$PATH"

git clone https://github.com/yeseoung/I_CAN_SEE_YOUR_VOICE_FB.git
cd I_CAN_SEE_YOUR_VOICE_FB
uv sync
```

### 2. 데이터베이스

```bash
createdb sori
psql -d sori -f schema.sql
```

저장소 최상위 폴더에 `.env` 파일을 만듭니다. 다섯 값이 모두 있어야 서버가 켜집니다. `.env`는 Git에 올라가지 않습니다.

```
DB_HOST=localhost
DB_PORT=5432
DB_NAME=sori
DB_USER=<PostgreSQL 사용자>
DB_PASSWORD=<비밀번호>
```

이전 버전에서 올라왔다면 `schema.sql`을 한 번 더 실행하세요. 빠진 테이블과 컬럼만 추가하고 기존 데이터는 그대로 둡니다.

### 3. KERNIX (선택, Apple Silicon)

```bash
git clone https://github.com/yeseoung/KERNIX.git ../KERNIX
(cd ../KERNIX && make python-lib)
export KERNIX_ROOT="$(cd ../KERNIX && pwd)"
```

`KERNIX_ROOT`를 정하지 않으면 저장소에서 두 단계 위의 `KERNIX` 폴더(`../../KERNIX`)를 찾습니다.

### 4. 서버 켜기

```bash
./tools/run_server.sh
```

PostgreSQL이 꺼져 있으면 켜고, 서버를 실행한 뒤 접속자, 열린 회의, 로그를 한 화면에 보여 줍니다. `Ctrl+C`를 누르면 서버와 PostgreSQL을 함께 끕니다. `psql`처럼 DB에 연결된 다른 프로그램이 있으면 PostgreSQL은 켜 둡니다. 로그는 `logs/server.log`에 쌓입니다.

서버만 직접 켜려면 다음 명령을 씁니다. PostgreSQL은 먼저 켜 두어야 합니다(`brew services run postgresql@17`).

```bash
uv run uvicorn model_api_test.main:app --app-dir src
```

`Application startup complete.`가 나오면 접속합니다.

| 주소 | 화면 |
|---|---|
| http://127.0.0.1:8000/ | 로그인, 홈, 화상회의 |
| http://127.0.0.1:8000/recognition | 혼자 해 보는 인식 데모(`v3`, 로그인 없음) |
| http://127.0.0.1:8000/admin | 관리자 페이지 |

첫 화면에서 **회원가입**한 뒤 로그인합니다. 미리 만들어 둔 계정은 없습니다.

> **같은 DB로 서버를 두 개 켜지 마세요.** 서버는 켜질 때 DB에 열려 있는 회의를 모두 종료로 기록합니다.

## 외부에서 접속하기 (Cloudflare Tunnel)

브라우저는 `https://` 또는 `localhost`에서만 카메라를 허용합니다. 휴대폰이나 다른 컴퓨터로 접속하려면 HTTPS 주소가 필요한데, Cloudflare Tunnel을 쓰면 공유기 설정이나 인증서 없이 만들 수 있습니다.

```bash
brew install cloudflared
cloudflared tunnel --url http://127.0.0.1:8000
```

서버를 켠 상태에서 다른 터미널 창에 실행합니다. 출력에 나오는 `https://<임의의 이름>.trycloudflare.com`이 접속 주소입니다.

- **주소:** `cloudflared`를 다시 켤 때마다 바뀝니다. 서버만 다시 켜면 그대로입니다.
- **끄기:** 그 터미널에서 `Ctrl+C`를 누릅니다.
- **터널을 지나는 것:** 웹 화면, API, 손 좌표, 자막, 화상 연결 정보입니다. 영상과 음성은 참가자끼리 직접 주고받으므로 지나지 않습니다.
- **주의:** 주소를 아는 사람은 누구나 접속할 수 있습니다. Quick Tunnel은 테스트용이므로 시연이 끝나면 끄세요.

### 같은 네트워크에서만 쓸 때 (자체 서명 인증서)

```bash
mkdir -p certs
openssl req -x509 -newkey rsa:2048 -nodes -keyout certs/key.pem -out certs/cert.pem -days 365 \
  -subj "/CN=localhost" -addext "subjectAltName=DNS:localhost,IP:127.0.0.1,IP:$(ipconfig getifaddr en0)"
HOST=0.0.0.0 PORT=8443 ./tools/run_server.sh --ssl-keyfile certs/key.pem --ssl-certfile certs/cert.pem
```

`https://<내 IP>:8443`으로 접속하고 브라우저의 인증서 경고를 한 번 허용합니다.

## 사용법

1. **빠른 회의 개설**에서 카메라와 마이크를 확인하고 회의를 엽니다.
2. 화면에 나온 6자리 코드를 상대에게 알려 줍니다.
3. 상대는 **회의 참가**에 코드를 넣거나 홈의 회의 목록에서 들어옵니다.
4. 손 전체가 화면에 들어오게 하고 지문자를 씁니다.

| 조작 | 동작 |
|---|---|
| `Tab` | 한글과 영어 전환 |
| 모델 선택 | 한글 V2 / V3 전환. 통화 중에도 바로 바뀜 |
| `Esc` 두 번 | 내 자막 지우기 |
| 손을 1.5초 이상 내리기 | 띄어쓰기 |
| 해·달 버튼 | 라이트 / 다크 모드 |

자막은 새 글자가 3초 동안 없으면 흐려지면서 사라집니다.

컴퓨터 한 대로 시험하려면 탭 두 개에서 서로 다른 계정으로 로그인하세요. 뒤에 숨은 탭은 브라우저가 느리게 실행하므로 두 창을 나란히 둡니다.

## 설정

`config.toml`을 고친 뒤 서버를 다시 켭니다.

| 항목 | 저장소의 값 | 설명 |
|---|---|---|
| `server.name` | `SORI 개발 서버` | 관리자 페이지 제목 |
| `server.host`, `server.port` | `127.0.0.1`, `8000` | `run_server.sh`가 쓰는 주소와 포트 |
| `server.model_runtime` | `kernix` | `kernix` 또는 `tflite` |
| `models.load` | `["v3", "v2.1", "asl"]` | 서버를 켤 때 올릴 모델. 회의 화면은 세 모델이 모두 필요함 |
| `admin.emails` | `["admin"]` | 관리자 계정. **가입한 이메일로 바꿔야** 관리자 페이지를 볼 수 있음 |
| `admin.refresh_seconds` | `2` | 관리자 페이지 갱신 간격(초) |

같은 뜻의 환경변수가 있으면 환경변수가 우선합니다.

| 환경변수 | 설명 |
|---|---|
| `HOST`, `PORT` | 주소와 포트(`run_server.sh`) |
| `MODEL_RUNTIME` | `kernix` 또는 `tflite` |
| `KERNIX_ROOT` | KERNIX 폴더 위치 |
| `KNX_PATH` | KERNIX로 `v1`을 실행할 때 쓸 모델 파일 |

배경 사진의 진하기는 `static/theme.css`의 `--photo-opacity`, 카드의 불투명도는 `--card-alpha`로 바꿉니다. 이 파일은 서버를 다시 켜지 않아도 새로고침하면 적용됩니다.

### 관리자 페이지

`/admin`은 최근 5분의 요청량과 인식 프레임 수, API별 응답 시간, 모델별 추론 횟수와 시간, DB 상태, 접속 중인 사용자, 열린 회의를 보여 줍니다. 요청과 추론 통계는 메모리에만 있어 서버를 다시 켜면 0부터 셉니다.

## 데이터베이스

| 테이블 | 내용 |
|---|---|
| `users` | 이메일, 비밀번호 해시, 이름, 언어, 프로필 사진 경로, 가입일 |
| `user_sessions` | 로그인 토큰의 해시, 마지막 활동 시각, 만료 시각 |
| `meetings` | 회의 코드, 개설자, 시작·종료 시각 |
| `meeting_participants` | 참가자의 입장·퇴장 시각 |

- 로그인은 7일 뒤, 또는 1시간 동안 활동이 없으면 끝납니다.
- 영상, 음성, 자막은 저장하지 않습니다.
- `./tools/db_users.sh`는 가입자와 접속자를, `./tools/db_meetings.sh`는 회의 기록을 보여 줍니다.

## API

### HTTP

회원가입과 로그인, 로그아웃을 뺀 모든 `/api` 요청에는 `Authorization: Bearer <토큰>` 헤더가 필요합니다. 토큰이 없거나 만료되면 `401`을 돌려줍니다.

| 메서드 | 경로 | 보내는 값 | 응답 |
|---|---|---|---|
| `POST` | `/api/register` | `display_name`, `email`, `password`, `confirm_password` | `ok`, `message`. 이미 있는 이메일이면 `409` |
| `POST` | `/api/login` | `email`, `password` | `ok`, `name`, `role`, `token` |
| `POST` | `/api/logout` | | `ok` |
| `POST` | `/api/heartbeat` | | `ok`, `name`, `role`. 로그인 유지용 |
| `GET` | `/api/me` | | `user`(이름, 이메일, 가입일, 언어, 사진) |
| `PATCH` | `/api/me` | `display_name`, `language_code`(`ko-KR`, `en-US`) | 바뀐 내 정보 |
| `POST` | `/api/me/profile-image` | `file`(JPG·PNG·WEBP, 5MB 이하) | `profile_image` |
| `POST` | `/api/meetings` | | `code`, `host` |
| `GET` | `/api/meetings` | | `meetings`: `code`, `host`, `participants`, `live` |
| `GET` | `/api/meetings/{code}` | | `exists`, `host`. 없으면 `404` |
| `GET` | `/api/admin/stats` | | 관리자 통계. 관리자가 아니면 `403` |

### WebSocket `/ws/sign?model=<모델>`: 인식

`model`은 `v2.1`, `v3`(기본), `asl`처럼 서버가 올린 모델만 됩니다. 로그인은 확인하지 않습니다. 프레임마다 JSON을 하나 보내면 답이 하나 옵니다.

```json
{"right": [[0.51, 0.72], [0.48, 0.65], "... 21개"], "left": null, "w": 640, "h": 360}
```

```json
{"detected": true, "action": "ㄱ", "confidence": 0.97, "stable": true, "new": "ㄱ", "frames_collected": 10, "frame_id": 42}
```

- 좌표는 **좌우로 뒤집은 영상** 기준의 0~1 값이고, `w`와 `h`는 그 영상의 크기입니다(`v1`은 없어도 됨). 보이지 않는 손은 `null`입니다.
- `new`는 이번 프레임에서 새로 확정된 글자이며, 없으면 `null`입니다. 자막에는 이 값만 넣습니다.
- 형식이 틀리면 코드 `1003`으로, 올리지 않은 모델이면 `1008`로 연결을 끊습니다.

### WebSocket `/ws/room/{code}?token=<토큰>`: 회의

| 방향 | `type` | 내용 |
|---|---|---|
| 서버 → 나 | `welcome` | `peerId`, `peers` |
| 서버 → 나 | `peer-joined`, `peer-left` | `peerId`, (입장할 때) `name` |
| 나 → 서버 → 상대 | `signal` | `to`, `data`(WebRTC 연결 정보). 상대는 `from`, `data`로 받음 |
| 나 → 서버 → 모두 | `caption` | `text`. 상대는 `from`, `name`, `text`로 받음 |

## 프로젝트 구성

```
├── config.toml                 # 서버, 모델, 관리자 설정
├── schema.sql                  # DB 테이블
├── src/model_api_test/
│   ├── main.py                 # 화면, REST API, WebSocket, 인식 과정
│   ├── database.py             # PostgreSQL 연결(.env)
│   ├── modules/
│   │   ├── utils.py            # 손 좌표 → 모델 입력 특징
│   │   └── holistic_module.py  # 테스트용 MediaPipe 손 검출
│   ├── models/
│   │   ├── hand_landmarker.task                  # MediaPipe 손 모델
│   │   ├── multi_hand_gesture_classifier.tflite  # v1 (KERNIX용은 _old.knx)
│   │   ├── multi_hand_gesture_classifier.knx     # v1을 다시 학습한 것(2026-11-05, KNX_PATH로만 사용)
│   │   ├── multi_hand_gesture_classifier_v2.*    # v2
│   │   ├── multi_hand_gesture_classifier_v2_1.*  # v2.1
│   │   ├── multi_hand_gesture_classifier_v3.*    # v3
│   │   └── asl_classifier.*                      # 영어
│   └── static/
│       ├── app.html, app.js    # 로그인, 홈, 회의, 마이페이지
│       ├── index.html          # 인식 데모
│       ├── admin.html          # 관리자 페이지
│       ├── hands.js            # 브라우저 손 찾기
│       ├── hangul.js           # 자모 → 한글 조합
│       ├── theme.css, theme.js # 공통 디자인, 다크·라이트 모드
│       └── bg-dark.webp, bg-light.webp  # 배경 사진
├── tools/                      # 서버 실행, DB 조회, 모델 변환
└── tests/
```

## 테스트

| 명령 | 확인하는 것 |
|---|---|
| `node src/model_api_test/static/hangul.js` | 한글 조합 |
| `uv run python tests/test_confirm.py` | 글자 확정 규칙, 겹침 글자 |
| `uv run python tests/test_features.py` | 서버와 학습 프로젝트의 특징 계산이 같은지 |
| `uv run python tests/test_asl.py` | 녹화한 영어 글자가 서버에서 그대로 확정되는지 |
| `uv run python tests/test_hands.py` | 글자 영상의 손 검출부터 인식까지(몇 분 걸림) |
| `uv run python tests/compare_runtimes.py` | `v1`의 TFLite와 KERNIX 비교 |

`hangul.js`를 뺀 테스트에는 학습 프로젝트가 옆 폴더(`../hearing_impaired_helper_make_model`)에 있어야 합니다. 일부는 저장소에 올리지 않은 학습 데이터도 필요합니다.

## 알려진 한계

**인식**

- 지문자만 읽습니다. 단어 단위 수어는 지원하지 않습니다.
- 한글은 손을 내렸다 올려도 같은 자모를 연달아 입력할 수 없습니다(예: `옥고`의 ㄱㄱ).
- `v3`는 빠르게 이어 쓰면 글자가 빠집니다. 한 글자씩 잠깐 멈추며 씁니다.
- 영어 모델에는 한 사람의 녹화가 많이 들어가 있어 다른 사람의 손에서는 정확도가 다를 수 있습니다.
- 휴대폰에서는 속도를 위해 한 손만 찾습니다. 실제 아이폰에서는 확인하지 못했습니다.

**보안과 운영**

- 가입할 때 이메일 주인이 맞는지 확인하지 않습니다.
- 로그인한 사람은 회의 목록에서 열린 회의를 모두 볼 수 있고 들어갈 수 있습니다.
- 회의 WebSocket은 토큰을 주소에 넣으므로 서버 로그에 남습니다.
- 모든 사용자가 모델 하나를 차례로 쓰므로, 많은 사람이 동시에 쓰면 느려질 수 있습니다.

**연결과 화면**

- TURN 서버가 없어 일부 네트워크에서는 화상 연결이 안 될 수 있습니다.
- 화면 라이브러리와 MediaPipe를 인터넷에서 받으므로 오프라인에서는 동작하지 않습니다.
- Google·Apple 로그인 버튼과 회의의 일정, 제목, 초대 대상은 아직 동작하지 않습니다.

## 관련 저장소

- [I_CAN_SEE_YOUR_VOICE](https://github.com/yeseoung/I_CAN_SEE_YOUR_VOICE): 모델 학습과 데이터 처리
- [KERNIX](https://github.com/yeseoung/KERNIX): Apple Silicon용 추론 런타임

## 라이선스

All rights reserved. 코드는 열람용으로 공개합니다. 사용, 복사, 수정, 배포에는 서면 허락이 필요합니다. [LICENSE](LICENSE)를 봅니다.
