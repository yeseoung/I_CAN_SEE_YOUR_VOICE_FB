import asyncio
import os
import secrets
import threading
from contextlib import asynccontextmanager

import numpy as np
from PIL import Image
from model_api_test.modules.utils import Bone_Length_Ratio, Vector_Normalization

from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect, UploadFile, File, Body, Header
from pathlib import Path

import hashlib
import uuid
from datetime import datetime, timedelta, timezone

from pwdlib import PasswordHash
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from model_api_test.database import engine

# 비밀번호를 안전하게 해시하기 위한 객체
password_hasher = PasswordHash.recommended()


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "multi_hand_gesture_classifier.tflite"
# MODEL_RUNTIME=kernix: 같은 기존 모델을 KERNIX로 실행 (tools/old_tflite_to_knx.py로 변환, 결과는 TFLite와 같음).
# 11월 5일 재학습 모델은 KNX_PATH=.../multi_hand_gesture_classifier.knx
MODEL_RUNTIME = os.environ.get("MODEL_RUNTIME", "tflite")
KNX_PATH = Path(os.environ.get("KNX_PATH", BASE_DIR / "models" / "multi_hand_gesture_classifier_old.knx"))
NEW_KNX_PATH = BASE_DIR / "models" / "multi_hand_gesture_classifier.knx"
KERNIX_ROOT = Path(os.environ.get("KERNIX_ROOT", BASE_DIR.parents[3] / "KERNIX"))
STATIC_DIR = BASE_DIR / "static"
UPLOAD_DIR = BASE_DIR / "uploads"
PROFILE_DIR = UPLOAD_DIR / "profiles"
PROFILE_DIR.mkdir(parents=True, exist_ok=True)

# 기존 코드에 정의되어 있어야 하는 항목
actions = [
    'ㄱ', 'ㄴ', 'ㄷ', 'ㄹ', 'ㅁ', 'ㅂ', 'ㅅ', 'ㅇ',
    'ㅈ', 'ㅊ', 'ㅋ', 'ㅌ', 'ㅍ', 'ㅎ',
    'ㅏ', 'ㅑ', 'ㅓ', 'ㅕ', 'ㅗ', 'ㅛ', 'ㅜ', 'ㅠ',
    'ㅡ', 'ㅣ',
    'ㅐ', 'ㅒ', 'ㅔ', 'ㅖ', 'ㅢ', 'ㅚ', 'ㅟ'
    ]

seq_length = 10

# 글자 확정은 학습 프로젝트(hearing_impaired_helper_make_model)의 로컬 웹캠과 같다:
# 확률 conf 이상인 예측만 기록하고, 최근 REPEAT번이 모두 같은 글자면 확정한다. 직전에 확정한 글자와 다를 때만
# 새 글자로 내보낸다 (webcam_test_model_1.py의 letter_settings, modules/jamo.py의 LetterStabilizer)
# v2는 그 프로젝트의 2026-11-17 배포 모델, v2.1은 같은 구조에 직접 녹화 데이터를 더한 11-19 배포 모델
MODELS = {
    "v1": {"conf": 0.9},
    "v2": {"conf": 0.8},
    "v2.1": {"conf": 0.8},
}
REPEAT = 3


def model_path(version):
    """버전과 런타임에 맞는 모델 파일. v1은 MODEL_PATH / KNX_PATH 설정을 따른다."""

    kernix = MODEL_RUNTIME == "kernix"
    if version.startswith("v2"):
        return BASE_DIR / "models" / (f"multi_hand_gesture_classifier_{version.replace('.', '_')}." + ("knx" if kernix else "tflite"))
    return KNX_PATH if kernix else MODEL_PATH


def initialize_model(version="v1"):
    """TFLite 또는 KERNIX 분류 모델 초기화 (모든 연결이 공유)"""

    print(f"[{version}] {model_path(version).name}")

    if MODEL_RUNTIME == "kernix":
        import sys
        sys.path.insert(0, str(KERNIX_ROOT / "python"))
        from kernix import Model  # 없으면: cd $KERNIX_ROOT && make python-lib

        model = Model(str(model_path(version)))
        print("========== KERNIX Model ==========")
        print("Input shape :", model.in_shape, " Output shape:", model.out_shape)
        print("==================================")
        return model

    import tensorflow as tf

    interpreter = tf.lite.Interpreter(
        model_path=str(model_path(version))
    )

    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    print("========== TFLite Model ==========")
    print("Input shape :", input_details[0]['shape'])
    print("Input dtype :", input_details[0]['dtype'])
    print("Output shape:", output_details[0]['shape'])
    print("Output dtype:", output_details[0]['dtype'])
    print("==================================")

    return interpreter

def parse_hand(points):
    """클라이언트가 보낸 손 하나(21개 [x, y]) → (21, 2) 배열. 없으면 None, 형식이 틀리면 ValueError"""

    if points is None:
        return None

    try:
        joint = np.asarray(points, dtype=np.float32)
    except (TypeError, ValueError):
        raise ValueError("손 랜드마크는 21개 [x, y] 배열이어야 합니다.")

    if joint.shape != (21, 2) or not np.isfinite(joint).all():
        raise ValueError("손 랜드마크는 21개 [x, y] 배열이어야 합니다.")

    return joint


def parse_size(msg):
    """v2용 프레임 크기 (w, h). 양수가 아니면 ValueError"""

    try:
        w, h = float(msg["w"]), float(msg["h"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("v2 모델은 프레임 크기 w, h가 필요합니다.")

    if not (np.isfinite(w) and np.isfinite(h) and w > 0 and h > 0):
        raise ValueError("v2 모델은 프레임 크기 w, h가 필요합니다.")

    return w, h


def pick_hand(right, left, version):
    """→ (지문자 손, 왼손이라 반전할지). v1: 오른손 우선. v2·v2.1: 두 손이 보이면 손목이 더 높은 손(v2 학습 규칙)"""

    if right is None or (version.startswith("v2") and left is not None and left[0, 1] < right[0, 1]):
        return left, left is not None

    return right, False


def process_hand_landmarks(joint, mirror=False, version="v1", w=1.0, h=1.0):
    """손 랜드마크 (21, 2) → 모델 입력 특징. v1: 55차원, v2·v2.1: 55 + 뼈 길이 비율 20 = 75차원"""

    joint = joint.copy()

    if version.startswith("v2"):
        # v2는 반전하지 않은 원본 프레임의 픽셀 좌표로 학습했다. 받은 좌표는 반전 프레임 기준이라 되돌린다
        joint[:, 0] = 1.0 - joint[:, 0]
        joint *= np.array([w, h], dtype=np.float32)

    if mirror:
        # 반대 손은 좌우 반전해 모델이 학습한 손 모양으로 맞춘다 (특징이 관절 간 차이라 x 부호만 바꾸면 된다)
        joint[:, 0] = -joint[:, 0]

    vector, angle_label = Vector_Normalization(joint)

    features = [vector.flatten(), angle_label.flatten()]

    if version.startswith("v2"):
        features.append(Bone_Length_Ratio(joint))

    return np.concatenate(features).astype(np.float32)

def predict_action(interpreter, input_data):
    """TFLite 또는 KERNIX 모델로 동작 예측"""

    if MODEL_RUNTIME == "kernix":
        return interpreter(input_data)[0]

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    interpreter.set_tensor(
        input_details[0]['index'],
        input_data
    )

    interpreter.invoke()

    y_pred = interpreter.get_tensor(
        output_details[0]['index']
    )

    return y_pred[0]


interpreters = {}  # 버전 -> 모델

# 공유 분류 모델의 동시 접근 방지 (검출기는 연결마다 따로라 잠그지 않는다)
inference_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    for version in MODELS:
        interpreters[version] = initialize_model(version)

    yield

    interpreters.clear()


app = FastAPI(lifespan=lifespan)


@app.middleware("http")
async def no_cache(request, call_next):
    # 브라우저가 고치기 전의 hands.js 같은 옛 파일을 쓰지 않게, 매번 서버에 바뀌었는지 물어보게 한다 (안 바뀌면 304)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-cache"
    return response

app.mount(
    "/static",
    StaticFiles(directory=str(STATIC_DIR)),
    name="static",
)

app.mount(
    "/uploads",
    StaticFiles(directory=str(UPLOAD_DIR)),
    name="uploads",
)

@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "app.html")


@app.get("/models/hand_landmarker.task")
async def hand_model():
    # 브라우저 손 검출기가 서버에 있던 것과 같은 모델을 쓰게 한다
    return FileResponse(BASE_DIR / "models" / "hand_landmarker.task")


@app.get("/recognition")
async def recognition():
    # 기존 단일 사용자 인식 데모는 그대로 남겨 둔다
    return FileResponse(STATIC_DIR / "index.html")



# --- DB 로그인 세션 / 회의 관리 ---

# 회의 코드 -> 개설자 이름
meetings: dict[str, str] = {}

# 회의 코드 -> {peerId: {"ws": WebSocket, "name": str}}
rooms: dict[str, dict[str, dict]] = {}


def get_session_user(token: str | None) -> str | None:
    """토큰을 이용해 DB에서 로그인 사용자를 확인한다."""
    if not token:
        return None

    # 원본 토큰 대신 SHA-256 해시값으로 DB 조회
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()

    with engine.connect() as conn:
        row = conn.execute(
            text("""
                SELECT u.display_name
                FROM user_sessions AS s
                JOIN users AS u ON s.user_id = u.user_id
                WHERE s.token_hash = :token_hash
                  AND s.revoked_at IS NULL
                  AND s.expires_at > NOW()
            """),
            {"token_hash": token_hash},
        ).first()

    return row.display_name if row else None


def session_user(req: Request) -> str | None:
    """요청 헤더의 로그인 토큰으로 사용자를 확인한다."""
    authorization = req.headers.get("authorization", "")
    token = authorization.removeprefix("Bearer ").strip()

    return get_session_user(token)

def get_session_user_info(token: str | None) -> dict | None:
    """토큰을 이용해 DB에서 로그인 사용자의 UUID와 이름을 확인한다."""
    if not token:
        return None

    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()

    with engine.connect() as conn:
        row = conn.execute(
            text("""
                SELECT
                    u.user_id,
                    u.display_name,
                    u.email,
                    u.created_at,
                    u.language_code,
                    u.profile_image
                FROM user_sessions AS s
                JOIN users AS u ON s.user_id = u.user_id
                WHERE s.token_hash = :token_hash
                  AND s.revoked_at IS NULL
                  AND s.expires_at > NOW()
            """),
            {"token_hash": token_hash},
        ).first()

    if row is None:
        return None

    return {
        "user_id": str(row.user_id),
        "display_name": row.display_name,
        "email": row.email,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "language_code": row.language_code,
        "profile_image": row.profile_image,
    }

@app.get("/api/me")
async def get_my_info(req: Request, authorization: str = Header(default="")):
    token = authorization.removeprefix("Bearer ").strip()
    user = get_session_user_info(token)

    if user is None:
        return unauthorized()

    return {
        "ok": True,
        "user": user,
    }


@app.patch("/api/me")
async def update_my_info(req: Request, authorization: str = Header(default="")):
    token = authorization.removeprefix("Bearer ").strip()
    user = get_session_user_info(token)

    if user is None:
        return unauthorized()

    body = await req.json()
    display_name = str(body.get("display_name") or "").strip()
    language_code = str(body.get("language_code") or "").strip()

    if not display_name or len(display_name) > 50:
        return JSONResponse(
            {"ok": False, "error": "이름은 1~50자로 입력해주세요."},
            status_code=400,
        )

    if language_code not in ("ko-KR", "en-US"):
        return JSONResponse(
            {"ok": False, "error": "지원하지 않는 언어입니다."},
            status_code=400,
        )

    with engine.begin() as conn:
        conn.execute(
            text("""
                UPDATE users
                SET display_name = :display_name,
                    language_code = :language_code
                WHERE user_id = :user_id
            """),
            {
                "display_name": display_name,
                "language_code": language_code,
                "user_id": user["user_id"],
            },
        )

    updated_user = get_session_user_info(token)

    return {
        "ok": True,
        "message": "회원 정보가 수정되었습니다.",
        "user": updated_user,
    }


@app.post("/api/me/profile-image")
async def upload_profile_image(
    req: Request,
    file: UploadFile = File(...),
    authorization: str = Header(default=""),
):
    token = authorization.removeprefix("Bearer ").strip()
    user = get_session_user_info(token)

    if user is None:
        return unauthorized()

    allowed_types = {
        "image/jpeg": ".jpg",
        "image/png": ".png",
        "image/webp": ".webp",
    }

    extension = allowed_types.get(file.content_type)
    if extension is None:
        return JSONResponse(
            {"ok": False, "error": "JPG, PNG, WEBP 이미지만 업로드할 수 있습니다."},
            status_code=400,
        )

    image_bytes = await file.read(5 * 1024 * 1024 + 1)
    if len(image_bytes) > 5 * 1024 * 1024:
        return JSONResponse(
            {"ok": False, "error": "사진은 5MB 이하만 업로드할 수 있습니다."},
            status_code=413,
        )

    try:
        from io import BytesIO

        with Image.open(BytesIO(image_bytes)) as image:
            image.verify()
    except Exception:
        return JSONResponse(
            {"ok": False, "error": "올바른 이미지 파일이 아닙니다."},
            status_code=400,
        )

    filename = f"{user['user_id']}_{uuid.uuid4().hex}{extension}"
    save_path = PROFILE_DIR / filename
    save_path.write_bytes(image_bytes)

    profile_image = f"/uploads/profiles/{filename}"

    try:
        with engine.begin() as conn:
            conn.execute(
                text("""
                    UPDATE users
                    SET profile_image = :profile_image
                    WHERE user_id = :user_id
                """),
                {
                    "profile_image": profile_image,
                    "user_id": user["user_id"],
                },
            )
    except Exception:
        save_path.unlink(missing_ok=True)
        raise

    return {
        "ok": True,
        "message": "프로필 사진이 변경되었습니다.",
        "profile_image": profile_image,
    }


def unauthorized():
    return JSONResponse({"error": "로그인이 필요합니다."}, status_code=401)


# --- 회원가입 API ---
@app.post("/api/register")
async def register(req: Request):
    body = await req.json()

    # 회원가입 입력값 가져오기
    display_name = str(body.get("display_name") or "").strip()
    email = str(body.get("email") or "").strip().lower()
    password = str(body.get("password") or "")
    confirm_password = str(body.get("confirm_password") or "")

    # 필수 입력값 확인
    if not display_name or not email or not password or not confirm_password:
        return JSONResponse(
            {"ok": False, "error": "모든 항목을 입력해주세요."},
            status_code=400,
        )

    # 입력 길이 확인
    if len(display_name) > 50 or len(email) > 255:
        return JSONResponse(
            {"ok": False, "error": "이름 또는 이메일의 입력 길이를 확인해주세요."},
            status_code=400,
        )

    # 이메일 형식 확인
    if "@" not in email or "." not in email.split("@")[-1]:
        return JSONResponse(
            {"ok": False, "error": "올바른 이메일 주소를 입력해주세요."},
            status_code=400,
        )

    # 비밀번호 확인
    if password != confirm_password:
        return JSONResponse(
            {"ok": False, "error": "비밀번호가 일치하지 않습니다."},
            status_code=400,
        )

    # 비밀번호 해시 생성
    hashed_password = password_hasher.hash(password)

    try:
        with engine.begin() as conn:
            # 이메일 중복 확인
            existing_user = conn.execute(
                text("""
                    SELECT user_id
                    FROM users
                    WHERE email = :email
                """),
                {"email": email},
            ).first()

            if existing_user:
                return JSONResponse(
                    {"ok": False, "error": "이미 사용 중인 이메일입니다."},
                    status_code=409,
                )

            # 사용자 정보 저장
            conn.execute(
                text("""
                    INSERT INTO users (
                        user_id,
                        email,
                        password_hash,
                        display_name
                    )
                    VALUES (
                        :user_id,
                        :email,
                        :password_hash,
                        :display_name
                    )
                """),
                {
                    "user_id": uuid.uuid4(),
                    "email": email,
                    "password_hash": hashed_password,
                    "display_name": display_name,
                },
            )

        return {
            "ok": True,
            "message": "회원가입이 완료되었습니다.",
        }

    except IntegrityError:
        return JSONResponse(
            {"ok": False, "error": "이미 사용 중인 이메일입니다."},
            status_code=409,
        )



@app.post("/api/login")
async def login(body: dict = Body(..., example={
    "email": "가입한 이메일",
    "password": "가입한 비밀번호"
})):

    # 로그인 입력값 가져오기
    email = str(body.get("email") or "").strip().lower()
    password = str(body.get("password") or "")

    # 필수 입력값 확인
    if not email or not password:
        return JSONResponse(
            {
                "ok": False,
                "error": "정보가 올바르지 않습니다. 다시 입력해주세요.",
            },
            status_code=401,
        )

    # 이메일로 사용자 조회
    with engine.connect() as conn:
        user = conn.execute(
            text("""
                SELECT user_id, email, password_hash, display_name
                FROM users
                WHERE email = :email
            """),
            {"email": email},
        ).first()

    # 사용자가 없거나 비밀번호가 틀린 경우
    if user is None or not password_hasher.verify(
        password, user.password_hash
    ):
        return JSONResponse(
            {
                "ok": False,
                "error": "정보가 올바르지 않습니다. 다시 입력해주세요.",
            },
            status_code=401,
        )

    # 로그인 토큰 생성
    token = secrets.token_urlsafe(32)

    # DB에는 토큰의 해시값만 저장
    token_hash = hashlib.sha256(
        token.encode("utf-8")
    ).hexdigest()

    # 세션 만료 시간 설정 (로그인 후 7일)
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(days=7)

    # 로그인 세션 DB 저장
    with engine.begin() as conn:
        conn.execute(
            text("""
                INSERT INTO user_sessions (
                    session_id,
                    user_id,
                    token_hash,
                    created_at,
                    last_activity_at,
                    expires_at
                )
                VALUES (
                    :session_id,
                    :user_id,
                    :token_hash,
                    :created_at,
                    :last_activity_at,
                    :expires_at
                )
            """),
            {
                "session_id": uuid.uuid4(),
                "user_id": user.user_id,
                "token_hash": token_hash,
                "created_at": now,
                "last_activity_at": now,
                "expires_at": expires_at,
            },
        )

    return {
        "ok": True,
        "name": user.display_name,
        "role": "user",
        "token": token,
    }




@app.post("/api/logout")
async def logout(req: Request):
    # 요청 헤더에서 로그인 토큰 가져오기
    authorization = req.headers.get("authorization", "")
    token = authorization.removeprefix("Bearer ").strip()

    if not token:
        return {"ok": True}

    # 토큰을 SHA-256 해시로 변환
    token_hash = hashlib.sha256(
        token.encode("utf-8")
    ).hexdigest()

    # DB에서 해당 세션을 로그아웃 처리
    with engine.begin() as conn:
        conn.execute(
            text("""
                UPDATE user_sessions
                SET revoked_at = NOW()
                WHERE token_hash = :token_hash
                  AND revoked_at IS NULL
            """),
            {"token_hash": token_hash},
        )

    return {"ok": True}



@app.post("/api/meetings")
async def create_meeting(req: Request):
    authorization = req.headers.get("authorization", "")
    token = authorization.removeprefix("Bearer ").strip()
    user = get_session_user_info(token)

    if user is None:
        return unauthorized()

    # DB의 회의 코드 규칙에 맞는 8자리 코드 생성
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"

    for _ in range(5):
        code = "".join(secrets.choice(alphabet) for _ in range(8))

        with engine.begin() as conn:
            result = conn.execute(
                text("""
                    INSERT INTO meetings (meeting_code, created_by)
                    VALUES (:code, :user_id)
                    ON CONFLICT (meeting_code) DO NOTHING
                    RETURNING meeting_code
                """),
                {
                    "code": code,
                    "user_id": user["user_id"],
                },
            ).first()

        if result is not None:
            meetings[code] = user["display_name"]
            return {
                "code": code,
                "host": user["display_name"],
            }

    return JSONResponse(
        {"error": "회의 코드 생성에 실패했습니다. 다시 시도해 주세요."},
        status_code=500,
    )


@app.get("/api/meetings")
async def list_meetings(req: Request):
    if session_user(req) is None:
        return unauthorized()
    # 개설된 회의 목록. rooms에 실시간 참가자가 있으면 '진행 중'으로 표시한다.
    items = [
        {
            "code": code,
            "host": host,
            "participants": len(rooms.get(code, {})),
            "live": len(rooms.get(code, {})) > 0,
        }
        for code, host in meetings.items()
    ]
    items.sort(key=lambda m: (not m["live"], -m["participants"]))
    return {"meetings": items}


@app.get("/api/meetings/{code}")
async def get_meeting(code: str, req: Request):
    if session_user(req) is None:
        return unauthorized()
    if code in meetings:
        return {"exists": True, "host": meetings[code]}
    return JSONResponse({"exists": False}, status_code=404)


async def room_broadcast(code: str, message: dict, exclude: str | None = None):
    for pid, peer in list(rooms.get(code, {}).items()):
        if pid == exclude:
            continue
        try:
            await peer["ws"].send_json(message)
        except Exception:
            pass


@app.websocket("/ws/room/{code}")
async def room_ws(websocket: WebSocket, code: str):
    """WebRTC 시그널링 중계 + 참가/이탈 알림 + 수어 자막 중계."""
    # DB 세션을 이용해 WebSocket 사용자 인증
    token = websocket.query_params.get("token", "")
    name = get_session_user(token)
    if name is None or code not in meetings:
        await websocket.close(code=1008)
        return

    await websocket.accept()

    peer_id = secrets.token_hex(4)
    room = rooms.setdefault(code, {})

    # 새로 들어온 사람에게 기존 참가자 목록을 알려 주고,
    # 기존 참가자들에게는 새 참가자를 알린다.
    existing = [{"peerId": pid, "name": p["name"]} for pid, p in room.items()]
    room[peer_id] = {"ws": websocket, "name": name}

    await websocket.send_json(
        {"type": "welcome", "peerId": peer_id, "peers": existing}
    )
    await room_broadcast(
        code,
        {"type": "peer-joined", "peerId": peer_id, "name": name},
        exclude=peer_id,
    )

    try:
        while True:
            msg = await websocket.receive_json()
            kind = msg.get("type")

            if kind == "signal":
                target = room.get(msg.get("to"))
                if target:
                    await target["ws"].send_json(
                        {"type": "signal", "from": peer_id, "data": msg.get("data")}
                    )

            elif kind == "caption":
                await room_broadcast(
                    code,
                    {
                        "type": "caption",
                        "from": peer_id,
                        "name": name,
                        "text": str(msg.get("text", "")),
                    },
                    exclude=peer_id,
                )

    except WebSocketDisconnect:
        pass

    finally:
        room.pop(peer_id, None)
        if not room:
            rooms.pop(code, None)
        # 화상통화 이탈을 다른 참가자에게 알린다
        await room_broadcast(code, {"type": "peer-left", "peerId": peer_id})


def new_state(version):
    """WebSocket 연결 하나의 인식 상태"""
    return {"version": version, "seq": [], "history": [], "last": None, "current_action": "?", "current_conf": 0.0}


def process_hands(msg: dict, state: dict) -> dict:
    """
    클라이언트가 검출한 손 랜드마크 한 프레임 {"right": [[x, y]*21] | null, "left": ..., "w": 640, "h": 360}로
    수어를 추론한다. 좌표는 좌우 반전한 영상 기준(0~1), w·h는 그 영상의 크기(v2만 씀).
    state는 WebSocket 연결별로 독립적으로 유지한다.
    """

    if not isinstance(msg, dict):
        raise ValueError("메시지는 {\"right\", \"left\"} 객체여야 합니다.")

    version = state["version"]
    w, h = parse_size(msg) if version.startswith("v2") else (1.0, 1.0)

    right_hand_lmList, mirror = pick_hand(
        parse_hand(msg.get("right")),
        parse_hand(msg.get("left")),
        version,
    )

    if right_hand_lmList is None:
        # 손이 사라지면 프레임 창만 비운다 (확정 기록은 로컬 웹캠처럼 그대로 둔다)
        state["seq"].clear()
        state["current_action"] = "?"
        state["current_conf"] = 0.0

        return {
            "detected": False,
            "action": "?",
            "confidence": 0.0,
            "stable": False,
            "new": None,
        }

    # 랜드마크 -> 모델 입력 특징
    d = process_hand_landmarks(right_hand_lmList, mirror, version, w, h)

    state["seq"].append(d)

    if len(state["seq"]) > seq_length:
        state["seq"] = state["seq"][-seq_length:]

    # 충분한 프레임이 모이지 않았으면 대기
    if len(state["seq"]) < seq_length:
        return {
            "detected": True,
            "action": state["current_action"],
            "confidence": state["current_conf"],
            "stable": False,
            "new": None,
            "frames_collected": len(state["seq"]),
        }

    # 모델 입력 shape: [1, 10, 특징 수]
    input_data = np.expand_dims(
        np.asarray(state["seq"], dtype=np.float32),
        axis=0,
    )

    with inference_lock:
        y_pred = predict_action(interpreters[version], input_data)

    i_pred = int(np.argmax(y_pred))
    conf = float(y_pred[i_pred])

    state["current_conf"] = conf

    stable, new = False, None

    if conf >= MODELS[version]["conf"]:
        letter = actions[i_pred]
        state["history"] = (state["history"] + [letter])[-REPEAT:]
        stable = len(state["history"]) == REPEAT and len(set(state["history"])) == 1

        if stable:
            # 같은 글자를 계속 들고 있으면 한 번만 새 글자로 낸다
            new = letter if letter != state["last"] else None
            state["last"] = state["current_action"] = letter

    else:
        # 낮은 확률은 기록하지 않고 건너뛴다 (연속 기록을 끊지 않는다)
        state["current_action"] = "?"

    return {
        "detected": True,
        "action": state["current_action"],
        "confidence": conf,
        "stable": stable,
        "new": new,
        "frames_collected": len(state["seq"]),
    }


@app.websocket("/ws/sign")
async def sign_recognition(websocket: WebSocket):
    # 사용할 지문자 모델은 접속 주소로 고른다: /ws/sign?model=v2 또는 v2.1 (기본 v1)
    version = websocket.query_params.get("model", "v1")
    if version not in MODELS:
        await websocket.close(code=1008)
        return

    await websocket.accept()

    # 연결마다 별도 상태 생성
    state = new_state(version)

    frame_id = 0

    try:
        while True:
            # 클라이언트가 검출한 손 랜드마크 JSON 수신 (잘못된 JSON은 ValueError)
            msg = await websocket.receive_json()

            # 추론은 이벤트 루프 밖에서 실행
            result = await asyncio.to_thread(
                process_hands,
                msg,
                state,
            )

            frame_id += 1

            result["frame_id"] = frame_id

            # 클라이언트로 결과 반환
            await websocket.send_json(result)

    except WebSocketDisconnect:
        print("클라이언트 연결 종료")

    except ValueError as e:
        await websocket.close(
            code=1003,
            reason=str(e)[:120],
        )

    except Exception as e:
        print("프레임 처리 오류:", e)

        try:
            await websocket.close(code=1011)
        except RuntimeError:
            pass
