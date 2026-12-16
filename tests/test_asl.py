"""영어(ASL) 지문자: 학습 프로젝트의 직접 녹화(datasets/recorded_asl)를 브라우저가 보내는 형식으로 바꿔
서버의 /ws/sign?model=asl 처리(process_hands)에 넣고, 녹화한 글자가 확정되는지 확인한다.

  uv run python tests/test_asl.py   (학습 프로젝트가 옆 폴더에 있어야 함)

녹화는 반전하지 않은 프레임의 픽셀 좌표다. 브라우저는 좌우 반전한 프레임의 0~1 좌표를 보내므로 x를 1 - x/w로 바꾼다.
녹화한 글자는 학습에도 들어갔으니 정확도가 아니라 서버 경로(손 고르기·특징·1프레임 입력·확정)가 맞는지를 본다.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "hearing_impaired_helper_make_model" / "datasets" / "recorded_asl"
sys.path.insert(0, str(ROOT / "src"))
from model_api_test import main  # noqa: E402


def to_browser(points, w, h):
    """(21, 3) 픽셀 좌표(원본 프레임) → 반전 프레임의 0~1 [x, y] 21개. 손이 없으면 None"""
    if np.isnan(points).any():
        return None
    return np.stack([1 - points[:, 0] / w, points[:, 1] / h], axis=1).tolist()


main.interpreters["asl"] = main.initialize_model("asl")
files = sorted(glob.glob(str(DATA / "*" / "*" / "*.npz")))
assert files, f"녹화가 없습니다: {DATA}"

ok, wrong = 0, []
for f in files:
    d = np.load(f, allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    w, h = meta["width"], meta["height"]
    state = main.new_state("asl")
    confirmed = []
    for right, left in zip(d["right"], d["left"]):
        r = main.process_hands({"right": to_browser(right, w, h), "left": to_browser(left, w, h), "w": w, "h": h}, state)
        if r["new"]:
            confirmed.append(r["new"])
    if confirmed and confirmed[0] == meta["word"]:
        ok += 1
    else:
        wrong.append(f"{Path(f).name}: {confirmed}")

print(f"녹화 {len(files)}개 중 첫 확정 글자가 맞은 것 {ok}개 ({ok / len(files):.1%})")
for line in wrong[:10]:
    print("  틀림", line)
assert ok / len(files) >= 0.9, "서버 ASL 경로가 학습 프로젝트와 다르게 동작합니다"


def spell(take, shift, seconds, fps=30):
    """녹화를 앞뒤로 되풀이해 들고 있는 손. shift(t) = 옆으로 옮긴 거리(손바닥 길이 배수), None이면 손이 안 보임. → 나온 글자들"""
    d = np.load(take, allow_pickle=False)
    meta, out, state = json.loads(str(d["meta"])), "", main.new_state("asl")
    w, h = meta["width"], meta["height"]
    right, left = (np.concatenate([d[k], d[k][::-1]]) for k in ("right", "left"))
    for i in range(int(seconds * fps)):
        t, hands = i / fps, {}
        for side, frames in (("right", right), ("left", left)):
            hand = frames[i % len(frames)].copy()
            dx = shift(t)
            if dx is None:
                hand[:] = np.nan
            else:
                hand[:, 0] += dx * np.linalg.norm(hand[9, :2] - hand[0, :2])
            hands[side] = to_browser(hand, w, h)
        out += main.process_hands({**hands, "w": w, "h": h}, state, t)["new"] or ""
    return out


def slide(start, sec, dist):
    """start초부터 sec초 동안 천천히 출발해 천천히 멈추며 dist만큼 옮긴다"""
    u = lambda t: min(max((t - start) / sec, 0), 1)
    return lambda t: dist * u(t) ** 2 * (3 - 2 * u(t))


L = sorted(glob.glob(str(DATA / "*" / "L" / "*.npz")))[0]
assert spell(L, lambda t: 0, 3) == "L"                                   # 들고만 있으면 한 번
assert spell(L, slide(1, .4, 1.2), 3) == "LL"                            # 옆으로 밀면 한 번 더
assert spell(L, slide(1, .4, -1.2), 3, fps=12) == "LL"                   # 반대쪽, 느린 휴대폰
assert spell(L, slide(0.5, 2, 1.2), 3) == "L"                            # 천천히 흔들리는 손은 아니다
assert spell(L, lambda t: None if 1 <= t < 1.5 else 0, 3) == "LL"        # 손을 내렸다 다시 올리면 한 번 더
assert spell(L, lambda t: None if 1 <= t < 1.1 else 0, 3) == "L"         # 검출이 잠깐 끊긴 것은 아니다
print("OK")
