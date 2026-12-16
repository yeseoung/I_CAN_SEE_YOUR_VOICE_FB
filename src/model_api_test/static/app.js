// SORI 화상회의 화면 (React, 빌드 없이 htm으로 작성). 서버 API·WebSocket 형식은 예전 app.html과 같다.
import { createElement, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import htm from "htm";
import { Hangul, selftest } from "/static/hangul.js";

const html = htm.bind(createElement);
if (location.search.includes("selftest")) selftest();

// ---------- 공통 ----------
const SPACE_MS = 1500;  // 손을 이만큼 내리고 있으면 띄어쓰기
const CAPTION_IDLE_MS = 3000;  // 자막에 새 글자가 이만큼 없으면 흐려지기 시작한다
const CAPTION_FADE_MS = 1000;  // 흐려져 사라지는 시간 (app.html .caption.fading의 transition과 같게)
const NO_HAND_MS = 3000;       // 손이 이만큼 안 보이면 안내를 띄운다
const ESC_TWICE_MS = 500;      // Esc를 이 시간 안에 두 번 누르면 내 자막 지우기
const RTC_CONFIG = { iceServers: [{ urls: "stun:stun.l.google.com:19302" }] };
const actionsRe = /^[ㄱ-ㅎㅏ-ㅣA-Z]$/;  // 자모 또는 영어 대문자 한 글자만 자막에 추가
const MODELS = [["v2", "V2"], ["v3", "V3"]];
// Tab으로 한글/영어를 바꾼다. 한글은 V2면 서버의 v2.1(10프레임), V3면 v3(1프레임, 더 빠름), 영어는 둘 다 asl(ASL 알파벳)
const SERVER_MODEL = { v2: { ko: "v2.1", en: "asl" }, v3: { ko: "v3", en: "asl" } };
const wsBase = () => `${location.protocol === "https:" ? "wss:" : "ws:"}//${location.host}`;

const prefs = {
    get signDefault() { return localStorage.getItem("pref.signDefault") !== "0"; },
    set signDefault(on) { localStorage.setItem("pref.signDefault", on ? "1" : "0"); },
    get model() { const m = localStorage.getItem("pref.signModel"); return MODELS.some(([v]) => v === m) ? m : MODELS[0][0]; },
    set model(m) { localStorage.setItem("pref.signModel", m); },
};

// 손 검출은 브라우저에서 하고 서버에는 랜드마크만 보낸다
let tracker = null, trackerError = "", maxInFlight = 1;
import("/static/hands.js")
    .then(m => { maxInFlight = m.MAX_IN_FLIGHT; return m.createHandTracker(); })
    .then(t => { tracker = t; })
    .catch(error => { trackerError = String(error?.message || error); console.error("손 검출기 로드 실패:", error); });

// 탭마다 메모리에만 둔다: 탭 두 개로 다른 계정 로그인 가능
// sessionStorage도 탭마다 따로라서 유지되고, 새로고침해도 남는다
let authToken = sessionStorage.getItem("authToken");
const setToken = (t) => { authToken = t; t ? sessionStorage.setItem("authToken", t) : sessionStorage.removeItem("authToken"); };
let onExpired = () => {};

// 마지막 입력 시각. 1시간 입력이 없으면 로그아웃한다 (서버도 1시간 소식 없는 세션은 끝난 것으로 본다)
const IDLE_MS = 60 * 60 * 1000;
let lastInput = Date.now();
for (const ev of ["pointerdown", "pointermove", "keydown", "wheel", "touchstart"])
    addEventListener(ev, () => { lastInput = Date.now(); }, { passive: true });

// 세션 토큰을 붙여 API 호출. 401이면 세션이 끝난 것(서버 재시작 등)이라 로그인 화면으로 보낸다
async function api(path, opts = {}) {
    const res = await fetch(path, { ...opts, headers: { ...(opts.headers || {}), Authorization: `Bearer ${authToken}` } });
    if (res.status === 401) {
        onExpired("세션이 만료되었습니다. 다시 로그인하세요.");
        throw new Error("unauthorized");
    }
    return res;
}

// 홈에 돌아올 때 "불러오는 중"으로 깜빡이지 않게 마지막 회의 목록을 먼저 보여 준다 (로그아웃하면 지운다)
let lastMeetings = null;

// 누르면 theme.js가 테마를 바꾼다
const themeToggle = html`<button type="button" class="theme-toggle" data-theme-toggle aria-label="밝은 화면 / 어두운 화면 전환" title="화면 밝기 전환"></button>`;

// 리퀴드 글라스: 유리 막대의 가장자리에서 뒤 화면이 렌즈처럼 휜다. 막대 크기에 맞춘 굴절 지도(빨강=가로, 파랑=세로, 회색=그대로)를 만들어 쓴다.
// backdrop-filter의 url()은 Chromium만 그리므로, 다른 브라우저는 theme.css .glass의 흐림만 쓴다
let lensCount = 0;
function lens(el) {
    if (!el || !navigator.userAgentData) return;
    const id = `lens-${++lensCount}`, holder = document.createElement("div");
    holder.style.cssText = "position:absolute;width:0;height:0;overflow:hidden";
    document.body.append(holder);
    const resize = new ResizeObserver(() => {
        const w = el.offsetWidth, h = el.offsetHeight, r = h / 2, rim = 9;
        const map = `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}"><defs>
            <linearGradient id="x"><stop stop-color="#000"/><stop offset="1" stop-color="#f00"/></linearGradient>
            <linearGradient id="y" x2="0" y2="1"><stop stop-color="#000"/><stop offset="1" stop-color="#00f"/></linearGradient></defs>
            <rect width="${w}" height="${h}" fill="url(#x)"/><rect width="${w}" height="${h}" fill="url(#y)" style="mix-blend-mode:screen"/>
            <rect x="${rim}" y="${rim}" width="${w - 2 * rim}" height="${h - 2 * rim}" rx="${r - rim}" fill="#800080" style="filter:blur(${rim / 2}px)"/></svg>`;
        holder.innerHTML = `<svg><filter id="${id}" filterUnits="userSpaceOnUse" x="0" y="0" width="${w}" height="${h}" color-interpolation-filters="sRGB">
            <feImage href="data:image/svg+xml,${encodeURIComponent(map)}" x="0" y="0" width="${w}" height="${h}" result="map"/>
            <feDisplacementMap in="SourceGraphic" in2="map" scale="-56" xChannelSelector="R" yChannelSelector="B"/></filter></svg>`;
        el.style.backdropFilter = `blur(7px) url(#${id}) saturate(1.3)`;
    });
    resize.observe(el);
    return () => { resize.disconnect(); holder.remove(); };
}

const SLOGAN = html`수어사용자와 비수어사용자의 글로벌 협업을 위한 플랫폼 <span class="slogan-name">SORI</span>`;
const initial = (name) => (name?.[0] || "U").toUpperCase();


// ---------- 회원가입 ----------
function Register({ onBack }) {
    const [displayName, setDisplayName] = useState("");
    const [email, setEmail] = useState("");
    const [password, setPassword] = useState("");
    const [confirmPassword, setConfirmPassword] = useState("");
    const [msg, setMsg] = useState("");
    const [busy, setBusy] = useState(false);

    const submit = async (e) => {
        e.preventDefault();
        setMsg("");

        if (password !== confirmPassword) {
            setMsg("비밀번호가 일치하지 않습니다.");
            return;
        }

        setBusy(true);

        try {
            const res = await fetch("/api/register", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    display_name: displayName.trim(),
                    email: email.trim(),
                    password,
                    confirm_password: confirmPassword
                }),
            });

            const data = await res.json();

            if (!res.ok || !data.ok) {
                setMsg(data.error || "회원가입에 실패했습니다.");
                return;
            }

            alert("회원가입이 완료되었습니다. 로그인해주세요.");
            onBack();
        } catch (err) {
            setMsg("서버에 연결할 수 없습니다.");
        } finally {
            setBusy(false);
        }
    };

    return html`
        <main class="login">
        ${themeToggle}
            <section class="login-hero">
                <div class="wordmark">SORI</div>
                <div class="hero-body">
                    <h1>${SLOGAN}</h1>
                    <p>지문자를 실시간으로 한글 자막으로 바꿔 주는 1:1 화상회의입니다.</p>
                </div>
                <div class="hero-foot">손 모양 인식은 내 브라우저에서, 글자 판별은 서버에서 합니다.</div>
            </section>

            <section class="login-panel">
                <div class="login-box card">
                    <h2>회원가입</h2>
                    <p class="lead">SORI 계정을 만들어 서비스를 이용해 보세요.</p>

                    <form onSubmit=${submit}>
                        <label class="field">
                            <span>이름</span>
                            <input value=${displayName} onInput=${e => setDisplayName(e.target.value)} autoComplete="name" required />
                        </label>
                        <label class="field">
                            <span>이메일</span>
                            <input type="email" value=${email} onInput=${e => setEmail(e.target.value)} autoComplete="email" required />
                        </label>
                        <label class="field">
                            <span>비밀번호</span>
                            <input type="password" value=${password} onInput=${e => setPassword(e.target.value)} autoComplete="new-password" required />
                        </label>
                        <label class="field">
                            <span>비밀번호 확인</span>
                            <input type="password" value=${confirmPassword} onInput=${e => setConfirmPassword(e.target.value)} autoComplete="new-password" required />
                        </label>

                        <button class="btn btn-primary btn-block" type="submit" disabled=${busy}>
                            ${busy ? "가입 중…" : "회원가입"}
                        </button>
                    </form>

                    <p class="msg" role="status">${msg}</p>
                    <button type="button" class="btn btn-block" onClick=${onBack}>
                        로그인으로 돌아가기
                    </button>
                </div>
            </section>
        </main>`;
}


// ---------- 로그인 ----------
function Login({ message, onLogin }) {
    const [showRegister, setShowRegister] = useState(false);
    const [email, setEmail] = useState("");
    const [password, setPassword] = useState("");
    const [msg, setMsg] = useState({ text: message || "", info: false });
    const [busy, setBusy] = useState(false);

    useEffect(() => setMsg({ text: message || "", info: false }), [message]);
    if (showRegister) {
    return html`<${Register} onBack=${() => setShowRegister(false)} />`;
}

    const submit = async (e) => {
        e.preventDefault();
        setMsg({ text: "", info: false });
        setBusy(true);
        try {
            const res = await fetch("/api/login", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ email: email.trim(), password }),
            });
            const data = await res.json();
            if (!res.ok || !data.ok) { setMsg({ text: data.error || "로그인에 실패했습니다.", info: false }); return; }
            setToken(data.token);
            onLogin({ name: data.name, role: data.role });
        } catch (err) {
            setMsg({ text: "서버에 연결할 수 없습니다.", info: false });
        } finally {
            setBusy(false);
        }
    };

    // 소셜 로그인은 UI만 — 기능은 추후 연결
    const social = (provider) =>
        setMsg({ text: `${provider} 로그인은 준비 중이에요. 다른 계정으로 로그인해 주세요.`, info: true });

    return html`
    <main class="login">
        ${themeToggle}
        <section class="login-hero">
            <div class="wordmark">SORI</div>
            <div class="hero-body">
                <h1>${SLOGAN}</h1>
                <p>지문자를 실시간으로 한글 자막으로 바꿔 주는 1:1 화상회의입니다.</p>
            </div>
            <div class="hero-foot">손 모양 인식은 내 브라우저에서, 글자 판별은 서버에서 합니다.</div>
        </section>

        <section class="login-panel">
            <div class="login-box card">
                <h2>로그인</h2>
                <p class="lead">회의를 열거나 코드로 참여하려면 로그인하세요.</p>
                <form onSubmit=${submit}>
    <label class="field">
        <span>이메일</span>
        <input
            type="text"
            value=${email}
            onInput=${e => setEmail(e.target.value)}
            autoComplete="username"
            required
        />
    </label>

    <label class="field">
        <span>비밀번호</span>
        <input
            type="password"
            value=${password}
            onInput=${e => setPassword(e.target.value)}
            autoComplete="current-password"
            required
        />
    </label>

    <button class="btn btn-primary btn-block" type="submit" disabled=${busy}>
        ${busy ? "로그인 중…" : "로그인"}
    </button>

    <button
        type="button"
        class="btn btn-block"
        onClick=${() => setShowRegister(true)}
    >
        회원가입
    </button>
</form>
                <p class=${"msg" + (msg.info ? " info" : "")} role="status">${msg.text}</p>
                <div class="sep">또는</div>
                <div>
                    <button type="button" class="btn btn-plain btn-block" onClick=${() => social("Google")}>
                        <svg viewBox="0 0 48 48" aria-hidden="true"><path fill="#EA4335" d="M24 9.5c3.54 0 6.71 1.22 9.21 3.6l6.85-6.85C35.9 2.38 30.47 0 24 0 14.62 0 6.51 5.38 2.56 13.22l7.98 6.19C12.43 13.72 17.74 9.5 24 9.5z"/><path fill="#4285F4" d="M46.98 24.55c0-1.57-.15-3.09-.38-4.55H24v9.02h12.94c-.58 2.96-2.26 5.48-4.78 7.18l7.73 6c4.51-4.18 7.09-10.36 7.09-17.65z"/><path fill="#FBBC05" d="M10.53 28.59c-.48-1.45-.76-2.99-.76-4.59s.27-3.14.76-4.59l-7.98-6.19C.92 16.46 0 20.12 0 24c0 3.88.92 7.54 2.56 10.78l7.97-6.19z"/><path fill="#34A853" d="M24 48c6.48 0 11.93-2.13 15.89-5.81l-7.73-6c-2.15 1.45-4.92 2.3-8.16 2.3-6.26 0-11.57-4.22-13.47-9.91l-7.98 6.19C6.51 42.62 14.62 48 24 48z"/></svg>
                        Google로 계속하기
                    </button>
                    <button type="button" class="btn btn-apple btn-block" onClick=${() => social("Apple")}>
                        <svg viewBox="0 0 384 512" fill="currentColor" aria-hidden="true"><path d="M318.7 268.7c-.2-36.7 16.4-64.4 50-84.8-18.8-26.9-47.2-41.7-84.7-44.6-35.5-2.8-74.3 20.7-88.5 20.7-15 0-49.4-19.7-76.4-19.7C63.3 141.2 4 184.8 4 273.5q0 39.3 14.4 81.2c12.8 36.7 59 126.7 107.2 125.2 25.2-.6 43-17.9 75.8-17.9 31.8 0 48.3 17.9 76.4 17.9 48.6-.7 90.4-82.5 102.6-119.3-65.2-30.7-61.7-90-61.7-91.9zm-56.6-164.2c27.3-32.4 24.8-61.9 24-72.5-24.1 1.4-52 16.4-67.9 34.9-17.5 19.8-27.8 44.3-25.6 71.9 26.1 2 49.9-11.4 69.5-34.3z"/></svg>
                        Apple로 계속하기
                    </button>
                </div>
            </div>
        </section>
    </main>`;
}

// ---------- 로그인 이후 공통 헤더 ----------
function Header({ user, screen, go, onLogout }) {
    return html`
    <header class="appbar glass" ref=${lens}>
        <div class="appbar-inner">
            <button class="wordmark wordmark-btn" onClick=${() => go("lobby")}>SORI</button>
            <div class="header-actions">
                <button class="btn btn-primary header-action" onClick=${() => go("create")}><span><span class="wide">빠른 </span>회의 개설</span></button>
                <button class="btn header-action" onClick=${() => go("join")}>회의 참가</button>
                ${themeToggle}
                <button class=${"header-profile" + (screen === "mypage" ? " active" : "")}
                    onClick=${() => go("mypage")}>
                    <span class="avatar">${initial(user.name)}</span>
                    <span class="header-profile-name">${user.name}</span>
                </button>
                ${user.role === "admin" && html`<a class="header-logout" href="/admin">관리자</a>`}
                <button class="link-btn header-logout" onClick=${onLogout}>로그아웃</button>
            </div>
        </div>
    </header>`;
}

// ---------- 하단 슬라이딩 메뉴 ----------
function BottomNav({ screen, go }) {
    const active = screen === "create" ? 0 : screen === "join" ? 2 : 1;

    return html`
    <nav class="bottom-nav" aria-label="주요 화면 이동">
        <div class="bottom-nav-track glass" ref=${lens}>
            <div class="bottom-nav-slider" style=${{ transform: `translateX(${active * 100}%)` }}></div>
            <button class=${"bottom-nav-item" + (active === 0 ? " selected" : "")} aria-current=${active === 0 ? "page" : null}
                onClick=${() => go("create")}>빠른 회의 개설</button>
            <button class=${"bottom-nav-item" + (active === 1 ? " selected" : "")} aria-current=${active === 1 ? "page" : null}
                onClick=${() => go("lobby")}>홈</button>
            <button class=${"bottom-nav-item" + (active === 2 ? " selected" : "")} aria-current=${active === 2 ? "page" : null}
                onClick=${() => go("join")}>회의 참가</button>
        </div>
    </nav>`;
}

// ---------- 회의 개설 / 참가 공통 화면 ----------
function MeetingSetup({ mode, user, onStart, onBack }) {
    const [meetingDate, setMeetingDate] = useState("");
    const [meetingTitle, setMeetingTitle] = useState("");
    const [inviteTarget, setInviteTarget] = useState("");
    const [code, setCode] = useState("");
    const [displayName, setDisplayName] = useState(user.name);
    const [signEnabled, setSignEnabled] = useState(prefs.signDefault);
    const [mediaMode, setMediaMode] = useState("video");
    const [audioDevices, setAudioDevices] = useState([]);
    const [videoDevices, setVideoDevices] = useState([]);
    const [audioId, setAudioId] = useState("");
    const [videoId, setVideoId] = useState("");
    const [stream, setStream] = useState(null);
    const [error, setError] = useState("");
    const videoRef = useRef(null);
    const streamRef = useRef(null);
    const audioContextRef = useRef(null);
    const transferred = useRef(false);

    // 개설 ↔ 참가를 오가도 카메라는 켜 둔 채 이어 쓴다. 입력 오류만 지우고, 카메라 오류(stream 없음)는 남긴다
    useEffect(() => { if (stream) setError(""); }, [mode]);

    useEffect(() => {
        let cancelled = false;

        const openDevices = async () => {
            try {
                const constraints = {
                    audio: audioId ? { deviceId: { exact: audioId } } : true,
                    video: mediaMode === "video"
                        ? (videoId ? { deviceId: { exact: videoId } } : true)
                        : false
                };

                const next = await navigator.mediaDevices.getUserMedia(constraints);

                if (cancelled) {
                    next.getTracks().forEach(track => track.stop());
                    return;
                }

                streamRef.current?.getTracks().forEach(track => track.stop());
                streamRef.current = next;
                setStream(next);
                setError("");

                const devices = await navigator.mediaDevices.enumerateDevices();
                if (!cancelled) {
                    setAudioDevices(devices.filter(d => d.kind === "audioinput"));
                    setVideoDevices(devices.filter(d => d.kind === "videoinput"));
                }
            } catch (err) {
                if (!cancelled) {
                    setError("카메라 또는 마이크에 접근할 수 없습니다. 브라우저 권한을 확인해 주세요.");
                }
            }
        };

        openDevices();

        return () => {
            cancelled = true;
            if (!transferred.current) {
                streamRef.current?.getTracks().forEach(track => track.stop());
            }
        };
    }, [audioId, videoId, mediaMode]);

    // 카메라 미리보기 영상 연결
    useEffect(() => {
        const video = videoRef.current;

        if (video && stream && mediaMode === "video") {
            video.srcObject = stream;
            video.muted = true;
            video.play().catch(() => {});
        }

        return () => {
            if (video) {
                video.pause();
                video.srcObject = null;
            }
        };
    }, [stream, mediaMode]);

    // 오디오 모드: 마이크 입력을 스피커로 실시간 출력
    useEffect(() => {
        if (!stream || mediaMode !== "audio") return;

        let context = null;

        const startAudioTest = async () => {
            try {
                const AudioContextClass =
                    window.AudioContext || window.webkitAudioContext;

                if (!AudioContextClass) {
                    setError("이 브라우저에서는 오디오 미리듣기를 지원하지 않습니다.");
                    return;
                }

                context = new AudioContextClass();
                audioContextRef.current = context;

                const source = context.createMediaStreamSource(stream);
                const gain = context.createGain();

                // 하울링 방지를 위해 출력 음량을 낮춰 시작
                gain.gain.value = 0.5;

                source.connect(gain);
                gain.connect(context.destination);

                if (context.state === "suspended") {
                    await context.resume();
                }

                setError("");
            } catch (err) {
                setError("마이크 오디오 미리듣기를 시작하지 못했습니다. 브라우저 권한을 확인해 주세요.");
            }
        };

        startAudioTest();

        return () => {
            if (context && context.state !== "closed") {
                context.close().catch(() => {});
            }
            if (audioContextRef.current === context) {
                audioContextRef.current = null;
            }
        };
    }, [stream, mediaMode]);

    const start = async (e) => {
        e.preventDefault();
        setError("");

        if (!stream) {
            setError("카메라 또는 마이크 연결을 확인해 주세요.");
            return;
        }

        if (mode === "join" && !code.trim()) {
            setError("회의 코드를 입력하세요.");
            return;
        }

        if (mode === "join" && !displayName.trim()) {
            setError("회의에서 사용할 이름을 입력하세요.");
            return;
        }

        const result = await onStart({
            stream,
            code: code.trim(),
            details: {
                meetingDate,
                meetingTitle,
                inviteTarget,
                signEnabled,
                displayName,
                mediaMode
            }
        });

        if (result !== true) {
            setError(typeof result === "string" ? result : "회의를 시작할 수 없습니다.");
            return;
        }

        transferred.current = true;
    };

    const creating = mode === "create";

    return html`
    <main class="setup-page">
        <div class="setup-layout">
            <section class="setup-card card" key=${mode}>
                <h1>${creating ? "회의 세부사항을 입력하세요" : "간편하게 회의에 참가하세요"}</h1>

                <form onSubmit=${start} class="setup-form">
                    ${creating ? html`
                        <label class="field"><span>회의 일정</span>
                            <input type="date" value=${meetingDate}
                                onChange=${e => setMeetingDate(e.target.value)} /></label>
                        <label class="field"><span>회의 제목</span>
                            <input value=${meetingTitle}
                                onInput=${e => setMeetingTitle(e.target.value)} /></label>
                        <label class="field"><span>초대 대상자</span>
                            <input value=${inviteTarget}
                                onInput=${e => setInviteTarget(e.target.value)} /></label>
                        <label class="field"><span>회의 코드</span>
                            <input value="회의 시작 시 자동 생성" disabled /></label>
                    ` : html`
                        <label class="field"><span>회의 코드</span>
                            <input value=${code} onInput=${e => setCode(e.target.value)}
                                placeholder="6자리 코드" autoComplete="off" /></label>
                        <label class="field"><span>이름</span>
                            <input value=${displayName} onInput=${e => setDisplayName(e.target.value)} /></label>
                    `}

                    <p class="setup-error" role="alert">${error}</p>

                    <div class="setup-actions">
                        <label class="setup-toggle-row">
                            <span>수어 자막 사용</span>
                            <input type="checkbox" class="switch"
                                checked=${signEnabled}
                                onChange=${e => setSignEnabled(e.target.checked)} />
                        </label>
                        <button class="btn btn-primary setup-start-btn" type="submit">
                            ${creating ? "시작" : "참가"}
                        </button>
                    </div>
                </form>
            </section>

            <section class="setup-card setup-preview-card card">
                <div class="setup-preview">
                    <div class="setup-preview-note">
                        ${mediaMode === "audio" ? "마이크 소리를 들려주는 중" : stream ? "" : error ? "카메라를 사용할 수 없어요" : "카메라를 켜는 중…"}
                    </div>
                    ${mediaMode === "video" && html`<video class="setup-preview-video" ref=${el => {
                            videoRef.current = el;
                            if (el && stream && el.srcObject !== stream) {
                                el.srcObject = stream;
                                el.play().catch(() => {});
                            }
                        }} onPlaying=${e => e.target.classList.add("playing")} autoplay muted playsInline></video>`}
                    <span class="tile-name">화면 미리보기</span>
                    <div class="setup-mode-switch">
                        <button type="button"
                            class=${mediaMode === "audio" ? "active" : ""} aria-pressed=${mediaMode === "audio"}
                            onClick=${() => setMediaMode("audio")}>오디오</button>
                        <button type="button"
                            class=${mediaMode === "video" ? "active" : ""} aria-pressed=${mediaMode === "video"}
                            onClick=${() => setMediaMode("video")}>비디오</button>
                    </div>
                </div>

                <label class="field">
                    <span>마이크</span>
                    <select value=${audioId}
                        onChange=${e => setAudioId(e.target.value)}>
                        <option value="">기본 마이크</option>
                        ${audioDevices.map((d, i) => html`
                            <option key=${d.deviceId || i} value=${d.deviceId}>
                                ${d.label || `마이크 ${i + 1}`}
                            </option>`)}
                    </select>
                </label>

                <label class="field">
                    <span>카메라</span>
                    <select value=${videoId}
                        onChange=${e => setVideoId(e.target.value)}>
                        <option value="">기본 카메라</option>
                        ${videoDevices.map((d, i) => html`
                            <option key=${d.deviceId || i} value=${d.deviceId}>
                                ${d.label || `카메라 ${i + 1}`}
                            </option>`)}
                    </select>
                </label>
            </section>
        </div>
    </main>`;
}

// ---------- 홈 ----------
function Lobby({ user, onEnter, message }) {
    const [msg, setMsg] = useState("");
    const [meetings, setMeetings] = useState(lastMeetings);

    const load = async () => {
        try {
            const res = await api("/api/meetings");
            setMeetings(lastMeetings = (await res.json()).meetings || []);
        } catch (e) {
            setMeetings("error");
        }
    };

    useEffect(() => { load(); }, []);

    const enter = async (code) => {
        setMsg("");
        const err = await onEnter(code);
        if (err) setMsg(err);
    };

    let list;
    if (meetings === null) {
        list = html`<p class="ml-empty">불러오는 중…</p>`;
    } else if (meetings === "error") {
        list = html`<p class="ml-empty">목록을 불러오지 못했습니다. 새로고침을 눌러 다시 시도하세요.</p>`;
    } else if (!meetings.length) {
        list = html`<p class="ml-empty">아직 열린 회의가 없어요. 새 회의를 시작해 보세요.</p>`;
    } else {
        list = html`<ul class="ml">${meetings.map(m => html`
            <li class="ml-row" key=${m.code}>
                <span class=${"ml-live" + (m.live ? " on" : "")}>${m.live ? "진행 중" : "종료"}</span>
                <span class="ml-code">${m.code}</span>
                <span class="ml-host">개설자 ${m.host}</span>
                <span class="ml-count">${m.participants}명 참여</span>
                <button class="btn btn-sm" onClick=${() => enter(m.code)}>참여</button>
            </li>`)}</ul>`;
    }

    return html`
    <main class="home-page">
        <div class="home-dashboard">
            <aside class="dashboard-panel schedule-panel card">
                <h2>내 일정</h2>
                <p class="panel-empty">표시할 일정이 없어요</p>
            </aside>

            <section class="home-hero card">
                <h1>${SLOGAN}</h1>
                <p><span class="avatar" aria-hidden="true">${initial(user.name)}</span>${user.name}님 환영합니다.</p>
            </section>

            <aside class="dashboard-panel notification-panel card">
                <h2>알림</h2>
                <p class="panel-empty">새 알림이 없어요</p>
            </aside>
        </div>

        <div class="home-feedback" role="alert">${msg || message || ""}</div>

        <section class="meeting-section card">
            <div class="section-head">
                <h2>회의 목록</h2>
                <button class="link-btn" onClick=${() => { setMeetings(null); load(); }}>새로고침</button>
            </div>
            ${list}
        </section>
    </main>`;
}

// ---------- 마이페이지 ----------
function MyPage({ user }) {
    const [signDefault, setSignDefault] = useState(prefs.signDefault);
    const toggle = (e) => { prefs.signDefault = e.target.checked; setSignDefault(e.target.checked); };
    const [joined, setJoined] = useState("불러오는 중…");
    useEffect(() => {
        api("/api/me")
            .then(res => res.json())
            .then(d => setJoined(new Date(d.user.created_at).toLocaleDateString("ko-KR")))
            .catch(() => setJoined("불러오지 못했습니다"));
    }, []);
    const kind = user.role === "admin" ? "관리자 계정" : "사용자 계정";
    return html`
    <main class="page">
        <h1 class="page-title">마이페이지</h1>
        <section class="profile">
            <span class="avatar avatar-lg" aria-hidden="true">${initial(user.name)}</span>
            <div>
                <div class="profile-name">${user.name}</div>
                <div class="profile-meta">@${user.name}</div>
            </div>
        </section>
        <dl class="info card">
            <div><dt>아이디</dt><dd>${user.name}</dd></div>
            <div><dt>계정 유형</dt><dd>${kind}</dd></div>
            <div><dt>가입일</dt><dd>${joined}</dd></div>
        </dl>
        <h2 class="sub-title">환경 설정</h2>
        <label class="setting card">
            <span>회의에 들어가면 수어 자막 켜기</span>
            <input type="checkbox" class="switch" checked=${signDefault} onChange=${toggle} />
        </label>
    </main>`;
}

// ---------- 회의실 ----------
function Tile({ name, stream, local, caption, videoRef }) {
    const setVideo = (el) => {
        if (videoRef) videoRef.current = el;
        if (!el) return;
        el.muted = !!local;  // 내 소리는 내 스피커로 다시 내지 않는다
        if (el.srcObject !== stream) el.srcObject = stream;
    };
    return html`
    <figure class=${"tile" + (local ? " local" : "")}>
        ${stream ? html`<video ref=${setVideo} autoPlay playsInline></video>`
                 : html`<div class="tile-wait">영상 연결 중…</div>`}
        <figcaption class="tile-name">${name}</figcaption>
        ${caption}
    </figure>`;
}

// 새 글자 없이 CAPTION_IDLE_MS가 지나면 흐려지고, 다 사라지면 onFaded를 부른다 (내 자막은 그때 내용을 지운다)
function Caption({ text, composing = "", live, onFaded }) {
    const [fading, setFading] = useState(false);
    const shown = (text + composing).trimEnd();  // 손을 내려 생긴 띄어쓰기는 새 입력으로 보지 않는다
    useEffect(() => {
        setFading(false);
        if (!shown) return;
        const fade = setTimeout(() => setFading(true), CAPTION_IDLE_MS);
        const gone = setTimeout(() => onFaded?.(), CAPTION_IDLE_MS + CAPTION_FADE_MS);
        return () => { clearTimeout(fade); clearTimeout(gone); };
    }, [shown]);
    if (!text && !composing) return null;
    return html`<p class=${"caption" + (fading ? " fading" : "")} aria-live=${live ? "polite" : null}>${text}${composing && html`<span class="composing">${composing}</span>`}</p>`;
}

function Room({ code, stream, user, onLeave }) {
    const [peers, setPeers] = useState([]);          // [{id, name, stream}]
    const [captions, setCaptions] = useState({});    // peerId -> 자막
    const [own, setOwn] = useState(["", ""]);        // 내 자막 [확정, 조합 중]
    const [signOn, setSignOn] = useState(prefs.signDefault);
    const [model, setModel] = useState(prefs.model);
    const [lang, setLang] = useState("ko");          // 한글(ko) / 영어(en)
    const serverModel = SERVER_MODEL[model][lang];
    const [copied, setCopied] = useState(false);
    const [signHint, setSignHint] = useState("");    // 인식이 안 되는 이유. 잘 되고 있으면 빈 문자열
    const localVideo = useRef(null);
    const roomSocket = useRef(null);
    const composer = useRef(null);
    if (!composer.current) composer.current = new Hangul();
    const hand = useRef({ lastSeen: 0, spaced: false });

    // 내 자막은 내 영상 아래에 보이고, 다른 참가자에게 전송된다
    const publishCaption = () => {
        const c = composer.current;
        setOwn(c.parts());
        const ws = roomSocket.current;
        if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "caption", text: c.text() }));
    };

    // 시그널링 + WebRTC
    useEffect(() => {
        const pcs = new Map();      // peerId -> RTCPeerConnection
        const names = new Map();    // peerId -> 이름
        let signalQueue = Promise.resolve();
        const ws = new WebSocket(`${wsBase()}/ws/room/${encodeURIComponent(code)}?token=${encodeURIComponent(authToken)}`);
        roomSocket.current = ws;

        // 상대 타일은 입장 알림을 받자마자 만든다. 영상(WebRTC) 연결이 늦거나 실패해도 상대 자막은 보여야 한다
        const upsert = (id, s) => setPeers(ps => {
            const i = ps.findIndex(p => p.id === id);
            if (i < 0) return [...ps, { id, name: names.get(id) || "참가자", stream: s || null }];
            if (!s) return ps;
            const next = [...ps]; next[i] = { ...next[i], stream: s }; return next;
        });
        const sendSignal = (to, data) => {
            if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "signal", to, data }));
        };
        const createPeer = (peerId, isInitiator) => {
            const pc = new RTCPeerConnection(RTC_CONFIG);
            pcs.set(peerId, pc);
            stream.getTracks().forEach(track => pc.addTrack(track, stream));
            pc.onicecandidate = (e) => { if (e.candidate) sendSignal(peerId, { candidate: e.candidate }); };
            pc.ontrack = (e) => upsert(peerId, e.streams[0]);
            if (isInitiator) {
                pc.createOffer()
                    .then(offer => pc.setLocalDescription(offer))
                    .then(() => sendSignal(peerId, { sdp: pc.localDescription }));
            }
            return pc;
        };
        const handleSignal = async (from, data) => {
            const pc = pcs.get(from) || createPeer(from, false);
            if (data.sdp) {
                await pc.setRemoteDescription(data.sdp);
                if (data.sdp.type === "offer") {
                    await pc.setLocalDescription(await pc.createAnswer());
                    sendSignal(from, { sdp: pc.localDescription });
                }
            } else if (data.candidate) {
                try { await pc.addIceCandidate(data.candidate); } catch (e) { console.warn("ICE 후보 추가 실패", e); }
            }
        };

        ws.onmessage = (event) => {
            const msg = JSON.parse(event.data);
            if (msg.type === "welcome") {
                // 기존 참가자들에게 내가 먼저 연결을 건다(offer 발신)
                for (const p of msg.peers) {
                    names.set(p.peerId, p.name);
                    upsert(p.peerId);
                    createPeer(p.peerId, true);
                }
            } else if (msg.type === "peer-joined") {
                // 새 참가자는 자기가 offer를 보내 온다. 여기서는 이름만 기억.
                names.set(msg.peerId, msg.name);
                upsert(msg.peerId);
            } else if (msg.type === "signal") {
                // 시그널은 도착 순서대로 하나씩 처리한다. 동시에 처리하면 offer 적용이 끝나기 전에
                // 도착한 ICE 후보가 버려져 다른 네트워크끼리 연결이 안 된다
                signalQueue = signalQueue.then(() => handleSignal(msg.from, msg.data)).catch(console.error);
            } else if (msg.type === "caption") {
                setCaptions(c => ({ ...c, [msg.from]: msg.text }));
            } else if (msg.type === "peer-left") {
                pcs.get(msg.peerId)?.close();
                pcs.delete(msg.peerId);
                names.delete(msg.peerId);
                setPeers(ps => ps.filter(p => p.id !== msg.peerId));
                setCaptions(c => { const { [msg.peerId]: _, ...rest } = c; return rest; });
            }
        };

        const closeWs = () => ws.close();
        window.addEventListener("beforeunload", closeWs);
        return () => {
            window.removeEventListener("beforeunload", closeWs);
            pcs.forEach(pc => pc.close());
            ws.onmessage = null;
            ws.close();
            roomSocket.current = null;
            stream.getTracks().forEach(t => t.stop());
        };
    }, []);

    // 수어 인식 (/ws/sign): 켜져 있는 동안 연결하고, 모델을 바꾸면 새 모델로 다시 연결한다
    useEffect(() => {
        if (!signOn) return;
        let ws = null, timer = null, retry = null, inFlight = 0, done = false, handAt = performance.now();
        const stop = () => {
            clearInterval(timer); timer = null;
            if (ws) { ws.onclose = null; ws.close(); ws = null; }
            inFlight = 0;
        };
        const start = () => {
            ws = new WebSocket(`${wsBase()}/ws/sign?model=${serverModel}`);
            ws.onmessage = (event) => {
                inFlight--;
                const data = JSON.parse(event.data);
                const now = performance.now();
                if (data.detected) handAt = now;
                setSignHint(now - handAt > NO_HAND_MS ? "손이 보이지 않아요. 손 전체가 화면에 들어오게 해 주세요" : "");
                const h = hand.current;
                if (!data.detected) {
                    // 손 내림: 오래 내리고 있으면 띄어쓰기 한 번
                    if (!h.spaced && composer.current.text() && (now - h.lastSeen) > SPACE_MS) {
                        composer.current.space(); publishCaption(); h.spaced = true;
                    }
                    return;
                }
                h.lastSeen = now; h.spaced = false;
                // 서버가 새로 확정한 글자만 넣는다 (같은 글자 3번 연속, 로컬 웹캠과 같은 규칙)
                if (data.new && actionsRe.test(data.new)) {
                    composer.current.input(data.new);
                    publishCaption();
                }
            };
            // 서버 오류나 네트워크 문제로 끊기면 1초 뒤 다시 연결한다
            ws.onclose = () => { stop(); if (!done) retry = setTimeout(start, 1000); };
            timer = setInterval(() => {
                const video = localVideo.current;
                if (!video || video.readyState < 2 || !ws || ws.readyState !== WebSocket.OPEN || inFlight >= maxInFlight) return;
                if (!tracker) { handAt = performance.now(); return setSignHint(trackerError ? `손 인식을 켜지 못했어요: ${trackerError}` : "손 인식 준비 중…"); }
                try { ws.send(JSON.stringify(tracker.detect(video))); inFlight++; } catch (e) { setSignHint(`손 인식 오류: ${e?.message || e}`); }
            }, 33);  // 학습 데이터와 같은 30fps: 10프레임 창 = 0.33초
        };
        start();
        return () => { done = true; clearTimeout(retry); stop(); setSignHint(""); };
    }, [signOn, serverModel]);

    // Tab으로 한글/영어 전환. Shift+Tab은 그대로 포커스 이동, 입력칸·선택칸 안에서는 원래 Tab 동작
    useEffect(() => {
        const onKey = (e) => {
            if (e.key !== "Tab" || e.shiftKey || e.altKey || e.ctrlKey || e.metaKey || e.target.closest?.("input, select, textarea")) return;
            e.preventDefault();
            setLang(l => l === "ko" ? "en" : "ko");
        };
        addEventListener("keydown", onKey);
        return () => removeEventListener("keydown", onKey);
    }, []);

    const toggleSign = () => {
        if (signOn) { composer.current.reset(); publishCaption(); }
        setSignOn(!signOn);
    };
    const clearCaption = () => { composer.current.reset(); publishCaption(); };

    // Esc 두 번으로 내 자막 지우기
    useEffect(() => {
        let last = -Infinity;
        const onKey = (e) => {
            if (e.key !== "Escape" || e.repeat) return;
            const now = performance.now();
            if (now - last < ESC_TWICE_MS) { clearCaption(); last = -Infinity; } else last = now;
        };
        addEventListener("keydown", onKey);
        return () => removeEventListener("keydown", onKey);
    }, []);
    const changeModel = (e) => { prefs.model = e.target.value; setModel(e.target.value); };
    const copyCode = async () => {
        try { await navigator.clipboard.writeText(code); } catch (e) { return; }
        setCopied(true);
        setTimeout(() => setCopied(false), 1200);
    };

    const solo = peers.length === 0;
    return html`
    <main class="room" data-theme="dark">
        <header class="room-top">
            <span class="conn"><span class="dot"></span>연결됨</span>
            <span class="codechip glass">
                <span class="codechip-label">회의 코드</span>
                <span class="codechip-code">${code}</span>
                <button class=${"btn btn-plain copy" + (copied ? " copied" : "")} onClick=${copyCode} aria-label="회의 코드 복사" title="코드 복사">
                    ${copied ? "복사됨" : "복사"}
                </button>
            </span>
        </header>

        <section class=${"stage" + (solo ? " solo" : "")}>
            ${peers.map(p => html`
                <${Tile} key=${p.id} name=${p.name} stream=${p.stream}
                    caption=${html`<${Caption} text=${captions[p.id] || ""} live />`} />`)}
            <${Tile} key="local" local name=${`${user.name} (나)`} stream=${stream} videoRef=${localVideo}
                caption=${html`${signHint && html`<p class="sign-hint" role="status">${signHint}</p>`}<${Caption} text=${own[0]} composing=${own[1]} onFaded=${clearCaption} />`} />
            ${solo && html`<p class="waiting">상대가 들어오기를 기다리는 중이에요. 회의 코드 <b>${code}</b>를 공유하세요.</p>`}
        </section>

        <footer class="dock glass" ref=${lens}>
            <button class=${"btn btn-plain pill" + (signOn ? " on" : "")} aria-pressed=${signOn} onClick=${toggleSign}>
                <span class="pill-dot"></span>수어 자막 ${signOn ? "켜짐" : "꺼짐"}
            </button>
            <label class="btn btn-plain pill pill-select">
                <span>모델</span>
                <select value=${model} onChange=${changeModel} aria-label="수어 인식 모델">
                    ${MODELS.map(([v, label]) => html`<option key=${v} value=${v}>${label}</option>`)}
                </select>
            </label>
            <button class="btn btn-plain pill" onClick=${() => setLang(l => l === "ko" ? "en" : "ko")} title="Tab 키로도 바꿀 수 있어요"
                aria-label=${`인식 언어: ${lang === "ko" ? "한글" : "영어"}. 누르면 전환`}>
                ${lang === "ko" ? "한글" : "영어(ASL)"} <kbd>Tab</kbd>
            </button>
            <button class="btn btn-plain pill pill-leave" onClick=${onLeave}>나가기</button>
        </footer>
    </main>`;
}

// ---------- 앱 ----------
const NAV_ORDER = ["create", "lobby", "join"];  // 하단바 순서. 화면이 밀리는 방향을 정한다
function App() {
    const [user, setUser] = useState(null);
    const [screen, setScreen] = useState("lobby");
    const [room, setRoom] = useState(null);
    const [loginMsg, setLoginMsg] = useState("");
    const [restoring, setRestoring] = useState(!!authToken);  // 새로고침 뒤 저장된 토큰으로 로그인 복원 중

    const endSession = (message = "") => {
        setToken(null);
        lastMeetings = null;
        setUser(null); setRoom(null); setScreen("lobby"); setLoginMsg(message);
    };
    onExpired = endSession;

    const logout = (message = "") => {
        fetch("/api/logout", { method: "POST", headers: { Authorization: `Bearer ${authToken}` } }).catch(() => {});
        endSession(message);
    };

    // 새로고침: 저장된 토큰이 아직 유효하면 로그인 화면 없이 이어 간다 (401이면 api가 로그인 화면으로 보낸다)
    useEffect(() => {
        if (!authToken) return;
        api("/api/heartbeat", { method: "POST" })
            .then(r => r.json()).then(d => setUser({ name: d.name, role: d.role }))
            .catch(() => {})
            .finally(() => setRestoring(false));
    }, []);

    // 로그인해 있는 동안 1분마다 접속 중임을 알린다 (tools/db_users.sh는 3분 넘게 소식 없으면 접속 끊김으로 본다).
    // 1시간 입력이 없으면 로그아웃. 회의 중에는 카메라로 참여하고 있으니 입력이 없어도 활동으로 본다
    useEffect(() => {
        if (!user) return;
        const id = setInterval(() => {
            if (!room && Date.now() - lastInput > IDLE_MS) return logout("1시간 동안 활동이 없어 로그아웃되었습니다.");
            api("/api/heartbeat", { method: "POST" }).catch(() => {});
        }, 60_000);
        return () => clearInterval(id);
    }, [user, room]);

    // 화면 이동. 움직임은 app.html의 screen-in이 맡고, 여기서는 방향만 정한다
    const go = (next) => {
        if (next === screen) return;
        const from = NAV_ORDER.indexOf(screen), to = NAV_ORDER.indexOf(next);
        document.documentElement.style.setProperty("--dir", from < 0 || to < 0 ? 0 : Math.sign(to - from));
        setScreen(next);
        scrollTo(0, 0);
    };

    // 회의 설정 화면에서 기존 서버 API를 이용해 회의를 시작한다.
    const startConfiguredMeeting = async ({ stream, code, details }) => {
        try {
            let meetingCode = code;

            if (screen === "create") {
                const res = await api("/api/meetings", { method: "POST" });
                if (!res.ok) return "회의를 개설할 수 없습니다.";

                const data = await res.json();
                meetingCode = data.code;
            } else {
                const res = await api(`/api/meetings/${encodeURIComponent(code)}`);
                if (!res.ok) return "존재하지 않는 회의 코드입니다.";
            }

            prefs.signDefault = details.signEnabled;

            const roomUser = {
                ...user,
                name: screen === "join"
                    ? details.displayName.trim()
                    : user.name
            };

            setRoom({
                code: meetingCode,
                stream,
                roomUser
            });

            return true;
        } catch (err) {
            return "서버에 연결할 수 없습니다. 잠시 후 다시 시도해 주세요.";
        }
    };

    if (restoring) return null;
    if (!user) {
        return html`<${Login} message=${loginMsg}
            onLogin=${u => {
                setUser(u);
                setScreen("lobby");
                setLoginMsg("");
            }} />`;
    }

    if (room) {
        return html`<${Room}
            key=${room.code}
            code=${room.code}
            stream=${room.stream}
            user=${room.roomUser || user}
            onLeave=${() => {
                setRoom(null);
                setScreen("lobby");
            }}
        />`;
    }

    return html`
        <div class="app-shell">
            <${Header}
                user=${user}
                screen=${screen}
                go=${go}
                onLogout=${() => logout()}
            />

            ${screen === "mypage"
                ? html`<${MyPage} user=${user} />`
                : screen === "create" || screen === "join"
                    ? html`<${MeetingSetup}
                        mode=${screen}
                        user=${user}
                        onStart=${startConfiguredMeeting}
                    />`
                    : html`<${Lobby}
                        user=${user}
                        onEnter=${async code => {
                            try {
                                const res = await api(`/api/meetings/${encodeURIComponent(code)}`);
                                if (!res.ok) return "존재하지 않는 회의 코드입니다.";

                                const stream = await navigator.mediaDevices.getUserMedia({
                                    video: true,
                                    audio: true
                                });

                                setRoom({
                                    code,
                                    stream,
                                    roomUser: user
                                });
                            } catch (err) {
                                return "회의에 참가할 수 없습니다. 카메라·마이크 권한과 서버 연결을 확인해 주세요.";
                            }
                        }}
                    />`
            }

            ${screen !== "mypage" ? html`
                <${BottomNav} screen=${screen} go=${go} />
            ` : ""}
        </div>`;
}

createRoot(document.getElementById("root")).render(html`<${App} />`);
