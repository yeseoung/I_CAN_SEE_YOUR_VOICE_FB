// 다크(기본)·라이트 테마. 화면이 그려지기 전에 정해야 깜빡이지 않으므로 <head>에서 일반 스크립트로 부른다.
// data-theme-toggle이 붙은 버튼이면 어느 페이지에서든 테마를 바꾼다
{
    const root = document.documentElement;
    root.dataset.theme = localStorage.getItem("theme") === "light" ? "light" : "dark";
    addEventListener("click", (e) => {
        if (!e.target.closest("[data-theme-toggle]")) return;
        root.dataset.theme = root.dataset.theme === "light" ? "dark" : "light";
        localStorage.setItem("theme", root.dataset.theme);
    });
}
