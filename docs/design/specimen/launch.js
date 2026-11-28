/* 启动序列：一个 t（毫秒）决定整屏状态，方便定格截图与逐帧核对。 */

const DURATION = 1600;
const q = (id) => document.getElementById(id);

const stage = q("stage");
const sweep = q("sweep");
const boot = q("boot");
const mark = q("mark");
const word = q("word");
const sub = q("sub");
const lines = [q("l1"), q("l2"), q("l3")];
const shell = q("shell");
const rail = q("rail");
const topbar = q("topbar");
const kpis = q("kpis");
const main = q("main");
const frame = q("frame");
const live = q("live");
const label = q("tlabel");
const playBtn = q("play");
const kpiValues = Array.from(document.querySelectorAll(".k-value, .ladder b[data-to]"));

const clamp01 = (value) => Math.min(1, Math.max(0, value));
const seg = (t, from, to) => clamp01((t - from) / (to - from));
const easeOut = (t) => 1 - Math.pow(1 - t, 3);
const easeStd = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);

const storedNumbers = kpiValues.map((el) => ({
  el,
  target: Number(el.dataset.to ?? "0"),
  decimals: Number(el.dataset.dec ?? "0"),
  suffix: el.querySelector("em")?.outerHTML ?? "",
}));

function renderNumbers(progress) {
  for (const item of storedNumbers) {
    const value = item.target * progress;
    item.el.innerHTML = `${value.toFixed(item.decimals)}${item.suffix}`;
  }
}

function render(t) {
  // 1) 发丝线：0 — 320 展开，320 — 520 淡出
  const sweepGrow = easeOut(seg(t, 0, 320));
  const sweepFade = 1 - seg(t, 320, 520);
  sweep.style.width = `${sweepGrow * 96}%`;
  sweep.style.opacity = String(0.9 * sweepFade);

  // 2) 品牌块：120 落位，180 起收字距，760 开始让位给主界面
  const bootFade = 1 - easeStd(seg(t, 760, 1000));
  boot.style.opacity = String(bootFade);
  boot.style.transform = `translateY(${(1 - easeOut(seg(t, 120, 600))) * 6}px)`;

  mark.style.opacity = String(easeOut(seg(t, 120, 420)));
  mark.style.transform = `scale(${0.92 + 0.08 * easeOut(seg(t, 120, 480))})`;

  word.style.opacity = String(easeStd(seg(t, 180, 520)));
  const tracking = 0.42 - 0.28 * easeOut(seg(t, 180, 640));
  word.style.letterSpacing = `${tracking}em`;
  word.style.textIndent = `${tracking}em`;

  sub.style.opacity = String(easeStd(seg(t, 300, 620)));

  lines.forEach((line, index) => {
    const from = 360 + index * 80;
    line.style.opacity = String(easeStd(seg(t, from, from + 180)));
    line.style.transform = `translateY(${(1 - easeOut(seg(t, from, from + 180))) * 4}px)`;
  });

  // 3) 主界面：760 起，四块各差 40 ms
  const shellFade = easeStd(seg(t, 760, 1040));
  shell.style.opacity = String(shellFade);

  const blocks = [rail, topbar, kpis, main];
  blocks.forEach((block, index) => {
    const from = 760 + index * 40;
    const progress = easeOut(seg(t, from, from + 280));
    block.style.opacity = String(progress);
    block.style.transform = `translateY(${(1 - progress) * 8}px)`;
  });

  // 4) KPI 数字：980 — 1300 滚动
  renderNumbers(easeOut(seg(t, 980, 1300)));

  // 5) 首帧：1160 — 1600 归位
  const stageProgress = easeStd(seg(t, 1160, 1600));
  frame.style.opacity = String(stageProgress);
  frame.style.transform = `scale(${1.03 - 0.03 * stageProgress})`;

  // 6) LIVE 点：1400 之后开始呼吸
  live.classList.toggle("pulse", t >= 1400);

  label.textContent = `t = ${Math.round(t)} ms`;
}

let raf = 0;
function play() {
  cancelAnimationFrame(raf);
  const startedAt = performance.now();
  const tick = (now) => {
    const t = Math.min(DURATION, now - startedAt);
    render(t);
    if (t < DURATION) raf = requestAnimationFrame(tick);
  };
  raf = requestAnimationFrame(tick);
}

const params = new URLSearchParams(location.search);
const freezeAt = params.get("t");
if (params.has("static") || freezeAt !== null) {
  const t = Number(freezeAt ?? DURATION);
  render(Number.isFinite(t) ? t : DURATION);
} else {
  render(0);
  play();
}

playBtn.addEventListener("click", () => play());
