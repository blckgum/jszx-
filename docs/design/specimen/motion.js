// 动效样张交互脚本：视图切换、指示器、数字滚动、列表插入、风险升级、折线绘制、Toast
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/* 1. 视图切换：优先 View Transitions，回退 class 过渡 */
const panes = $$(".view-pane");
let viewIndex = 0;

function applyView(next) {
  panes.forEach((p, i) => p.classList.toggle("on", i === next));
  viewIndex = next;
}

function switchView(next) {
  if (reduce) return applyView(next);
  if (document.startViewTransition) {
    document.startViewTransition(() => applyView(next));
  } else {
    applyView(next);
  }
}

$$("[data-view-to]").forEach((btn) => {
  btn.addEventListener("click", () => switchView(Number(btn.dataset.viewTo)));
});
applyView(0);

/* 2. 侧栏指示器：transform 位移，不做 height/layout 动画 */
const rail = $(".rail");
const railBtns = $$(".rail button", rail);
const railBodyTitle = $(".rail-body h3");
const railBodyText = $(".rail-body p");
const copy = [
  ["实时轨迹", "视频 + 叠加层，帧同步渲染。"],
  ["事件复盘", "按事件回放轨迹与曲线。"],
  ["系统观测", "管线耗时、日志与队列。"],
  ["标定", "四点单应校正与残差复核。"],
];
railBtns.forEach((btn, i) => {
  btn.addEventListener("click", () => {
    railBtns.forEach((b) => b.classList.toggle("on", b === btn));
    const top = btn.offsetTop + 9;
    $(".rail-ind").style.transform = `translateY(${top - 10}px)`;
    railBodyTitle.textContent = copy[i][0];
    railBodyText.textContent = copy[i][1];
  });
});

/* 3. 数字滚动：只补间变化量，tabular 数字避免抖动 */
const numEl = $("#num");
let numValue = 41.6;

function tween(from, to, ms, onFrame) {
  const t0 = performance.now();
  const step = (t) => {
    const k = Math.min(1, (t - t0) / ms);
    const e = 1 - Math.pow(1 - k, 3); // ease-out cubic
    onFrame(from + (to - from) * e);
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function bumpNum(delta) {
  const next = Math.round((numValue + delta) * 10) / 10;
  if (reduce) { numValue = next; numEl.textContent = next.toFixed(1); return; }
  tween(numValue, next, 320, (v) => { numEl.textContent = v.toFixed(1); });
  numValue = next;
}

$("#bump").addEventListener("click", () => bumpNum(0.4));
$("#drop").addEventListener("click", () => bumpNum(-0.6));

/* 4. 列表插入：新行从顶部进入，其余行不下推（固定行高） */
const feed = $("#feed");
let feedSeq = 0;
const subjects = ["V-021 · L3 临界", "P-088 · L2 注意", "V-034 · L1 超速", "B-006 · L0 正常"];

$("#push").addEventListener("click", () => {
  const row = document.createElement("div");
  row.className = "feed-row enter";
  const now = new Date();
  const hh = String(now.getHours()).padStart(2, "0");
  const mm = String(now.getMinutes()).padStart(2, "0");
  const ss = String(now.getSeconds()).padStart(2, "0");
  row.innerHTML = `<span class="t">${hh}:${mm}:${ss}</span><span>${subjects[feedSeq++ % subjects.length]}</span>`;
  feed.prepend(row);
  while (feed.children.length > 4) feed.lastElementChild.remove();
});

/* 5. 风险升级：L2 → L3，颜色直接切换，不做渐变闪烁 */
const riskChip = $("#risk");
$("#escalate").addEventListener("click", () => {
  const toL3 = riskChip.classList.contains("risk-2");
  riskChip.classList.toggle("risk-2", !toL3);
  riskChip.classList.toggle("risk-3", toL3);
  riskChip.innerHTML = `<i class="dot"></i>${toL3 ? "L3 临界" : "L2 注意"}`;
  if (toL3 && !reduce) {
    riskChip.classList.remove("flash");
    void riskChip.offsetWidth;
    riskChip.classList.add("flash");
  }
});

/* 6. 折线绘制：路径描边一次性画出，数据点随后 stagger 出现 */
const chart = $("#chart");
$("#draw").addEventListener("click", () => {
  chart.classList.remove("play");
  void chart.getBoundingClientRect();
  chart.classList.add("play");
  $$("circle", chart).forEach((c, i) => { c.style.animationDelay = `${560 + i * 40}ms`; });
});

/* 7. Toast */
const host = $("#toast-host");
$("#toast").addEventListener("click", () => {
  const t = document.createElement("div");
  t.className = "toast";
  t.innerHTML = `<span style="color:var(--ok)">●</span>事件 EVT-1042 已确认`;
  host.appendChild(t);
  setTimeout(() => { t.classList.add("gone"); setTimeout(() => t.remove(), 200); }, 2400);
});
