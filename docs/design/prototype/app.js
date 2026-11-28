/* CampusMotion Console prototype — vector stage, themes, charts.
   No external deps, no network. */

(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
  const params = new URLSearchParams(location.search);
  const STATIC = params.get("static") === "1";
  const root = document.documentElement;

  /* ---------------- theme ---------------- */

  const MOON = '<path d="M20 14.5A8.5 8.5 0 0 1 9.5 4a8.5 8.5 0 1 0 10.5 10.5Z"/>';
  const SUN = '<circle cx="12" cy="12" r="4.5"/><path d="M12 2v2.5M12 19.5V22M2 12h2.5M19.5 12H22M5 5l1.8 1.8M17.2 17.2 19 19M19 5l-1.8 1.8M6.8 17.2 5 19"/>';

  function setTheme(theme, persist = true) {
    root.dataset.theme = theme;
    const icon = $("#theme-icon");
    if (icon) icon.innerHTML = theme === "dark" ? MOON : SUN;
    if (persist) {
      try { localStorage.setItem("cm-theme", theme); } catch (_) {}
    }
    if (window.__redrawAll) window.__redrawAll();
  }

  const savedTheme = (() => {
    try { return localStorage.getItem("cm-theme"); } catch (_) { return null; }
  })();
  setTheme(params.get("theme") || savedTheme || "dark", false);

  const toggleTheme = () => setTheme(root.dataset.theme === "dark" ? "light" : "dark");
  ["#theme-toggle", "#theme-toggle-top"].forEach((sel) => {
    const el = $(sel);
    if (el) el.addEventListener("click", toggleTheme);
  });

  /* ---------------- navigation ---------------- */

  const titles = {
    live: "实时主控",
    events: "事件复盘",
    tracks: "轨迹档案",
    calib: "标定工作室",
    analysis: "实验中心",
    observatory: "系统观测",
  };

  $$(".rail-item[data-screen]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const name = btn.dataset.screen;
      $$(".rail-item[data-screen]").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("is-active", active);
        if (active) b.setAttribute("aria-current", "page");
        else b.removeAttribute("aria-current");
      });
      $$(".screen").forEach((s) => (s.hidden = s.dataset.screen !== name));
      document.title = `CampusMotion Console · ${titles[name] || ""}`;
      if (name === "events") drawEventCharts();
      if (name === "events" || name === "observatory") requestAnimationFrame(drawEventPlan);
    });
  });

  const initialScreen = params.get("screen");
  if (initialScreen && titles[initialScreen] && initialScreen !== "live") {
    const btn = $(`.rail-item[data-screen="${initialScreen}"]`);
    if (btn) btn.click();
  }

  /* ---------------- clock + frame counter ---------------- */

  const clock = $("#clock");
  const frameNo = $("#frame-no");
  const frameTs = $("#frame-ts");
  const t0 = Date.now();
  let frame = 1284;

  function tickClock() {
    const d = new Date(Date.now());
    const pad = (n) => String(n).padStart(2, "0");
    if (clock) clock.textContent = `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
  }
  tickClock();
  setInterval(tickClock, 1000);

  if (!STATIC) {
    setInterval(() => {
      frame += 8;
      if (frameNo) frameNo.textContent = String(frame).padStart(6, "0");
      if (frameTs) {
        const d = new Date();
        frameTs.textContent = `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}:${String(d.getSeconds()).padStart(2, "0")}.${String(d.getMilliseconds()).padStart(3, "0")}`;
      }
    }, 250);
  }

  /* ---------------- segmented controls ---------------- */

  $$(".seg").forEach((seg) => {
    seg.addEventListener("click", (e) => {
      const btn = e.target.closest("button");
      if (!btn) return;
      $$("button", seg).forEach((b) => {
        b.classList.toggle("is-active", b === btn);
        b.setAttribute("aria-selected", b === btn ? "true" : "false");
      });
    });
  });

  $$("table.grid tbody tr").forEach((tr) => {
    tr.addEventListener("click", () => {
      $$("table.grid tbody tr").forEach((row) => row.classList.toggle("is-selected", row === tr));
    });
  });

  /* ---------------- stage ---------------- */

  const stage = $("#stage-canvas");
  const sctx = stage ? stage.getContext("2d") : null;
  let SW = 0;
  let SH = 0;

  const css = (name) =>
    getComputedStyle(root).getPropertyValue(name).trim();

  function palette() {
    return {
      stage: css("--stage"),
      road: css("--road"),
      walk: css("--walk"),
      ink: css("--stage-ink"),
      grid: css("--stage-grid"),
      accent: css("--accent"),
      r1: css("--r1"),
      r2: css("--r2"),
      r3: css("--r3"),
      r0: css("--r0"),
      hair: css("--hairline"),
      hairStrong: css("--hairline-strong"),
      surface: css("--surface"),
      ink3: css("--ink-3"),
      c1: css("--c1"),
      c2: css("--c2"),
      c3: css("--c3"),
    };
  }

  /* ---------------- plan-view stage ---------------- */

  const VIEW_W = 26.5;      // metres visible across the stage
  const ROAD_HALF = 3.0;    // 6.0 m carriageway
  const WALK = 1.25;        // sidewalk
  const ZEBRA = [5.2, 8.0];
  const CROSS_X = 6.6;

  const ENTITIES = [
    {
      id: "V-021", kind: "veh", risk: 3, len: 4.4, wid: 1.9, yaw: 0, kmh: 12.2,
      at: (t) => ({ x: 1.15 + 0.05 * Math.sin(t * 0.6), lat: 1.5 }),
    },
    {
      id: "P-088", kind: "ped", risk: 3, len: 0.5, wid: 0.5, yaw: -Math.PI / 2, kmh: 4.7,
      at: (t) => ({ x: CROSS_X + 0.02 * Math.sin(t * 0.4), lat: 0.55 + 0.16 * Math.sin(t * 0.5) }),
    },
    {
      id: "V-034", kind: "veh", risk: 2, len: 4.4, wid: 1.9, yaw: 0, kmh: 22.1,
      at: (t) => ({ x: 9.95 + 0.10 * Math.sin(t * 0.35), lat: -1.5 }),
    },
    {
      id: "V-012", kind: "veh", risk: 0, len: 4.4, wid: 1.9, yaw: 0, kmh: 18.4,
      at: (t) => ({ x: -8.2 + 0.12 * Math.sin(t * 0.3 + 1), lat: -1.5 }),
    },
    {
      id: "B-002", kind: "bike", risk: 0, len: 1.7, wid: 0.65, yaw: 0, kmh: 14.2,
      at: (t) => ({ x: -11.4 + 0.1 * Math.sin(t * 0.28), lat: 2.58 }),
    },
    {
      id: "P-091", kind: "ped", risk: 2, len: 0.5, wid: 0.5, yaw: Math.PI, kmh: 2.9,
      at: (t) => ({ x: 11.4 - 0.12 * Math.sin(t * 0.33), lat: 3.62 }),
    },
  ];

  function setupCanvas(canvas, w, h) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.max(1, Math.round(w * dpr));
    canvas.height = Math.max(1, Math.round(h * dpr));
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return ctx;
  }

  function drawStage(time) {
    if (!sctx) return;
    const rect = stage.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return;
    if (Math.abs(rect.width - SW) > 0.5 || Math.abs(rect.height - SH) > 0.5) {
      SW = rect.width;
      SH = rect.height;
      setupCanvas(stage, SW, SH);
    }
    const ctx = stage.getContext("2d");
    const P = palette();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, SW, SH);

    const w = SW;
    const h = SH;
    const s = w / VIEW_W;
    const cx = w / 2;
    const cy = h * 0.47;
    const X = (x) => cx + x * s;
    const Y = (lat) => cy + lat * s;
    const t = time;
    const mono = (px) => `${px}px "IBM Plex Mono", Consolas, monospace`;

    ctx.fillStyle = P.stage;
    ctx.fillRect(0, 0, w, h);

    /* ---- surfaces ---- */
    ctx.save();
    ctx.fillStyle = P.walk;
    ctx.fillRect(0, Y(-ROAD_HALF - WALK), w, WALK * s);
    ctx.fillRect(0, Y(ROAD_HALF), w, WALK * s);
    ctx.fillStyle = P.road;
    ctx.fillRect(0, Y(-ROAD_HALF), w, ROAD_HALF * 2 * s);
    ctx.restore();

    /* ---- grid ---- */
    const gx0 = Math.ceil(-cx / s);
    const gx1 = Math.floor((w - cx) / s);
    ctx.save();
    ctx.strokeStyle = P.grid;
    ctx.lineWidth = 1;
    for (let x = gx0; x <= gx1; x++) {
      const gx = Math.round(X(x)) + 0.5;
      ctx.globalAlpha = x % 5 === 0 ? 0.9 : 0.38;
      ctx.beginPath();
      ctx.moveTo(gx, 0);
      ctx.lineTo(gx, h);
      ctx.stroke();
    }
    for (let lat = -9; lat <= 9; lat++) {
      const gy = Math.round(Y(lat)) + 0.5;
      if (gy < 0 || gy > h) continue;
      ctx.globalAlpha = lat % 5 === 0 ? 0.9 : 0.38;
      ctx.beginPath();
      ctx.moveTo(0, gy);
      ctx.lineTo(w, gy);
      ctx.stroke();
    }
    ctx.restore();

    /* ---- kerbs, paving joints ---- */
    ctx.save();
    ctx.strokeStyle = P.ink;
    ctx.lineWidth = 1;
    ctx.globalAlpha = 0.42;
    [-ROAD_HALF, ROAD_HALF].forEach((lat) => {
      ctx.beginPath();
      ctx.moveTo(0, Math.round(Y(lat)) + 0.5);
      ctx.lineTo(w, Math.round(Y(lat)) + 0.5);
      ctx.stroke();
    });
    ctx.globalAlpha = 0.2;
    [-(ROAD_HALF + WALK), ROAD_HALF + WALK].forEach((lat) => {
      ctx.beginPath();
      ctx.moveTo(0, Math.round(Y(lat)) + 0.5);
      ctx.lineTo(w, Math.round(Y(lat)) + 0.5);
      ctx.stroke();
    });
    ctx.globalAlpha = 0.12;
    for (let x = gx0; x <= gx1; x++) {
      const gx = Math.round(X(x)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(gx, Y(-ROAD_HALF - WALK));
      ctx.lineTo(gx, Y(-ROAD_HALF));
      ctx.moveTo(gx, Y(ROAD_HALF));
      ctx.lineTo(gx, Y(ROAD_HALF + WALK));
      ctx.stroke();
    }
    ctx.restore();

    /* ---- lane paint ---- */
    ctx.save();
    ctx.strokeStyle = P.ink;
    ctx.fillStyle = P.ink;
    ctx.lineWidth = 1;
    /* centre line */
    ctx.globalAlpha = 0.3;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([1.5 * s, 1.5 * s]);
    ctx.beginPath();
    ctx.moveTo(0, Y(0) + 0.5);
    ctx.lineTo(w, Y(0) + 0.5);
    ctx.stroke();
    ctx.setLineDash([]);
    /* direction arrows */
    ctx.globalAlpha = 0.24;
    ctx.lineWidth = 1.2;
    const arrow = (x, lat, dir) => {
      const y = Y(lat);
      const a = X(x);
      const b = X(x + dir * 1.5);
      const tip = X(x + dir * 2.05);
      ctx.beginPath();
      ctx.moveTo(a, y);
      ctx.lineTo(b, y);
      ctx.moveTo(tip, y);
      ctx.lineTo(b, y - 0.34 * s);
      ctx.moveTo(tip, y);
      ctx.lineTo(b, y + 0.34 * s);
      ctx.stroke();
    };
    arrow(-12.2, 1.5, 1);
    arrow(-3.2, 1.5, 1);
    arrow(11.2, 1.5, 1);
    arrow(-9.4, -1.5, -1);
    /* bike lane boundary */
    ctx.globalAlpha = 0.2;
    ctx.setLineDash([1.1 * s, 1.1 * s]);
    ctx.beginPath();
    ctx.moveTo(0, Y(2.2) + 0.5);
    ctx.lineTo(X(ZEBRA[0] - 0.9), Y(2.2) + 0.5);
    ctx.moveTo(X(ZEBRA[1] + 0.9), Y(2.2) + 0.5);
    ctx.lineTo(w, Y(2.2) + 0.5);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.restore();

    /* ---- zebra ---- */
    ctx.save();
    ctx.fillStyle = P.ink;
    for (let lat = -ROAD_HALF + 0.18; lat < ROAD_HALF - 0.2; lat += 0.92) {
      ctx.globalAlpha = 0.18;
      ctx.fillRect(X(ZEBRA[0]), Y(lat), (ZEBRA[1] - ZEBRA[0]) * s, 0.46 * s);
    }
    ctx.restore();

    /* stop line */
    ctx.save();
    ctx.fillStyle = P.ink;
    ctx.globalAlpha = 0.26;
    ctx.fillRect(X(ZEBRA[0] - 0.72), Y(-ROAD_HALF), 0.2 * s, ROAD_HALF * 2 * s);
    ctx.restore();

    /* crossing path of the vulnerable user */
    ctx.save();
    ctx.strokeStyle = P.ink;
    ctx.globalAlpha = 0.22;
    ctx.setLineDash([3, 5]);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(X(CROSS_X), Y(-ROAD_HALF - WALK));
    ctx.lineTo(X(CROSS_X), Y(ROAD_HALF + WALK));
    ctx.stroke();
    ctx.restore();

    /* ---- street trees ---- */
    ctx.save();
    [3.9].forEach((lat) => {
      for (let x = -12.2; x <= 13.4; x += 2.8) {
        if (x > 4.1 && x < 9.3) continue;
        if (lat > 0 && x > 10.2 && x < 12.6) continue;
        const px = X(x + (lat > 0 ? 0.85 : 0));
        const py = Y(lat);
        ctx.globalAlpha = 0.045;
        ctx.fillStyle = P.ink;
        ctx.beginPath();
        ctx.arc(px, py, 0.26 * s, 0, Math.PI * 2);
        ctx.fill();
        ctx.globalAlpha = 0.18;
        ctx.strokeStyle = P.ink;
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    });
    ctx.restore();

    /* zone brackets */
    ctx.save();
    ctx.strokeStyle = P.ink;
    ctx.globalAlpha = 0.3;
    ctx.lineWidth = 1;
    const zx0 = X(ZEBRA[0] - 0.9);
    const zx1 = X(ZEBRA[1] + 0.9);
    const zy0 = Y(-ROAD_HALF - 0.55);
    const zy1 = Y(ROAD_HALF + 0.55);
    const bl = 10;
    [
      [zx0, zy0, 1, 1],
      [zx1, zy0, -1, 1],
      [zx0, zy1, 1, -1],
      [zx1, zy1, -1, -1],
    ].forEach(([x, y, sx, sy]) => {
      ctx.beginPath();
      ctx.moveTo(x, y + sy * bl);
      ctx.lineTo(x, y);
      ctx.lineTo(x + sx * bl, y);
      ctx.stroke();
    });
    ctx.globalAlpha = 0.4;
    ctx.fillStyle = P.ink;
    ctx.font = mono(8);
    ctx.fillText("ZONE Z-04 · ZEBRA 6.0 M", zx0, zy0 - 7);
    ctx.restore();

    /* ---- background traffic (L0, not annotated) ---- */
    const BG = [
      { x: -11.6, lat: 1.5, len: 4.2, wid: 1.8 },
      { x: 14.6, lat: 1.5, len: 4.2, wid: 1.85 },
      { x: -5.1, lat: -1.5, len: 4.4, wid: 1.9 },
      { x: 3.1, lat: -1.5, len: 4.3, wid: 1.85 },
    ];
    ctx.save();
    ctx.strokeStyle = P.ink;
    ctx.lineWidth = 1;
    BG.forEach((b) => {
      const L = b.len * s;
      const W = b.wid * s;
      const px = X(b.x);
      const py = Y(b.lat);
      const rr = Math.min(0.3 * s, W * 0.2);
      ctx.globalAlpha = 0.26;
      ctx.beginPath();
      ctx.moveTo(px - L / 2 + rr, py - W / 2);
      ctx.lineTo(px + L / 2 - rr, py - W / 2);
      ctx.quadraticCurveTo(px + L / 2, py - W / 2, px + L / 2, py - W / 2 + rr);
      ctx.lineTo(px + L / 2, py + W / 2 - rr);
      ctx.quadraticCurveTo(px + L / 2, py + W / 2, px + L / 2 - rr, py + W / 2);
      ctx.lineTo(px - L / 2 + rr, py + W / 2);
      ctx.quadraticCurveTo(px - L / 2, py + W / 2, px - L / 2, py + W / 2 - rr);
      ctx.lineTo(px - L / 2, py - W / 2 + rr);
      ctx.quadraticCurveTo(px - L / 2, py - W / 2, px - L / 2 + rr, py - W / 2);
      ctx.closePath();
      ctx.stroke();
      ctx.globalAlpha = 0.12;
      ctx.strokeRect(px - L * 0.2, py - W * 0.33, L * 0.4, W * 0.66);
    });
    ctx.restore();

    /* ---- swept path of the critical vehicle ---- */
    const vcar = ENTITIES[0];
    const pv = vcar.at(t);
    const vspeed = vcar.kmh / 3.6;
    const front = pv.x + vcar.len / 2;
    const sweep = vspeed * 1.4;
    const sTop = Y(pv.lat - vcar.wid / 2);
    const sBot = Y(pv.lat + vcar.wid / 2);
    const sX0 = X(front);
    const sX1 = X(front + sweep);
    ctx.save();
    ctx.fillStyle = P.r3;
    ctx.globalAlpha = 0.045;
    ctx.fillRect(sX0 + 3, sTop, sX1 - sX0 - 3, sBot - sTop);
    ctx.globalAlpha = 0.34;
    ctx.strokeStyle = P.r3;
    ctx.setLineDash([6, 4]);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(sX0 + 3, sTop + 0.5);
    ctx.lineTo(sX1, sTop + 0.5);
    ctx.moveTo(sX0 + 3, sBot - 0.5);
    ctx.lineTo(sX1, sBot - 0.5);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.globalAlpha = 0.75;
    ctx.beginPath();
    ctx.moveTo(sX1 - 0.5, sTop);
    ctx.lineTo(sX1 - 0.5, sBot);
    ctx.stroke();
    ctx.restore();

    /* ---- trails ---- */
    ctx.save();
    ctx.lineCap = "round";
    ENTITIES.forEach((e) => {
      const v = e.kmh / 3.6;
      const color = e.risk === 3 ? P.r3 : e.risk === 2 ? P.r2 : P.ink;
      const span = e.kind === "veh" ? 1.8 : 2.2;
      const N = e.kind === "veh" ? 22 : 10;
      let prev = null;
      for (let i = N; i >= 0; i--) {
        const tt = t - (i / N) * span;
        const p = e.at(tt);
        const px = X(p.x);
        const py = Y(p.lat);
        if (e.kind === "ped") {
          ctx.globalAlpha = 0.08 + (1 - i / N) * (e.risk ? 0.55 : 0.28);
          ctx.fillStyle = color;
          ctx.fillRect(px - 1, py - 1, 2, 2);
        } else if (prev) {
          ctx.globalAlpha = 0.05 + (1 - i / N) * (e.risk === 3 ? 0.6 : 0.34);
          ctx.strokeStyle = color;
          ctx.lineWidth = e.kind === "bike" ? 1 : 1.5;
          ctx.beginPath();
          ctx.moveTo(prev[0], prev[1]);
          ctx.lineTo(px, py);
          ctx.stroke();
        }
        prev = [px, py];
      }
    });
    ctx.restore();

    /* ---- predictions ---- */
    ENTITIES.forEach((e) => {
      if (e.risk === 0) return;
      const v = e.kmh / 3.6;
      const p = e.at(t);
      const ahead = e.risk === 3 ? (e.kind === "ped" ? 1.6 : 1.4) : 1.2;
      const d = e.kind === "veh" ? v * ahead : Math.min(1.8, v * ahead + 0.5);
      const dx = Math.cos(e.yaw) * d;
      const dy = Math.sin(e.yaw) * d;
      const color = e.risk === 3 ? P.r3 : P.r2;
      ctx.save();
      ctx.strokeStyle = color;
      ctx.globalAlpha = 0.42;
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(X(p.x), Y(p.lat));
      ctx.lineTo(X(p.x + dx), Y(p.lat + dy));
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.globalAlpha = 0.7;
      const nx = X(p.x + dx);
      const ny = Y(p.lat + dy);
      const ang = Math.atan2(dy, dx);
      ctx.beginPath();
      ctx.moveTo(nx, ny);
      ctx.lineTo(nx - 5 * Math.cos(ang - 0.5), ny - 5 * Math.sin(ang - 0.5));
      ctx.moveTo(nx, ny);
      ctx.lineTo(nx - 5 * Math.cos(ang + 0.5), ny - 5 * Math.sin(ang + 0.5));
      ctx.stroke();
      ctx.restore();
    });

    /* ---- conflict marker ---- */
    const confX = X(CROSS_X);
    const confY = Y(pv.lat);
    ctx.save();
    ctx.strokeStyle = P.r3;
    ctx.fillStyle = P.r3;
    ctx.globalAlpha = 0.9;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(confX - 7, confY);
    ctx.lineTo(confX + 7, confY);
    ctx.moveTo(confX, confY - 7);
    ctx.lineTo(confX, confY + 7);
    ctx.stroke();
    ctx.globalAlpha = 0.3;
    ctx.beginPath();
    ctx.arc(confX, confY, 12, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();

    /* ---- entities ---- */
    const order = [...ENTITIES].sort((a, b) => b.kmh - a.kmh);
    order.forEach((e) => {
      const p = e.at(t);
      const px = X(p.x);
      const py = Y(p.lat);
      const riskColor = e.risk === 3 ? P.r3 : e.risk === 2 ? P.r2 : P.ink;

      ctx.save();
      ctx.translate(px, py);
      ctx.rotate(e.yaw);

      if (e.kind === "ped") {
        const r = Math.max(4, 0.22 * s);
        ctx.globalAlpha = 0.9;
        ctx.strokeStyle = riskColor;
        ctx.fillStyle = P.stage;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.arc(0, 0, r, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = riskColor;
        ctx.beginPath();
        ctx.arc(0, 0, 1.3, 0, Math.PI * 2);
        ctx.fill();
        // direction notch
        ctx.globalAlpha = 0.8;
        ctx.beginPath();
        ctx.moveTo(r + 1, 0);
        ctx.lineTo(r + 6, 0);
        ctx.stroke();
      } else {
        const L = e.len * s;
        const W = e.wid * s;
        const rr = Math.min(0.3 * s, W * 0.2);
        const body = () => {
          ctx.beginPath();
          ctx.moveTo(-L / 2 + rr, -W / 2);
          ctx.lineTo(L / 2 - rr, -W / 2);
          ctx.quadraticCurveTo(L / 2, -W / 2, L / 2, -W / 2 + rr);
          ctx.lineTo(L / 2, W / 2 - rr);
          ctx.quadraticCurveTo(L / 2, W / 2, L / 2 - rr, W / 2);
          ctx.lineTo(-L / 2 + rr, W / 2);
          ctx.quadraticCurveTo(-L / 2, W / 2, -L / 2, W / 2 - rr);
          ctx.lineTo(-L / 2, -W / 2 + rr);
          ctx.quadraticCurveTo(-L / 2, -W / 2, -L / 2 + rr, -W / 2);
          ctx.closePath();
        };
        if (e.risk >= 2) {
          ctx.globalAlpha = 0.07;
          ctx.fillStyle = riskColor;
          body();
          ctx.fill();
        }
        ctx.globalAlpha = e.risk >= 2 ? 0.95 : 0.45;
        ctx.strokeStyle = riskColor;
        ctx.lineWidth = e.risk === 3 ? 1.4 : 1;
        body();
        ctx.stroke();

        if (e.kind === "veh") {
          /* cabin */
          const cl = L * 0.42;
          const cw = W * 0.66;
          ctx.globalAlpha = e.risk >= 2 ? 0.42 : 0.22;
          ctx.strokeRect(-cl / 2 + L * 0.02, -cw / 2, cl, cw);
          /* windscreen + rear glass */
          ctx.globalAlpha = e.risk >= 2 ? 0.6 : 0.28;
          ctx.beginPath();
          ctx.moveTo(L * 0.24, -cw / 2);
          ctx.lineTo(L * 0.31, -W * 0.3);
          ctx.moveTo(L * 0.24, cw / 2);
          ctx.lineTo(L * 0.31, W * 0.3);
          ctx.moveTo(-L * 0.2, -cw / 2);
          ctx.lineTo(-L * 0.27, -W * 0.3);
          ctx.moveTo(-L * 0.2, cw / 2);
          ctx.lineTo(-L * 0.27, W * 0.3);
          ctx.stroke();
          /* headlamps */
          ctx.globalAlpha = e.risk === 3 ? 0.9 : 0.3;
          ctx.beginPath();
          ctx.moveTo(L / 2 - 2, -W * 0.34);
          ctx.lineTo(L / 2 - 2, -W * 0.16);
          ctx.moveTo(L / 2 - 2, W * 0.16);
          ctx.lineTo(L / 2 - 2, W * 0.34);
          ctx.stroke();
        }

        // corner ticks
        if (e.risk === 3) {
          ctx.globalAlpha = 1;
          const k = 6;
          [
            [-L / 2, -W / 2, -1, -1],
            [L / 2, -W / 2, 1, -1],
            [-L / 2, W / 2, -1, 1],
            [L / 2, W / 2, 1, 1],
          ].forEach(([x, y, dx, dy]) => {
            ctx.beginPath();
            ctx.moveTo(x + dx * k, y);
            ctx.lineTo(x, y);
            ctx.lineTo(x, y + dy * k);
            ctx.stroke();
          });
        }
      }
      ctx.restore();

      // velocity tick
      const v = e.kmh / 3.6;
      const tipX = p.x + Math.cos(e.yaw) * (e.len / 2 + 0.35 + v * 0.16);
      const tipY = p.lat + Math.sin(e.yaw) * (e.len / 2 + 0.35 + v * 0.16);
      ctx.save();
      ctx.strokeStyle = riskColor;
      ctx.globalAlpha = e.risk >= 2 ? 0.75 : 0.3;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(
        px + Math.cos(e.yaw) * (e.len / 2 + 0.12) * s,
        py + Math.sin(e.yaw) * (e.len / 2 + 0.12) * s
      );
      ctx.lineTo(X(tipX), Y(tipY));
      ctx.stroke();
      ctx.restore();
    });

    /* ---- labels for targets of interest ---- */
    function chip(text, x, y, color, align = "left") {
      ctx.save();
      ctx.font = mono(9);
      const tw = ctx.measureText(text).width;
      const cw = tw + 14;
      const ch = 16;
      let sx = align === "center" ? x - cw / 2 : align === "right" ? x - cw : x;
      sx = Math.max(6, Math.min(w - cw - 6, sx));
      const sy = Math.max(6, Math.min(h - ch - 6, y - ch / 2));
      ctx.globalAlpha = 0.97;
      ctx.fillStyle = P.stage;
      ctx.fillRect(sx, sy, cw, ch);
      ctx.globalAlpha = 0.9;
      ctx.strokeStyle = color;
      ctx.lineWidth = 1;
      ctx.strokeRect(sx + 0.5, sy + 0.5, cw - 1, ch - 1);
      ctx.globalAlpha = 1;
      ctx.fillStyle = color;
      ctx.fillRect(sx + 1, sy + 1, 2, ch - 2);
      ctx.fillStyle = color;
      ctx.font = mono(9);
      ctx.fillText(text, sx + 7, sy + 11);
      ctx.restore();
      return { x: sx, y: sy, w: cw, h: ch };
    }

    const vcarLabel = chip(
      "V-021 · L3  12.2",
      X(pv.x),
      Y(pv.lat + vcar.wid / 2 + 0.36),
      P.r3,
      "center"
    );
    /* leader: label to vehicle box */
    ctx.save();
    ctx.strokeStyle = P.r3;
    ctx.globalAlpha = 0.45;
    ctx.beginPath();
    ctx.moveTo(X(pv.x), vcarLabel.y);
    ctx.lineTo(X(pv.x), Y(pv.lat + vcar.wid / 2) + 2);
    ctx.stroke();
    ctx.restore();

    const ped = ENTITIES[1];
    const pp = ped.at(t);
    chip("P-088 · L3  4.7", X(pp.x) + Math.max(24, 1.1 * s), Y(pp.lat), P.r3, "left");

    const ttcChip = chip("TTC 1.4 S", sX1, sTop - 24, P.r3, "center");
    ctx.save();
    ctx.strokeStyle = P.r3;
    ctx.globalAlpha = 0.45;
    ctx.setLineDash([2, 3]);
    ctx.beginPath();
    ctx.moveTo(sX1, ttcChip.y + ttcChip.h);
    ctx.lineTo(sX1, sTop - 2);
    ctx.stroke();
    ctx.restore();

    /* ---- metre ruler ---- */
    ctx.save();
    ctx.strokeStyle = P.ink;
    ctx.fillStyle = P.ink;
    ctx.globalAlpha = 0.24;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h - 5.5);
    ctx.lineTo(w, h - 5.5);
    for (let x = gx0; x <= gx1; x++) {
      const gx = Math.round(X(x)) + 0.5;
      const big = x % 5 === 0;
      ctx.moveTo(gx, h - 5.5);
      ctx.lineTo(gx, h - 5.5 - (big ? 6 : 2.5));
      if (big) {
        ctx.globalAlpha = 0.36;
        ctx.font = mono(8);
        ctx.fillText(`${x}`, gx + 3, h - 16);
        ctx.globalAlpha = 0.24;
      }
    }
    ctx.stroke();
    ctx.restore();

    /* ---- frame corner marks ---- */
    ctx.save();
    ctx.strokeStyle = P.ink;
    ctx.globalAlpha = 0.3;
    ctx.lineWidth = 1;
    const m = 8;
    const l = 10;
    [
      [m, m, 1, 1],
      [w - m, m, -1, 1],
      [m, h - m, 1, -1],
      [w - m, h - m, -1, -1],
    ].forEach(([x, y, dx, dy]) => {
      ctx.beginPath();
      ctx.moveTo(x, y + dy * l);
      ctx.lineTo(x, y);
      ctx.lineTo(x + dx * l, y);
      ctx.stroke();
    });
    ctx.restore();
  }

  /* ---------------- event charts ---------------- */

  const TTC = [4.8, 4.3, 3.95, 3.4, 2.95, 2.6, 2.25, 2.05, 1.78, 1.5, 1.24, 1.02, 0.88, 0.86, 1.35, 1.9, 2.45, 3.1];
  const SPEED = [26.4, 29.1, 32.8, 35.6, 38.2, 40.1, 41.6, 41.2, 39.4, 35.8, 31.2, 26.6, 22.4, 18.9, 15.6, 13.2, 12.1, 11.4];
  const GAP = [24.5, 21.8, 19.2, 16.4, 13.8, 11.2, 9.4, 7.6, 6.1, 4.8, 3.7, 2.8, 2.1, 1.4, 1.2, 1.8, 2.4, 3.0];

  function scaleSeries(values, min, max, x0, y0, w, h) {
    const n = values.length;
    return values.map((v, i) => {
      const x = x0 + (i / (n - 1)) * w;
      const y = y0 + h - ((v - min) / (max - min)) * h;
      return [x, y];
    });
  }

  function pathFrom(points) {
    return points.map((p, i) => `${i === 0 ? "M" : "L"}${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(" ");
  }

  function drawEventCharts() {
    const ttc = $("#chart-ttc");
    const spd = $("#chart-speed");
    if (!ttc || !spd) return;

    const W = 520, H = 148;
    const L = 36, R = 40, T = 16, B = 24;
    const cw = W - L - R, ch = H - T - B;

    {
      const pts = scaleSeries(TTC, 0, 6, L, T, cw, ch);
      const grid = [];
      [0, 1.5, 3, 4.5, 6].forEach((v) => {
        const y = T + ch - (v / 6) * ch;
        grid.push(`<line x1="${L}" y1="${y.toFixed(1)}" x2="${W - R}" y2="${y.toFixed(1)}" stroke="var(--hairline)" stroke-width="1" stroke-dasharray="2 4"/>`);
        grid.push(`<text x="${L - 6}" y="${(y + 3).toFixed(1)}" text-anchor="end" font-family="IBM Plex Mono, monospace" font-size="8" fill="var(--ink-3)">${v.toFixed(1)}</text>`);
      });
      const area = `${pathFrom(pts)} L${pts[pts.length - 1][0].toFixed(1)} ${T + ch} L${pts[0][0].toFixed(1)} ${T + ch} Z`;
      const cx = L + (cw / (TTC.length - 1)) * 13;
      const cy = T + ch - (0.86 / 6) * ch;
      ttc.innerHTML = `
        ${grid.join("")}
        <path d="${area}" fill="var(--r3)" opacity="0.06"/>
        <line x1="${L}" y1="${(T + ch - (1.8 / 6) * ch).toFixed(1)}" x2="${W - R}" y2="${(T + ch - (1.8 / 6) * ch).toFixed(1)}" stroke="var(--r3)" stroke-width="1" stroke-dasharray="4 3" opacity="0.8"/>
        <text x="${W - R + 4}" y="${(T + ch - (1.8 / 6) * ch + 3).toFixed(1)}" font-family="IBM Plex Mono, monospace" font-size="8" fill="var(--r3)">1.8</text>
        <path d="${pathFrom(pts)}" fill="none" stroke="var(--r3)" stroke-width="1.5" stroke-linejoin="round"/>
        <rect x="${(cx - 2.5).toFixed(1)}" y="${(cy - 2.5).toFixed(1)}" width="5" height="5" fill="var(--surface)" stroke="var(--r3)" stroke-width="1.5"/>
        <text x="${(cx + 8).toFixed(1)}" y="${(cy - 6).toFixed(1)}" font-family="IBM Plex Mono, monospace" font-size="8" fill="var(--r3)">MIN 0.86</text>
        ${[0, 3, 6, 9, 12, 15].map((s) => {
          const x = L + (s / (TTC.length - 1)) * cw;
          return `<text x="${x.toFixed(1)}" y="${H - 8}" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="8" fill="var(--ink-3)">${s}s</text>`;
        }).join("")}
        <line x1="${L}" y1="${T + ch + 0.5}" x2="${W - R}" y2="${T + ch + 0.5}" stroke="var(--hairline-strong)" stroke-width="1"/>
      `;
    }

    {
      const sp = scaleSeries(SPEED, 0, 45, L, T, cw, ch);
      const gp = scaleSeries(GAP, 0, 26, L, T, cw, ch);
      const grid = [];
      [0, 15, 30, 45].forEach((v) => {
        const y = T + ch - (v / 45) * ch;
        grid.push(`<line x1="${L}" y1="${y.toFixed(1)}" x2="${W - R}" y2="${y.toFixed(1)}" stroke="var(--hairline)" stroke-width="1" stroke-dasharray="2 4"/>`);
        grid.push(`<text x="${L - 6}" y="${(y + 3).toFixed(1)}" text-anchor="end" font-family="IBM Plex Mono, monospace" font-size="8" fill="var(--ink-3)">${v}</text>`);
      });
      [0, 13, 26].forEach((v) => {
        const y = T + ch - (v / 26) * ch;
        grid.push(`<text x="${W - R + 6}" y="${(y + 3).toFixed(1)}" font-family="IBM Plex Mono, monospace" font-size="8" fill="var(--c2)">${v}</text>`);
      });
      const speedArea = `${pathFrom(sp)} L${sp[sp.length - 1][0].toFixed(1)} ${T + ch} L${sp[0][0].toFixed(1)} ${T + ch} Z`;
      spd.innerHTML = `
        ${grid.join("")}
        <path d="${speedArea}" fill="var(--c1)" opacity="0.06"/>
        <line x1="${L}" y1="${(T + ch - (30 / 45) * ch).toFixed(1)}" x2="${W - R}" y2="${(T + ch - (30 / 45) * ch).toFixed(1)}" stroke="var(--r1)" stroke-width="1" stroke-dasharray="4 3" opacity="0.55"/>
        <path d="${pathFrom(sp)}" fill="none" stroke="var(--c1)" stroke-width="1.5"/>
        <path d="${pathFrom(gp)}" fill="none" stroke="var(--c2)" stroke-width="1.2" stroke-dasharray="4 2"/>
        ${[0, 3, 6, 9, 12, 15].map((s) => {
          const x = L + (s / (SPEED.length - 1)) * cw;
          return `<text x="${x.toFixed(1)}" y="${H - 8}" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="8" fill="var(--ink-3)">${s}s</text>`;
        }).join("")}
        <line x1="${L}" y1="${T + ch + 0.5}" x2="${W - R}" y2="${T + ch + 0.5}" stroke="var(--hairline-strong)" stroke-width="1"/>
      `;
    }
  }

  /* ---------------- event plan reconstruction ---------------- */

  const planCanvas = $("#plan-canvas");

  function drawEventPlan() {
    if (!planCanvas) return;
    const rect = planCanvas.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return;
    const ctx = setupCanvas(planCanvas, rect.width, rect.height);
    const P = palette();
    const w = rect.width;
    const h = rect.height;
    const mono = (px) => `${px}px "IBM Plex Mono", Consolas, monospace`;

    ctx.fillStyle = P.surface;
    ctx.fillRect(0, 0, w, h);

    /* ---------------- left: plan ---------------- */
    const s = Math.min((w * 0.48 - 56) / 9.4, (h - 56) / 6.4);
    const planW = 9.4 * s;
    const planH = 6.2 * s;
    const px0 = 26;
    const py0 = (h - planH) / 2 + 4;
    const X = (m) => px0 + m * s;
    const Y = (lat) => py0 + (lat + 3.1) * s;

    ctx.save();
    ctx.beginPath();
    ctx.rect(px0 - 1, py0 - 1, planW + 2, planH + 2);
    ctx.fillStyle = P.stage;
    ctx.fillRect(px0 - 1, py0 - 1, planW + 2, planH + 2);
    ctx.clip();

    /* surfaces */
    ctx.fillStyle = P.walk;
    ctx.fillRect(X(0), Y(-4.35), planW, 1.25 * s);
    ctx.fillRect(X(0), Y(3.1), planW, 1.25 * s);
    ctx.fillStyle = P.road;
    ctx.fillRect(X(0), Y(-3.1), planW, 6.2 * s);

    /* 1 m grid */
    ctx.strokeStyle = P.grid;
    ctx.lineWidth = 1;
    for (let m = 0; m <= 9.4; m++) {
      const gx = Math.round(X(m)) + 0.5;
      ctx.globalAlpha = m % 5 === 0 ? 0.85 : 0.35;
      ctx.beginPath();
      ctx.moveTo(gx, Y(-3.1));
      ctx.lineTo(gx, Y(3.1));
      ctx.stroke();
    }
    for (let lat = -3; lat <= 4; lat++) {
      const gy = Math.round(Y(lat)) + 0.5;
      ctx.globalAlpha = lat === 0 ? 0.7 : 0.3;
      ctx.beginPath();
      ctx.moveTo(X(0), gy);
      ctx.lineTo(X(9.4), gy);
      ctx.stroke();
    }
    ctx.globalAlpha = 1;

    /* kerbs + centre line */
    ctx.strokeStyle = P.ink;
    ctx.globalAlpha = 0.4;
    [-3, 3].forEach((lat) => {
      ctx.beginPath();
      ctx.moveTo(X(0), Y(lat) + 0.5);
      ctx.lineTo(X(9.4), Y(lat) + 0.5);
      ctx.stroke();
    });
    ctx.globalAlpha = 0.24;
    ctx.setLineDash([1.3 * s, 1.3 * s]);
    ctx.beginPath();
    ctx.moveTo(X(0), Y(0) + 0.5);
    ctx.lineTo(X(9.4), Y(0) + 0.5);
    ctx.stroke();
    ctx.setLineDash([]);

    /* zebra + stop line */
    ctx.fillStyle = P.ink;
    for (let lat = -2.9; lat < 2.9; lat += 0.9) {
      ctx.globalAlpha = 0.17;
      ctx.fillRect(X(6.3), Y(lat), 1.5 * s, 0.44 * s);
    }
    ctx.globalAlpha = 0.24;
    ctx.fillRect(X(5.95), Y(-3), 0.14 * s, 6 * s);
    ctx.globalAlpha = 1;

    /* approach path */
    ctx.strokeStyle = P.r3;
    ctx.globalAlpha = 0.8;
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    ctx.moveTo(X(0.1), Y(1.05));
    ctx.lineTo(X(3.4), Y(1.05));
    ctx.quadraticCurveTo(X(5.2), Y(1.05), X(5.98), Y(0.72));
    ctx.lineTo(X(6.35), Y(0.66));
    ctx.stroke();
    ctx.globalAlpha = 0.45;
    [0.9, 2.1, 3.3, 4.5].forEach((m) => {
      ctx.beginPath();
      ctx.moveTo(X(m), Y(1.05) - 3);
      ctx.lineTo(X(m), Y(1.05) + 3);
      ctx.stroke();
    });
    ctx.globalAlpha = 0.55;
    ctx.fillStyle = P.ink;
    ctx.font = mono(8);
    ctx.fillText("APPROACH 41.6 KM/H", X(0.15), Y(1.05) - 10);

    /* pedestrian path */
    ctx.strokeStyle = P.c2;
    ctx.globalAlpha = 0.85;
    ctx.lineWidth = 1.3;
    ctx.setLineDash([3, 4]);
    ctx.beginPath();
    ctx.moveTo(X(6.6), Y(4.2));
    ctx.lineTo(X(6.6), Y(0.66));
    ctx.stroke();
    ctx.setLineDash([]);

    /* vehicle */
    ctx.save();
    ctx.translate(X(3.35), Y(1.02));
    ctx.rotate(-0.035);
    const L = 4.4 * s;
    const W = 1.9 * s;
    const rr = Math.min(0.3 * s, W * 0.2);
    ctx.globalAlpha = 0.07;
    ctx.fillStyle = P.r3;
    ctx.beginPath();
    ctx.moveTo(-L / 2 + rr, -W / 2);
    ctx.lineTo(L / 2 - rr, -W / 2);
    ctx.quadraticCurveTo(L / 2, -W / 2, L / 2, -W / 2 + rr);
    ctx.lineTo(L / 2, W / 2 - rr);
    ctx.quadraticCurveTo(L / 2, W / 2, L / 2 - rr, W / 2);
    ctx.lineTo(-L / 2 + rr, W / 2);
    ctx.quadraticCurveTo(-L / 2, W / 2, -L / 2, W / 2 - rr);
    ctx.lineTo(-L / 2, -W / 2 + rr);
    ctx.quadraticCurveTo(-L / 2, -W / 2, -L / 2 + rr, -W / 2);
    ctx.closePath();
    ctx.fill();
    ctx.globalAlpha = 0.9;
    ctx.strokeStyle = P.r3;
    ctx.lineWidth = 1.2;
    ctx.stroke();
    ctx.globalAlpha = 0.4;
    ctx.strokeRect(-L * 0.18, -W * 0.33, L * 0.4, W * 0.66);
    ctx.globalAlpha = 0.6;
    ctx.fillStyle = P.ink;
    ctx.font = mono(8);
    ctx.fillText("V-021", -L / 2 + 3, -W / 2 - 5);
    ctx.restore();

    /* pedestrian */
    const pedX = X(6.6);
    const pedY = Y(1.35);
    ctx.strokeStyle = P.c2;
    ctx.fillStyle = P.stage;
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    ctx.arc(pedX, pedY, Math.max(4, 0.24 * s), 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = P.c2;
    ctx.beginPath();
    ctx.arc(pedX, pedY, 1.4, 0, Math.PI * 2);
    ctx.fill();


    /* conflict */
    const cpX = X(6.6);
    const cpY = Y(0.6);
    ctx.strokeStyle = P.r3;
    ctx.fillStyle = P.r3;
    ctx.globalAlpha = 0.95;
    ctx.beginPath();
    ctx.moveTo(cpX - 6, cpY);
    ctx.lineTo(cpX + 6, cpY);
    ctx.moveTo(cpX, cpY - 6);
    ctx.lineTo(cpX, cpY + 6);
    ctx.stroke();
    ctx.globalAlpha = 0.35;
    ctx.beginPath();
    ctx.arc(cpX, cpY, 12, 0, Math.PI * 2);
    ctx.stroke();
    ctx.globalAlpha = 0.9;
    ctx.font = mono(8);
    ctx.fillText("CONFLICT", cpX + 14, cpY - 12);
    ctx.globalAlpha = 0.55;
    ctx.fillText("TTC 0.86 S · PET 0.34 S", cpX + 14, cpY + 16);
    ctx.restore();

    /* drawing frame */
    ctx.strokeStyle = P.hairStrong;
    ctx.lineWidth = 1;
    ctx.strokeRect(px0 - 0.5, py0 - 0.5, planW + 1, planH + 1);

    /* plan caption */
    ctx.save();
    ctx.fillStyle = P.ink;
    ctx.globalAlpha = 0.4;
    ctx.font = mono(8);
    ctx.fillText("LOCAL GEOMETRY · 9.4 × 6.2 M", px0, h - 8);
    ctx.restore();

    /* ---------------- right: readouts ---------------- */
    const rx = px0 + planW + 34;
    const rw = w - rx - 20;
    ctx.save();
    ctx.strokeStyle = P.hair;
    ctx.globalAlpha = 1;
    ctx.beginPath();
    ctx.moveTo(rx - 14, 16);
    ctx.lineTo(rx - 14, h - 16);
    ctx.stroke();

    ctx.fillStyle = P.ink;
    ctx.globalAlpha = 0.45;
    ctx.font = mono(8);
    ctx.fillText("GEOMETRY READOUT", rx, 24);

    const items = [
      ["IMPACT ANGLE", "38.2 °"],
      ["LATERAL OFFSET", "0.62 M"],
      ["APPROACH SPEED", "41.6 KM/H"],
      ["PEAK TTC", "0.86 S"],
      ["PET", "0.34 S"],
      ["MIN GAP", "1.20 M"],
    ];
    const cols = 3;
    const colW = Math.min(rw / cols, 230);
    items.forEach(([k, v], i) => {
      const cx2 = rx + (i % cols) * colW;
      const cy2 = 52 + Math.floor(i / cols) * 46;
      ctx.globalAlpha = 0.5;
      ctx.fillStyle = P.ink;
      ctx.font = mono(8);
      ctx.fillText(k, cx2, cy2);
      ctx.globalAlpha = 0.92;
      ctx.font = mono(13);
      ctx.fillText(v, cx2, cy2 + 16);
    });

    /* legend */
    const ly = h - 26;
    ctx.globalAlpha = 0.5;
    ctx.font = mono(8);
    ctx.fillStyle = P.ink;
    ctx.strokeStyle = P.r3;
    ctx.beginPath();
    ctx.moveTo(rx, ly - 3);
    ctx.lineTo(rx + 14, ly - 3);
    ctx.stroke();
    ctx.fillText("VEHICLE PATH", rx + 20, ly);
    ctx.strokeStyle = P.c2;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(rx + 118, ly - 3);
    ctx.lineTo(rx + 132, ly - 3);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillText("VRU PATH", rx + 138, ly);
    ctx.strokeStyle = P.r3;
    ctx.beginPath();
    ctx.moveTo(rx + 206, ly - 3);
    ctx.lineTo(rx + 214, ly - 3);
    ctx.moveTo(rx + 210, ly - 7);
    ctx.lineTo(rx + 210, ly + 1);
    ctx.stroke();
    ctx.fillText("CONFLICT", rx + 220, ly);
    ctx.restore();
  }

  /* ---------------- loop ---------------- */

  let raf = 0;
  const start = performance.now();
  let last = 0;

  function frameLoop(now) {
    const t = (now - start) / 1000;
    if (now - last > 28) {
      drawStage(t);
      last = now;
    }
    raf = requestAnimationFrame(frameLoop);
  }

  window.__redrawAll = () => {
    drawStage(STATIC ? 1.35 : (performance.now() - start) / 1000);
    drawEventCharts();
    drawEventPlan();
  };

  function resize() {
    drawStage(STATIC ? 1.35 : (performance.now() - start) / 1000);
    drawEventCharts();
    drawEventPlan();
  }

  if (stage) {
    const ro = new ResizeObserver(() => {
      SW = 0;
      SH = 0;
      resize();
    });
    ro.observe(stage);
  }

  window.addEventListener("resize", resize);
  drawStage(1.35);
  drawEventCharts();
  drawEventPlan();

  if (!STATIC) {
    raf = requestAnimationFrame(frameLoop);
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) {
        cancelAnimationFrame(raf);
      } else {
        raf = requestAnimationFrame(frameLoop);
      }
    });
  } else {
    const el = $(".live-pill .sq.live");
    if (el) el.style.animation = "none";
  }
})();
