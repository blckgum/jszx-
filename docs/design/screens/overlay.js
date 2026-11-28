// 视频叠加层：在 960×540 的视频坐标系里画轨迹、预测、走廊与冲突标记
(() => {
  const canvas = document.getElementById("ov");
  const ctx = canvas.getContext("2d");
  const VW = 960, VH = 540;

  const C = {
    r3: "#F0615A",
    r2: "#E8933B",
    ink: "#ECEFEA",
    muted: "rgba(236,239,234,.55)",
    dim: "rgba(236,239,234,.24)",
  };

  // 目标（视频像素坐标）
  const car = { id: "V-021", box: [602, 163, 138, 118], speed: "22.4" };
  const ped = { id: "P-088", box: [518, 302, 45, 110] };
  const ped2 = { id: "P-091", box: [567, 298, 43, 114] };
  const others = [
    [150, 250, 30, 106],
    [435, 468, 36, 72],
    [322, 178, 26, 58],
    [836, 238, 34, 94],
    [206, 96, 22, 48],
    [706, 96, 20, 46],
    [640, 60, 20, 44],
  ];

  function fit() {
    const r = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(r.width * dpr);
    canvas.height = Math.round(r.height * dpr);
    draw();
  }

  function line(x1, y1, x2, y2, color, w = 1, dash = []) {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = w;
    ctx.setLineDash(dash);
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
    ctx.restore();
  }

  function corners(x, y, w, h, color, len = 12, lw = 1.6, halo = true) {
    const path = () => {
      const p = new Path2D();
      p.moveTo(x, y + len); p.lineTo(x, y); p.lineTo(x + len, y);
      p.moveTo(x + w - len, y); p.lineTo(x + w, y); p.lineTo(x + w, y + len);
      p.moveTo(x + w, y + h - len); p.lineTo(x + w, y + h); p.lineTo(x + w - len, y + h);
      p.moveTo(x + len, y + h); p.lineTo(x, y + h); p.lineTo(x, y + h - len);
      return p;
    };
    const p = path();
    if (halo) {
      ctx.save();
      ctx.strokeStyle = "rgba(0,0,0,.55)";
      ctx.lineWidth = lw + 2.2;
      ctx.stroke(p);
      ctx.restore();
    }
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = lw;
    ctx.stroke(p);
    ctx.restore();
  }

  function cornersLegacy(x, y, w, h, color, len = 12, lw = 1.6) {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = lw;
    ctx.beginPath();
    // 左上
    ctx.moveTo(x, y + len); ctx.lineTo(x, y); ctx.lineTo(x + len, y);
    // 右上
    ctx.moveTo(x + w - len, y); ctx.lineTo(x + w, y); ctx.lineTo(x + w, y + len);
    // 右下
    ctx.moveTo(x + w, y + h - len); ctx.lineTo(x + w, y + h); ctx.lineTo(x + w - len, y + h);
    // 左下
    ctx.moveTo(x + len, y + h); ctx.lineTo(x, y + h); ctx.lineTo(x, y + h - len);
    ctx.stroke();
    ctx.restore();
  }

  function chip(x, y, text, color, opts = {}) {
    const { align = "left", bg = "rgba(9,10,11,.82)", px = 5, size = 9 } = opts;
    ctx.save();
    ctx.font = `500 ${size}px Geist, MiSans, monospace`;
    const w = ctx.measureText(text).width + px * 2;
    const h = size + 8;
    const bx = align === "right" ? x - w : x;
    ctx.fillStyle = bg;
    ctx.fillRect(bx, y, w, h);
    ctx.strokeStyle = color;
    ctx.globalAlpha = 0.55;
    ctx.strokeRect(bx + 0.5, y + 0.5, w - 1, h - 1);
    ctx.globalAlpha = 1;
    ctx.fillStyle = color;
    ctx.textBaseline = "middle";
    ctx.fillText(text, bx + px, y + h / 2 + 0.5);
    ctx.restore();
    return { x: bx, y, w, h };
  }

  function arrow(x1, y1, x2, y2, color) {
    const a = Math.atan2(y2 - y1, x2 - x1);
    const s = 5;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - s * Math.cos(a - 0.45), y2 - s * Math.sin(a - 0.45));
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - s * Math.cos(a + 0.45), y2 - s * Math.sin(a + 0.45));
    ctx.stroke();
    ctx.restore();
  }

  function cross(x, y, color) {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(x - 5, y); ctx.lineTo(x + 5, y);
    ctx.moveTo(x, y - 5); ctx.lineTo(x, y + 5);
    ctx.stroke();
    ctx.globalAlpha = 0.5;
    ctx.beginPath();
    ctx.arc(x, y, 9, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }

  function draw() {
    const scale = Math.max(canvas.width / VW, canvas.height / VH);
    const ox = (canvas.width - VW * scale) / 2;
    const oy = (canvas.height - VH * scale) / 2;
    ctx.setTransform(scale, 0, 0, scale, ox, oy);
    ctx.clearRect(0, 0, VW, VH);

    // ── 背景目标：只给极细的框，说明"确实在检测"
    others.forEach(([x, y, w, h]) => {
      ctx.save();
      ctx.strokeStyle = C.dim;
      ctx.lineWidth = 1;
      ctx.strokeRect(x + 0.5, y + 0.5, w, h);
      ctx.restore();
    });

    // ── L2 行人 P-091
    corners(ped2.box[0], ped2.box[1], ped2.box[2], ped2.box[3], C.r2, 9, 1.4);
    chip(ped2.box[0] + 22, ped2.box[1] - 15, "P-091 · L2", C.r2, { size: 8 });

    // ── 车辆历史轨迹（过去 2.5 s）
    const tail = [[744, 196], [714, 214], [684, 232], [656, 250], [630, 268]];
    ctx.save();
    for (let i = 0; i < tail.length - 1; i++) {
      const a = 0.12 + (i / tail.length) * 0.5;
      line(tail[i][0], tail[i][1], tail[i + 1][0], tail[i + 1][1], `rgba(236,239,234,${a})`, 1.6);
    }
    ctx.restore();

    // ── 预测轨迹（3.5 s 虚线）
    const pred = [[704, 246], [664, 276], [614, 310], [556, 356]];
    ctx.save();
    ctx.strokeStyle = "rgba(240,97,90,.62)";
    ctx.lineWidth = 1.2;
    ctx.setLineDash([5, 5]);
    ctx.beginPath();
    ctx.moveTo(pred[0][0], pred[0][1]);
    for (let i = 1; i < pred.length; i++) ctx.lineTo(pred[i][0], pred[i][1]);
    ctx.stroke();
    ctx.restore();
    arrow(pred[2][0], pred[2][1], pred[3][0], pred[3][1], "rgba(240,97,90,.75)");

    // ── 冲突走廊（车头 → 冲突点）
    const [cx0, cy0, cw, ch] = car.box;
    const fx = cx0 + 4, fy = cy0 + ch * 0.58;      // 车头前沿
    const fb = [cx0 + 4, cy0 + ch * 0.88];
    const tgt = [572, 400];
    const tgtB = [598, 424];
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(fx, fy);
    ctx.lineTo(tgt[0], tgt[1]);
    ctx.lineTo(tgtB[0], tgtB[1]);
    ctx.lineTo(fb[0], fb[1]);
    ctx.closePath();
    ctx.fillStyle = "rgba(240,97,90,.14)";
    ctx.fill();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "rgba(240,97,90,.68)";
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.restore();

    // ── 冲突点
    cross(586, 412, C.r3);
    chip(602, 396, "TTC 1.2 S", C.r3, { size: 8 });

    // ── L3 行人 P-088（轨迹点列）
    const dots = [[546, 424], [548, 400], [550, 378], [552, 354], [554, 330]];
    ctx.save();
    dots.forEach(([x, y], i) => {
      ctx.globalAlpha = 0.25 + i * 0.16;
      ctx.fillStyle = i === dots.length - 1 ? C.r3 : C.muted;
      ctx.beginPath();
      ctx.arc(x, y, i === dots.length - 1 ? 2.6 : 1.8, 0, Math.PI * 2);
      ctx.fill();
    });
    ctx.restore();
    ctx.save();
    ctx.strokeStyle = "rgba(240,97,90,.35)";
    ctx.lineWidth = 1;
    ctx.strokeRect(ped.box[0] + 0.5, ped.box[1] + 0.5, ped.box[2], ped.box[3]);
    ctx.restore();
    corners(ped.box[0], ped.box[1], ped.box[2], ped.box[3], C.r3, 10, 1.7);
    chip(ped.box[0] - 10, ped.box[1] - 15, "P-088 · L3 · 1.4", C.r3, { size: 8 });

    // ── L3 车辆
    corners(cx0, cy0, cw, ch, C.r3, 14, 1.8);
    chip(cx0 + 6, cy0 - 15, "V-021 · L3 · 22.4", C.r3, { size: 9 });

    // ── 视口角标
    ctx.save();
    ctx.strokeStyle = "rgba(236,239,234,.30)";
    ctx.lineWidth = 1;
    const m = 14, l = 16;
    [[m, m, 1, 1], [VW - m, m, -1, 1], [m, VH - m, 1, -1], [VW - m, VH - m, -1, -1]].forEach(([x, y, dx, dy]) => {
      ctx.beginPath();
      ctx.moveTo(x, y + dy * l);
      ctx.lineTo(x, y);
      ctx.lineTo(x + dx * l, y);
      ctx.stroke();
    });
    ctx.restore();

    // ── HUD 辅助：帧内计量条（右下）
    ctx.save();
    ctx.fillStyle = "rgba(236,239,234,.05)";
    ctx.fillRect(VW - 150, VH - 34, 120, 3);
    ctx.fillStyle = "rgba(240,97,90,.75)";
    ctx.fillRect(VW - 150, VH - 34, 120 * 0.38, 3);
    ctx.restore();
  }

  window.addEventListener("resize", fit);
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(fit);
  fit();
})();
