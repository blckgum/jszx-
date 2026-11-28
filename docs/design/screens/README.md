# 实时主控屏样张（v3）

这是把方案落到"真正该出现的画面"上的第一张实景图：**深色单主题、MiSans + Geist、圆角 14/10/8、项目自带 46 个 SVG 图标、MJPEG 视频底层 + 透明 canvas 叠加层**。

## 文件

| 文件 | 说明 |
| --- | --- |
| `screen-dark.png` | 1920×1080 成图（本样张的唯一交付物） |
| `index.html` | 编译产物，浏览器直接打开即可复现 |
| `template.html` | 源模板，图标与火花线用 `{{icon:name}}`、`{{spark:i}}` 占位 |
| `build.mjs` | 把模板编译成 `index.html`，内联 `../icons/*.svg` |
| `style.css` | 版式与令牌（暗色变量、栅格、组件） |
| `overlay.js` | 视频叠加层：目标框、历史轨迹、预测虚线、冲突走廊、TTC 标记 |
| `frame-night.png` | 取自仓库 `data/demo_videos/MOT17-04-SDP-raw.mp4` 的夜间人车混行帧（960×540） |
| `burnin.py` | 用 `analysis.visualization` 的真实烧录层渲染同一帧，用于核对服务端画到视频上的配色 |
| `burnin-v3.png` | 烧录层 v3 配色成图（近黑徽章 + 1px 风险边 + 压暗看板） |

## 复现

```bash
node build.mjs
msedge --headless=new --disable-gpu --hide-scrollbars --force-device-scale-factor=1 \
  --window-size=1920,1080 --virtual-time-budget=4000 \
  --screenshot="screen-dark.png" "file:///<abs>/index.html"
```

## 画面怎么落到真实实现

- **底层**：`<img src="/api/jobs/{id}/mjpeg">`，服务端以 `multipart/x-mixed-replace` 推流，浏览器原生解码，不经过 MSE/HLS。
- **叠加层**：一张与视频同尺寸的透明 canvas，按 `frame_id` 逐帧重绘；本样张用 `overlay.js` 模拟这一层。
- **坐标系**：canvas 用"视频像素坐标系"（960×540）绘制，再按 `cover` 规则整体缩放（`scale = max(W/960, H/540)`），因此标定单应给出的米制坐标可以直接映射回像素。
- **视觉规则**：L3 → `#F0615A`，L2 → `#E8933B`；框只用四角括号（内描黑边保证在任何画面上都能读），标签是黑底细框的小片；预测为虚线 + 箭头，走廊为 14% 填充的梯形。

## 哪些是真实数据、哪些是摆的

- 真实：徽标与字段名来自仓库（`event_id / peak_risk_level / TTC / min_gap / duration / frame_id`）、限速 30 km/h 与 L1–L3 阈值（1.8 s / 3.5 s）、各阶段耗时 7.9 / 1.3 / 0.2 / 0.1 / 0.3 / 0.4 / 0.1 / 2.5 ms、25 FPS 输入与 12.8 ms 推理。
- 摆的：这一帧里的 12 个目标、V-021 与 P-088 的具体轨迹与 TTC、事件编号 EVT-2041、右侧时间轴上的三条区间。它们用来表达密度与层级，不代表某一帧的真实输出。

## 烧录层配色核对

样张里的叠加层是"以后要交给服务端画"的那一层，服务端实际画在视频上的是 `analysis/visualization.py`。核对命令：

```bash
python docs/design/screens/burnin.py     # 输出 burnin-v3.png
```

结果应满足：检测框是"2px 近黑衬底 + 1px 风险色"、徽章是近黑底 + 左侧 2px 色条 + 浅色字、看板是 78% 黑色蒙版 + 底部 2px 风险线（不再是一整块高饱和色带）、无冲突的轨迹是中性灰。

## 已知取舍

- 演示素材是夜间 960×540 的公开数据集画面，所以画面偏软；真实部署换成 1080P 摄像头后，叠加层不需要改动（只改视频尺寸常量）。
- 视口按 `cover` 裁切，1058–1460 px 宽度之间左右各裁掉约 5–8%，保证不出现黑边；如果要求"全画幅可见"，把 `object-fit` 与 `fit()` 里的 `max` 改成 `min` 即可切成 `contain`。
