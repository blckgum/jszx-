# 实时监测孤岛（构建产物）

本目录只有两个文件进版本库，均由 React + Tailwind 构建生成，**不要手改**：

| 文件 | 说明 |
|---|---|
| `monitor.js` | 孤岛入口（ES2020，单文件，内含 React 运行时与样式类名） |
| `monitor.css` | 孤岛样式，变量作用域收窄在 `#monitor-react-root` 内，不含 Tailwind preflight |

宿主页面（`analysis/web/index.html`）通过 `./next/monitor.js`、`./next/monitor.css` 以 `<script type="module">` 懒加载，加载完成后调用：

```js
window.CampusMotionMonitorIsland.bind(jobId, window.location.host);
window.CampusMotionMonitorIsland.unbind();
```

也支持自定义事件 `cm-monitor-bind`（`detail: { jobId, host }`）与 `cm-monitor-unbind`。

## 数据来源

- 视频帧：`ws://<host>/ws/jobs/<job_id>/frames`（二进制 JPEG，仅在 `--backend fastapi` 且安装了 `websockets` 时可用）
- 回落通道：`GET /api/jobs/<job_id>/mjpeg`
- 轨迹表：`GET /api/jobs/<job_id>/tracks`（每 250ms，字段与 `analysis/pipeline.py` 的 twin 快照一致，camelCase）

## 重新构建

源码在探针工程 `D:\Vibe Coding\_probe_shadcn\app`（独立 Vite 工程，未纳入本仓库，因为 `node_modules` 体积不适合入库）：

```bash
cd "D:/Vibe Coding/_probe_shadcn/app"
pnpm install        # 首次或依赖变更后
pnpm build          # tsc -b && vite build，产物直接写入本目录
node --check "D:/Vibe Coding/jszx-/analysis/web/next/monitor.js"
```

`vite.config.ts` 的 `outDir` 硬编码指向本目录，构建会先清空再写入，`monitor.html` 由插件在构建结束时删除。

## 改动须知

- 孤岛消费的字段名必须与后端快照一致（如 `trackId`/`speedKmh`/`riskLevel`/`vehTrackId`/`ttcSeconds`/`eventId`/`confirmed`），写成 snake_case 会被静默丢弃，表现为空表。
- 视频区内不要叠加左上角文字：服务端渲染的 HUD 横幅从画面 y=0 开始，角标会压住告警文字。
