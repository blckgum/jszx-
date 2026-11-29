# CampusMotion 仓库导航与 AI 协作说明

本仓库实现 **CampusMotion 校园道路车辆—行人冲突感知与车速预警系统**，包含完整视觉算法管线与自带前后端控制台（Web UI + 独立桌面 App-Mode）。

## 1. 前端与可视化控制台入口（Frontend / Web & Desktop UI）

本项目**已自带完整前后端控制台**：宿主页面采用原生 HTML5 + CSS + Vanilla JavaScript 实现（直接运行、无需在线打包），实时监测视口内置编译好的 React + shadcn 孤岛构建产物（`analysis/web/next/monitor.js` 与 `monitor.css`，外部源码位于 `D:\Vibe Coding\_probe_shadcn\app`），由 `analysis/service.py` 直接托管静态页面并提供 REST / MJPEG / WebSocket 接口。

### 启动命令

| 使用场景 | 启动命令 | 访问地址 / 说明 |
|---|---|---|
| Web 控制台（推荐入口） | `python web_app.py` | 默认打开 `http://127.0.0.1:8000/`，支持 `--host`、`--port`、`--backend fastapi` |
| 独立桌面窗口（App-Mode） | `python web_app.py --desktop` 或 `pythonw -m analysis.desktop` | 自动扫描 `8000..8020` 端口；支持 `--window {auto,webview,browser}` 与 `--window-size 1440x920`（优先 WebView2，回退 Edge/Chrome `--app=`） |
| 等价后端模块命令 | `python -m analysis.service --host 127.0.0.1 --port 8000` | 标准库 `ThreadingHTTPServer` 默认，零三方 Web 依赖（FastAPI 后端提供 WebSocket 帧流） |

### 前端源码与关联模块

| 文件路径 | 职责说明 |
|---|---|
| [web_app.py](web_app.py) | 仓库根目录前端统一启动入口，默认转发 `analysis.service`，加 `--desktop` 转发 `analysis.desktop` |
| [analysis/web/index.html](analysis/web/index.html) | 前端单页主骨架，含四大工作区导航、实时监测孤岛挂载点 `#monitor-react-root` 与桌面/移动端适配视图 |
| [analysis/web/assets/app.js](analysis/web/assets/app.js) | 前端状态管理、实时监测孤岛懒加载/绑定、双端预警镜像、历史回放时间轴与标定/实验中心交互逻辑 |
| [analysis/web/assets/motion.js](analysis/web/assets/motion.js) | 视觉与动效引擎：`RollingCounter`、管线流程图、道路数字孪生画布、3D 相机透视画布、车速时间轴、标定画布与预警音频合成 |
| [analysis/web/assets/styles.css](analysis/web/assets/styles.css) | 深色科研控制台与浅色纸张双主题样式表（含响应式布局与 `#monitor-react-root` 浅色/布局适配） |
| [analysis/web/next/monitor.js](analysis/web/next/monitor.js) | 实时监测 React 孤岛编译产物（消费 `/ws/jobs/{id}/frames`、MJPEG 回落流与 `/api/jobs/{id}/tracks`；外部源码在 `D:\Vibe Coding\_probe_shadcn\app`） |
| [analysis/web/next/monitor.css](analysis/web/next/monitor.css) | 实时监测孤岛样式产物（作用域限定在 `#monitor-react-root`） |
| [analysis/web/assets/favicon.ico](analysis/web/assets/favicon.ico) | 控制台网站图标 |
| [analysis/settings.py](analysis/settings.py) | 持久化用户默认设置存储（`weights_path` 等） |
| [analysis/service.py](analysis/service.py) | 前端静态资源托管与完整 API（`/api/health`、`/api/system/*`、`/api/settings`、`/api/metrics`、`/api/presets`、`/api/runs/*`、`/api/jobs/*` 含 `/tracks` 与 `/mjpeg`、`/api/calibration/*`、`/api/tools/*`、`/api/dialog/browse` 及 FastAPI WebSocket `/ws/jobs/{id}/frames`、`/ws/jobs/{id}/alerts`） |
| [analysis/desktop.py](analysis/desktop.py) | 零原生打包桌面应用宿主，负责单实例文件锁、端口探测、WebView2/浏览器窗口模式解析与生命周期管理 |

### 前端四大工作区

1. `monitor`（实时监测台）：视频/实时流任务调度、预置示范视频一键运行、React 实时监测孤岛（WS 帧流 + MJPEG 回落 + 活动目标轨迹表）与数字孪生联动。
2. `alerts`（双端预警镜像）：同步展示驾驶员端与路旁行人端结构化实时预警。
3. `history`（历史档案与时间轴）：历史运行检索、冲突/事件/测速明细表、帧级回放、图表生成与文件导出。
4. `studio`（标定与实验中心）：交互式道路四点/多点 RANSAC 标定预览保存、12 项确定性场景回归与消融实验触发。

### 前端与服务验证命令

```bash
python -m unittest tests.test_desktop_and_studio_api tests.test_service_and_gui_calib
node --check analysis/web/assets/app.js
node --check analysis/web/assets/motion.js
node --check analysis/web/next/monitor.js
```

## 2. 仓库全貌速查

| 目录 / 文件 | 核心功能 |
|---|---|
| `web_app.py` | 根目录前端/桌面启动统一入口 |
| `analysis/web/` | Web 控制台前端源码（HTML / CSS / JS） |
| `analysis/` | 道路标定、EMA/CA Kalman/CTRV 物理测速、CVM/OBB-SSM 冲突研判、断轨缝合、事件去抖、Web 服务、桌面宿主与实验图表 |
| `detection/` | YOLOv8 检测、训练与评估 CLI |
| `tracking/` | ByteTrack 多目标跟踪与图像运动状态导出 |
| `configs/` | `bytetrack.yaml`、`motion.yaml`、`object_policy.yaml`、`calibration.yaml` 等配置模板 |
| `scripts/reproduce_report.ps1` | 实验报告数据与图表一键复现脚本（支持 `-OfflineOnly` 纯离线模式） |
| `tests/` | 完整单元测试、集成测试与前端/API 契约测试 |
| `docs/` | 课题需求路线、数学推导、模块 01~05 说明与实验性能基准报告 |

## 3. 协作开发约束

- 保留仓库现有 [README.md](README.md) 结构与文案，修改或扩展项目功能时优先保持原有文档说明完整。
- `analysis/` 模块避免引入 `scipy` 等非必须顶层重依赖，确保纯基础环境可用。
- 代码注释、日志与文档不使用 Emoji 字符。
