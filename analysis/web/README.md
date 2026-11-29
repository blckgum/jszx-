# CampusMotion Web 前端控制台 (`analysis/web/`)

本目录存放 CampusMotion 的完整 Web 与桌面共享前端界面。宿主页面采用原生 HTML5 + CSS + Vanilla JavaScript 实现（直接托管运行、无需本仓库内 Node/npm 编译）；实时监测视口加载 `next/` 下的 React + shadcn 编译产物（外部 Vite 源码位于 `D:\Vibe Coding\_probe_shadcn\app`），由 [analysis/service.py](../service.py) 静态托管并与后端 API 通信。

## 快速启动

```bash
# 在仓库根目录启动 Web 控制台（默认 http://127.0.0.1:8000/）
python web_app.py

# 启动独立桌面应用窗口（优先 WebView2，回退 Edge/Chrome App-Mode）
python web_app.py --desktop
python web_app.py --desktop --window auto --window-size 1440x920
```

## 目录文件清单

| 文件 | 用途 |
|---|---|
| [index.html](index.html) | 主页面骨架：定义侧栏导航、四大工作区视图与 `#monitor-react-root` 孤岛挂载点 |
| [assets/app.js](assets/app.js) | 核心前端逻辑：任务管理、孤岛懒加载/绑定、设置持久化、双端预警镜像、历史回放时间轴与标定/实验中心 |
| [assets/motion.js](assets/motion.js) | 视觉与动效引擎：`RollingCounter`、管线流程图、道路数字孪生画布、3D 相机透视画布、车速时间轴、标定画布与预警音频合成 |
| [assets/styles.css](assets/styles.css) | 深色/浅色双主题控制台样式表、响应式布局与孤岛浅色主题/表格适配 |
| [assets/favicon.ico](assets/favicon.ico) | 控制台图标 |
| [next/monitor.js](next/monitor.js) | 实时监测 React 孤岛构建产物（WS 帧流 + MJPEG 回落 + `/tracks` 实时轨迹表） |
| [next/monitor.css](next/monitor.css) | 实时监测孤岛样式产物（作用域限定在 `#monitor-react-root`） |
| [next/README.md](next/README.md) | 实时监测孤岛外部源码构建与字段契约说明 |

## 四大功能视图与后端接口

- **实时监测台 (`view-monitor`)**：调用 `/api/presets`、`/api/settings`、`/api/jobs`、`/ws/jobs/{id}/frames`、`/api/jobs/{id}/mjpeg` 与 `/api/jobs/{id}/tracks` 启动并监测视频或 RTSP 推理任务。
- **双端预警镜像 (`view-alerts`)**：展示面向驾驶员与路旁行人的分端结构化风险提醒（联动 `/api/jobs/{id}/alerts`）。
- **历史档案与时间轴 (`view-history`)**：对接 `/api/runs/*`、`/api/runs/{id}/timeline`、`/api/runs/{id}/charts`、`/api/runs/{id}/export/*` 回放历史结果与导出数据。
- **标定与实验中心 (`view-studio`)**：对接 `/api/calibration/*`、`/api/tools/scenarios`、`/api/tools/ablation`、`/api/dialog/browse` 完成道路标定与离线实验回归，并通过 `/api/metrics` 获取服务分阶段延迟指标。

## 语法与契约校验

```bash
node --check analysis/web/assets/app.js
node --check analysis/web/assets/motion.js
node --check analysis/web/next/monitor.js
python -m unittest tests.test_desktop_and_studio_api tests.test_service_and_gui_calib
```
