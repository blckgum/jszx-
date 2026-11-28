# CampusMotion Web 前端控制台 (`analysis/web/`)

本目录存放 CampusMotion 的完整 Web 与桌面共享前端界面源码。系统采用原生 HTML5 + CSS + Vanilla JavaScript 实现，**无需 Node.js / npm 打包或编译步骤**，直接由 [analysis/service.py](../service.py) 静态托管并与后端 API 通信。

## 快速启动

```bash
# 在仓库根目录启动 Web 控制台（默认 http://127.0.0.1:8000/）
python web_app.py

# 启动独立桌面应用窗口（Edge / Chrome App-Mode）
python web_app.py --desktop
```

## 目录文件清单

| 文件 | 用途 |
|---|---|
| [index.html](index.html) | 主页面骨架：定义侧栏导航与四大工作区视图 |
| [assets/app.js](assets/app.js) | 核心前端逻辑：任务管理、实时流监测、双端预警镜像、历史回放时间轴与标定/实验中心 |
| [assets/motion.js](assets/motion.js) | 导航高亮滑动与界面动效模块 |
| [assets/styles.css](assets/styles.css) | 深色/浅色双主题控制台样式表与响应式布局 |
| [assets/favicon.ico](assets/favicon.ico) | 控制台图标 |

## 四大功能视图与后端接口

- **实时监测台 (`view-monitor`)**：调用 `/api/presets`、`/api/jobs`、`/api/runs/{id}/frame` 启动并监测视频或 RTSP 推理任务。
- **双端预警镜像 (`view-alerts`)**：展示面向驾驶员与路旁行人的分端结构化风险提醒。
- **历史档案与时间轴 (`view-history`)**：对接 `/api/runs/*`、`/api/runs/{id}/timeline`、`/api/runs/{id}/charts`、`/api/runs/{id}/export/*` 回放历史结果与导出数据。
- **标定与实验中心 (`view-studio`)**：对接 `/api/calibration/*`、`/api/tools/scenarios`、`/api/tools/ablation`、`/api/dialog/browse` 完成道路标定与离线实验回归。

## 语法与契约校验

```bash
node --check analysis/web/assets/app.js
node --check analysis/web/assets/motion.js
python -m unittest tests.test_desktop_and_studio_api tests.test_service_and_gui_calib
```
