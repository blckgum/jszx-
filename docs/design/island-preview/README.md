# 孤岛预览桩（设计评审用，非产品代码）

目的：在没有推理任务的情况下，把真实构建产物 `analysis/web/next/monitor.*` 挂起来，
用一张真实摄像头帧做 MJPEG 底层、用合成轨迹快照驱动表格，验证 v3 设计语言在
「真跑起来」的孤岛上是否成立。

## 文件

| 文件 | 说明 |
| --- | --- |
| `server.py` | 标准库 ThreadingHTTPServer 桩服务，三个路由见下 |
| `island-1.png` | 1440 × 640 的验收截图 |

## 路由

| 路由 | 返回 |
| --- | --- |
| `GET /island.html` | `analysis/web/next/monitor.html`，注入 `data-job-id="demo"`、`data-host="127.0.0.1:8899"` 与深色页面底 |
| `GET /api/jobs/demo/tracks` | 合成快照：1 车 `V-021` 22.4 km/h、11 个行人、1 条 `L3` 冲突（TTC 1.2 s），字段与 `analysis/service.py:1635 get_job_tracks` 一致 |
| `GET /api/jobs/demo/mjpeg` | `../screens/frame-night.png` 循环推 multipart JPEG（约 12 fps） |

## 复现

```bash
# 1) 改完孤岛源码后重新构建（工程在 D:/Vibe Coding/_probe_shadcn/app）
cd "D:/Vibe Coding/_probe_shadcn/app" && node ./node_modules/vite/bin/vite.js build

# 2) 起桩服务
python docs/design/island-preview/server.py --port 8899

# 3) 截图
msedge --headless=new --disable-gpu --hide-scrollbars --force-device-scale-factor=1 \
  --window-size=1440,640 --virtual-time-budget=12000 \
  --screenshot=docs/design/island-preview/island-1.png http://127.0.0.1:8899/island.html
```

`--virtual-time-budget` 让 `useFrameStream` 的 3 s 首帧超时先在虚拟时间里走完，
从而回落到 MJPEG 通道；WS 通道本身在桩服务里没有实现。

## 已知取舍

- 画面里没有检测框：真实产品由后端把 OBB / 轨迹 / HUD 烧进 JPEG（`analysis/pipeline.py:860`
  起），桩服务推的是原始帧，因此这一步只能验证版式与字幕层，不能验证烧录层配色。
- MJPEG 通道测不到帧率，FPS 位显示 `--`；WS 通道才有逐帧统计。
- 轨迹快照是摆的数据（`V-021` 与 `P-088` 冲突），用于压测表格与风险标色，不代表真实推理结果。
