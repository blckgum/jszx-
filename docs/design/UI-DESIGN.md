# CampusMotion 控制台 · 前端 UI 设计方案

**方向**：Mission Control × Swiss Engineering（Technical Observatory 仅出现在后台观测页）
**载体**：Windows 桌面客户端（Tauri 2 + WebView2 + Python sidecar），基准视口 **1920×1080**；2560×1440 / 3840×2160 按 1.35× 等比放大；高度 ≤ 940 px 时压缩纵向节奏，更小的窗口由右栏与表格内部滚动承接
**产物**：本文件 + 可交互原型 `prototype/`（HTML/CSS/JS，无构建依赖）+ 六张基准截图 `prototype/screenshots/`

| 浅色 · 实时主控 | 深色 · 实时主控 |
| --- | --- |
| ![浅色主控屏](prototype/screenshots/live-light.png) | ![深色主控屏](prototype/screenshots/live-dark.png) |

---

## 1. 设计判断

### 1.1 这套系统真正的界面问题

不是"做一个好看的仪表盘"，而是三件事：

1. **在 3.5 秒内让值班员看懂一个即将发生的碰撞**。风险窗口极短（TTC 临界 1.8 s，注意 3.5 s），界面必须在视线不动的前提下回答：谁和谁、在哪、还有多久、多严重。
2. **让"误报"和"漏报"都能被复核**。事件复盘页的价值高于实时页：它决定这套系统能不能被信任。
3. **让工程师相信数字**。所以标定误差、推理耗时、掉帧、丢跟踪都要可见，而不是藏起来。

因此界面节奏是：**实时页极度克制（只让风险发声）→ 复盘页信息密集 → 观测页完全工程化**。

### 1.2 三条原则

| 原则 | 含义 | 反面（明确禁止） |
| --- | --- | --- |
| 信息优先 | 每一个像素要么承载数据，要么建立结构。装饰性渐变、光晕、玻璃拟态、插画、emoji 一律不用 | 霓虹描边、发光卡片、"科技感"粒子 |
| 单色信号 | 全站只有一个信号色（酸性黄绿），只用于**交互焦点**与 **LIVE/运行中**；风险色（灰/琥珀/橙/红）只表达风险；绿色只表示系统健康 | 用品牌色表达风险，或用红色表达"重要" |
| 工程语法 | 用尺寸线、坐标、单位、精度、时间戳说话；数字等宽对齐；面板是"图纸框"而不是"卡片" | 浮动投影卡片、渐变按钮、彩色高光 |

### 1.3 与现有 Web 控制台的关系

仓库里 `analysis/web/`（`index.html` 1032 行、`app.js` 4605 行、`styles.css` 2601 行）已经有一套可用的深色/浅色控制台，本方案是它的**视觉与信息架构升级**，不是推倒重来：

- 保留：任务/运行/产物模型、标定流程、实验中心、SSE 日志的交互习惯。
- 替换：主视口从"视频 + 叠框"改为**正交平面轨迹视口**（见 §4），因为 MJPEG 视频里的检测框无法表达米制距离、TTC 与预测，而平面图可以。
- 收敛：卡片化布局改为面板 + 分栏；颜色体系收敛为单一信号色 + 四级风险。

---

## 2. 视觉语言

### 2.1 色彩

双主题不是"反色"，而是两套独立调校的灰阶。**深色用于值班大屏与夜间值守，浅色用于办公复核与打印式阅读。**

| 角色 | 浅色 | 深色 | 用途 |
| --- | --- | --- | --- |
| canvas | `#F1F0EB` | `#0D0F10` | 页面底色（暖纸 / 石墨） |
| surface | `#FAF9F5` | `#141719` | 面板 |
| surface-raised | `#FFFFFF` | `#1B1F21` | 选中行、悬停 |
| surface-sunken | `#E8E7E1` | `#090B0C` | 表头、输入槽 |
| ink | `#17191A` | `#ECEFEA` | 主文本 |
| ink-2 | `#4E5457` | `#A7ADAB` | 次文本 |
| ink-3 | `#7A8083` | `#757C7A` | 标签、单位 |
| ink-4 | `#A7ACAE` | `#545A58` | 刻度、禁用 |
| hairline | `rgba(23,25,26,.10)` | `rgba(236,239,234,.09)` | 1 px 分隔 |
| hairline-strong | `rgba(23,25,26,.22)` | `rgba(236,239,234,.20)` | 面板外框、输入框 |
| **accent（信号色）** | `#C9D42B`（文字用 `#5B6500`） | `#DCE63F` | 焦点、LIVE、当前导航、选中 |
| **risk L0 正常** | `#6B7370` | `#9AA3A0` | 中性灰 |
| **risk L1 超速** | `#A9760B` | `#E0A93B` | 琥珀 |
| **risk L2 注意** | `#B8501A` | `#EE7B3C` | 橙 |
| **risk L3 临界** | `#B3302B` | `#F0615A` | 红 |
| ok 健康 | `#2F7D57` | `#5FBF8D` | 仅系统健康、连接正常 |
| stage | `#E4E2DA` | `#0A0C0D` | 视口底 |
| road / walk | `#F1EFE8` / `#EAE7DF` | `#111415` / `#0D1011` | 平面图路面/人行道 |

**使用规则（强制）**

1. 一屏之内出现的彩色区域不超过两个语义簇：**风险簇** 与 **信号簇**。
2. 风险色只能出现在：风险徽标、风险条、冲突区域、轨迹/对象本体、事件条。**不能**用于普通按钮、标题、图标。
3. 绿色不表达"正常风险"（L0 是灰色），只表达**系统健康**与**连接在线**，避免"绿灯=安全"的歧义。
4. 大面积填充一律 `< 8%` 透明度，风险靠"线 + 端点 + 徽标"表达，不靠色块堆叠。
5. 浅色主题的强调文字必须用 `accent-ink #5B6500`（`#C9D42B` 在纸底上对比度不足，仅用于 2 px 指示条与 LIVE 圆点）。

**对比度**：正文 `ink / surface` ≈ 15:1（浅）/ 13:1（深）；`ink-3 / surface` ≥ 4.6:1；风险徽标用"浅底 + 深字 + 2 px 色条"而非纯色块反白，保证 AA。

### 2.2 字体与数字

```
--font-sans: "Inter Tight", "Inter", "Segoe UI Variable Text", "Segoe UI",
             "Source Han Sans SC", "HarmonyOS Sans SC", "PingFang SC", "Microsoft YaHei UI", sans-serif;
--font-mono: "IBM Plex Mono", "JetBrains Mono", "Cascadia Mono", Consolas, monospace;
```

- **标题与界面文本**用 sans，字重只用 400 / 500 / 600 三档，不开 700 以上（控制台不需要喊）。
- **所有数字、单位、ID、时间戳、坐标**用 mono，并开 `font-variant-numeric: tabular-nums`，保证列对齐与刷新不跳动。
- 字号阶梯（px）：`9` 微标签（英文副标、刻度）· `10` 表格头/导航 · `11` 正文/表格 · `12` 强调正文 · `13` 小标题 · `16` 面板级数值 · `20` 页面标题 · `28` KPI 巨号。
- 中英混排：中文标签后跟 9 px 全大写英文副标（`实时轨迹视口 LIVE TRAJECTORY STAGE`），建立"图纸标题栏"的质感，也方便国际评审。
- 字距：英文副标 `letter-spacing: .08em`；数字不加字距。

### 2.3 栅格与间距

- 基准 4 px，常用间距 `4 / 8 / 12 / 16 / 24 / 32`。
- 全局骨架：左侧 72 px 图标导航（rail）+ 56 px 顶栏 + 内容区 16 px 外边距 + 14 px 面板间距。
- 内容区 12 列，主控屏 `8 + 4`（视口 + 右栏），复盘屏 `3 + 9`（事件列表 + 详情），观测屏 `6 + 6`。
- 行高：表格行 30 px（中等密度），列表项 44 px，KPI 块高度自适应内容（约 96 px）。
- 断点：`≥1600` 三栏满配（基准 1920）；`1280–1599` 右栏收窄至 312 px；`<1280` 隐藏右栏，只保留视口与表格。高度 `≤940` 时 KPI 与底部行压缩（视口让位），更矮的窗口由内部滚动承接，不做移动端布局。

### 2.4 材质

- 面板无阴影；浮层用 `0 1px 2px rgba(23,25,26,.04), 0 6px 16px -8px rgba(23,25,26,.12)`。层级靠 1 px 边线与底色差建立。
- 圆角四档：chip `6px`、button `8px`、field `10px`、panel `14px`（v2 修订，见 §13.4）。
- 面板结构统一：`header`（标题 + 英文副标 + 右侧 tag/操作）→ `body` → 可选 `footer`。header 下方 1 px hairline。
- 表格用**水平线**不用竖线（Swiss 表格），首列固定、数字右对齐、单位弱化到 `ink-3`。
- 视口内的一切（轨迹、框、坐标、比例尺）都是**图纸元素**：1 px 线、虚线预测、角标、米制刻度。

### 2.5 图标

- 24×24 视框、1.25 px 描边、圆头端点、无填充，只用几何基本形（方、圆、三角、线）。
- 每个导航项 = 图标 + 10 px 中文标签；激活态是左侧 2 px 信号色竖条 + 图标转 `ink`，**不换背景色块**。
- 全部内联 SVG，不引图标字体，避免首屏闪烁与授权问题。

---

## 3. 信息架构

```
顶栏  站点选择器（北门·斑马线 N-02 / CAM-02 / 6.0×15.0 m / LIMIT 30）
      全局搜索（目标 / 事件 / 运行记录，/ 唤起）
      运行状态（LIVE + 时钟） · 主题 · 值班身份
────────────────────────────────────────────────────────────
rail  总控  实时主控（大屏轨迹视口）
      事件  告警事件 / 复盘
      轨迹  轨迹与测速分析
      标定  单应性标定
      实验  实验中心 / A-B 消融
      观测  技术观测（日志 / 耗时 / GPU / 服务）
      主题  明暗切换      底部 SVC · OK
```

五屏职责：

| 屏 | 回答的问题 | 密度 |
| --- | --- | --- |
| 实时主控 | 现在路上发生了什么，谁会撞 | 低（一屏一件事） |
| 事件复盘 | 这次报警对不对，依据是什么 | 高（多图并置） |
| 轨迹与测速 | 速度是怎么算出来的，误差多大 | 中 |
| 标定 | 像素怎么变成米 | 中（带视频抽帧） |
| 实验中心 | 换模型/换参数会怎样 | 高 |
| 技术观测 | 系统是不是健康 | 高（工程师向） |

---

## 4. 实时主控屏详规（核心）

> 这是"大屏突出实时轨迹"的落点。整个页面的视觉重量集中在视口，右栏与底栏只做确认与追溯。
>
> **视口底层是 MJPEG**：`GET /api/jobs/{id}/mjpeg` 以 `multipart/x-mixed-replace` 推流，`<img>` 直接解码显示，就是真实摄像机画面；轨迹、预测、走廊、标签全部画在上层一张透明 canvas 上，按服务端 `frame_id` 逐帧对齐（落后超过 2 帧时叠加层暂停并亮 `SYNC` 角标）。下方 §4.1–§4.3 的坐标、图层与编码规则针对的是**叠加层**，不再有独立的平面图底。

### 4.1 视口坐标系

- **正交平面图（plan view）**，不用透视、不用伪 3D。理由：平面图与 Mission Control / 技术图纸同源；米制距离、横向偏移、TTC 都能在同一坐标系里直接读；避免"低质 3D"。
- 世界坐标：x 沿道路（0 → 26.5 m），lat 横向（-4.9 → +4.9 m，路面 ±3.0 m，人行道 1.25 m）。
- 映射：`s = viewportWidth / 26.5`，`X = cx + x·s`，`Y = cy + lat·s`，等比缩放，`1:100`，底部 5 m 比例尺 + 米尺刻度。
- 视口内常驻信息（左上角）：`CAM-02 · 1920×1080 · 30 FPS` / `PLAN 26.5 × 9.8 M 1:100` / `FRAME 001284 21:30:41.233`；右上角：`INFER 12.8 MS` `YOLOv8n · BYTETRACK`。这些是"仪表铭牌"，不抢主体。

### 4.2 图层顺序（自下而上）

| # | 图层 | 规格 |
| --- | --- | --- |
| 1 | 底 | `stage` 纯色，无渐变 |
| 2 | 网格 | 1 m 细线，alpha .35 / 5 m 主线 .6，`stage-grid` |
| 3 | 人行道 | `walk` 填充 + 铺装分缝 |
| 4 | 路面 | `road` 填充 + 两侧路缘 1 px + 中心虚线（1.3 m 划 / 1.3 m 空） |
| 5 | 导向箭头 | 每车道 2 个轮廓箭头（信息而非装饰，标明行驶方向） |
| 6 | 斑马线 | 0.44 m 白条、间隔 0.9 m、alpha .18 |
| 7 | 停止线 | 0.14 m，alpha .26 |
| 8 | 行人过街虚线 | 贯穿人行道的琥珀虚线（标识冲突几何） |
| 9 | 背景车流 | 幽灵车（alpha .26），只画轮廓与座舱，不画标签 |
| 10 | **风险对象** | 车：圆角轮廓 + 座舱 + 风挡斜线 + 头灯短线；人：实心点 + 1.25 px 环；自行车：短轴 + 车身 |
| 11 | 历史轨迹 | 车：实线 2.5 s 渐隐（alpha .55 → .10）；人：点列（0.25 s 一点） |
| 12 | 预测轨迹 | 3.5 s 虚线 + 端点小箭头，alpha .5 |
| 13 | 冲突走廊 | 仅 L2/L3 出现：以车头为起点、按速度 × 1.4 s 外推的矩形，填充 6%、上下虚线边、远端实线端帽（**不闭合**，避免读成一个框） |
| 14 | 冲突标记 | 十字 + 同心环 + `TTC 1.4 S` chip |
| 15 | 标签 | `V-021 · L3 12.2`、`P-088 · L3 4.7`，2 px 圆角、mono 9 px、leader 线连到目标 |
| 16 | 图纸附件 | 角框标、米尺、比例尺、ZONE 标号 |

### 4.3 轨迹编码规则

- **历史 = 事实**：实线、无箭头、渐隐（越新越实）。
- **预测 = 推断**：虚线、带箭头、同色但 alpha 降至 .5；用户可一键关闭（`轨迹 / 预测 / 网格` 三个视图开关）。
- **走廊 = 后果**：只有 L2/L3 才画，且只画"将要进入的空间"，不画"已经过的空间"。
- 预测与历史**永不使用不同色相**，只用线型与透明度区分，避免颜色语义过载。
- 速度用标签右侧小字（`12.2`）+ 单位在表头声明，视口内不重复写 `km/h`。

### 4.4 风险与颜色

四级风险（对应 `analysis/conflict.py` 的 `RiskLevel`）：

| 级别 | 名称 | 触发 | 视口语义 | 颜色 |
| --- | --- | --- | --- | --- |
| L0 | 安全 | 无冲突 | 中性轮廓，唯一被"点亮"的是运动本身 | 灰 |
| L1 | 超速 | > 30 km/h（容差 2.0） | 目标标签出现琥珀条，无走廊 | 琥珀 |
| L2 | 注意 | 1.8 s < TTC ≤ 3.5 s | 虚线走廊 + 琥珀冲突十字 | 橙 |
| L3 | 临界 | TTC ≤ 1.8 s 且间距过小 | 实线端帽走廊 + 红色十字/环 + `TTC` chip | 红 |

- 风险**只标记涉事双方**，不染整条路、不染整个视口；页面背景永不因告警变红。
- 同一时刻最多渲染 2 条走廊（按 TTC 升序），其余降级为标签，防止"满屏红"。
- 事件确认需要连续帧（`confirm frames = 3`），界面用徽标闪烁 1 次（≤200 ms）表达"刚被确认"，不做持续动画。

### 4.5 视口状态机

| 状态 | 触发 | 表现 |
| --- | --- | --- |
| LIVE | 帧率正常 | 顶栏 `LIVE` 信号点 + 时钟走动 |
| DEGRADED | 帧率 < 15 FPS 或推理 > 40 ms | 顶栏 `LIVE` 转琥珀 + `DEGRADED`，视口右上角显示耗时 |
| STALL | 500 ms 无新帧 | 视口整体降饱和 40%，中央 `NO FRAME · 0.5 S` mono 提示（不用遮罩弹窗） |
| OFFLINE | 流断开 | 骨架网格保留，中央 `SOURCE LOST` + 重连倒计时 |
| REPLAY | 历史回放 | 顶栏变 `REPLAY`，视口右下角出现时间轴拖拽条 |

### 4.6 渲染与性能

- 视口用**单 canvas 2D**（devicePixelRatio 自适应），一帧一次 `requestAnimationFrame`，不建 DOM 节点；目标 60 fps，1920×1080 下绘制预算 ≤ 4 ms。
- 数据流：`WS /api/jobs/{id}/stream` 推送 `{frame, ts, tracks[], events[], timings}`，前端保留最近 4 s 环形缓冲；断线重连后按 `frame` 序号补齐。
- 轨迹抽稀：> 0.15 m 或 > 100 ms 才落一个点；可视区外目标不渲染但保留在表格。
- 文字标签做碰撞规避（同向 8 px 内只保留 TTC 更小者）。

---

## 5. 其余各屏

### 5.1 事件复盘（对应 `/api/runs/{id}/events|conflicts|charts`）

| 浅色 | 深色 |
| --- | --- |
| ![浅色复盘](prototype/screenshots/events-light.png) | ![深色复盘](prototype/screenshots/events-dark.png) |

- 左 3 列：事件列表（级别条 + 双方 + 模型 + 峰值 TTC + 时间），顶部"近 24 h · 46"。
- 右 9 列：事件标题（`车辆—行人轨迹冲突`）+ 参数行（`OBB-SSM · MTTC 0.86 s · DRAC 4.12 m/s² · PET 0.34 s · COLLISION PROB 0.41`）→ 四格元信息（VEHICLE / VRU / PEAK TTC / MIN GAP）→ 双图（TTC 与阈值、车速与间距）→ **物理平面重构**（左：9.4×6.2 m 局部几何图；右：GEOMETRY READOUT 六项）→ 处理记录 / 关联产物。
- 图表规范：无网格背景、只有 1 px 基线；阈值用虚线 + 右侧标注 `1.8`；临界区用 `risk3-soft` 8% 填充；曲线 1.5 px。
- 复盘页允许密度提高：这是"读证据"的页面，不是"看监控"的页面。

### 5.2 技术观测（对应 `/api/health`、`/api/jobs/{id}`、SSE 日志）

| 浅色 | 深色 |
| --- | --- |
| ![浅色观测](prototype/screenshots/observatory-light.png) | ![深色观测](prototype/screenshots/observatory-dark.png) |

- 四个 KPI：PIPELINE P95 / END-TO-END / GPU UTIL / DROPPED FRAMES。
- 阶段耗时条（`检测 7.90 / 跟踪 1.30 / 缝合 0.20 / 标定 0.10 / 测速 0.30 / 冲突 0.40 / 状态机 0.10 / 渲染 2.50`），条末端标数值，超预算段自动转为 `risk3`。
- 服务日志：mono、时间戳灰、级别用 `INFO/WARN/ERR` 文字色（不整行染色）、行高 26 px、`SSE · 跟随`。
- 右栏：配置指纹（LIMIT / TTC CRITICAL / CAUTION / HORIZON / SPEED MODEL / CONFLICT MODEL / CONFIG MASK / GIT / TORCH·CUDA）、接口与队列（`/api/health 200 · 0.4 ms`）、作业队列、UPTIME / MEMORY / FRAMES。

### 5.3 标定 / 实验（原型中为占位，规格已定）

- **标定**：左视频抽帧 + 四点拾取（十字准星、1 px 线、像素坐标实时读数），右参数表（RMSE、点数、方法 RANSAC、单应矩阵 9 元、重建误差热区），底部"重新标定"为主操作。约束：一切标注用像素坐标 `x, y` 与 `px` 单位，不用"拖动看看"这类模糊措辞。
- **实验中心**：上为 `scenarios / ablation` 两态切换，下为运行矩阵（配置 × 指标：召回、误报/小时、MTTC 偏差、FPS），差异列用 `+/−` 与色条，导出 CSV。

---

## 6. 组件清单（前端落地范围）

| 组件 | 说明 | 关键约束 |
| --- | --- | --- |
| `Rail` / `RailItem` | 72 px 图标导航 | 激活态 2 px 信号条，无背景块 |
| `TopBar` | 站点选择、搜索、LIVE、时钟 | 高度 56 px，底部 1 px 线 |
| `Panel` | 标题 + 英文副标 + tag + body | 圆角 14 px，无阴影 |
| `Kpi` | 巨号数值 + 单位 + 变化 + sparkline | 数字 mono 28 px |
| `RiskBadge` | L0–L3 | 2 px 左条 + 浅底 + 深字 |
| `RiskBars` | 风险分布 | 条长按比例，末端数值右对齐 |
| `EventCard` | 事件条目（级别、双方、模型、指标、操作） | L3 左侧 2 px 红条 |
| `TrackTable` | 目标表 | 首列固定、数字右对齐、行选中用 `surface-raised` |
| `Timeline` | 60 s 事件时间轴（车道：VEH / VRU / EVENT） | 事件块圆角 2 px |
| `StageCanvas` | 平面轨迹视口 | §4 全部规格 |
| `Sparkline` | 24 px 高折线 | 无坐标轴，仅趋势 |
| `ChartPair` | 双轴折线（阈值线 + 区间填充） | 1 px 基线 |
| `LogStream` | 日志流 | 等宽、级别文字色、自动跟随 |
| `KVList` | 配置指纹 | key mono 9 px / value mono 12 px |
| `ArtifactRow` | 产物行（文件名 + 大小 + 操作） | 两列网格 |
| `Segmented` | 视图切换 | 下划线式，不用 pill |

交互状态统一：`hover` 用 `surface-raised`，`active` 用 2 px 信号条，`focus` 用 1 px `focus` 外框（不用 outline 偏移），`disabled` 用 `ink-4` + 无指针。

---

## 7. 动效

| 场景 | 时长 | 曲线 | 说明 |
| --- | --- | --- | --- |
| 悬停/焦点 | 140 ms | `cubic-bezier(.2,.7,.3,1)` | 只过渡 color / background / border-color |
| 面板展开、抽屉 | 220 ms | 同上 | 位移 ≤ 8 px，透明度同变 |
| 风险等级跃迁 | 200 ms | 线性 | 颜色插值一次，不循环闪烁 |
| 事件确认 | 180 ms ×1 | 线性 | 徽标描边闪一次 |
| 视口轨迹 | 逐帧 | — | 由数据驱动，不加 easing（会失真） |
| 主题切换 | 160 ms | 线性 | 仅颜色过渡，无遮罩动画 |

**禁止**：无限脉冲、扫描线、粒子、数字滚动特效、`requestAnimationFrame` 驱动的装饰动画。`prefers-reduced-motion` 下除视口数据外全部关闭。

---

## 8. 双主题实现

- 令牌双份：`:root[data-theme="dark"]` / `:root[data-theme="light"]`，组件只引用语义变量（`--ink-2`、`--r3-soft`），**不出现字面色值**。
- 主题在**样式表之前**由内联脚本写入 `data-theme`（先用 `localStorage.cm-theme`，其次 `prefers-color-scheme`），避免首帧闪烁；这是原型里踩过的坑，落地时必须保留。
- `?static=1`（截图/导出模式）给 `<html>` 加 `.is-static`，禁用全部 transition/animation，保证截图与打印稳定。
- 大屏（3840×2160）单位策略：以 1920 为基准，`rem` 随 `clamp()` 放大 1.35×，线宽保持 1 px（物理像素），字重不变。

---

## 9. 前端技术方案

### 9.1 栈

| 层 | 选择 | 理由 |
| --- | --- | --- |
| 桌面壳 | **Tauri 2**（WebView2） | 安装包 < 10 MB，内存占用低，原生窗口/托盘/单实例/自动更新齐备 |
| UI 框架 | React 18 + TypeScript + Vite | 与现有 `analysis/web` 的纯 JS 相比可获得类型安全；如要最小改动，可继续原生 JS + 模块化 |
| 状态 | Zustand（任务/会话）+ TanStack Query（HTTP） | 区分"实时流"与"请求缓存" |
| 图表 | 自绘 SVG（复盘）+ Canvas（视口） | 不引重型图表库，保证体积与视觉一致性 |
| 样式 | 原生 CSS 变量 + CSS Modules | 令牌直出，无 Tailwind 依赖 |

### 9.2 与现有后端的接口映射

| 页面 | 现有端点 | 备注 |
| --- | --- | --- |
| 顶栏/健康 | `GET /api/health`、`GET /api/system/info` | 6 s 轮询 + WS 心跳 |
| 任务 | `POST /api/jobs`、`GET /api/jobs`、`GET /api/jobs/{id}`、`POST /api/jobs/{id}/stop` | 启动参数来自 `/api/presets` |
| 实时视频 | `GET /api/jobs/{id}/mjpeg` | **主视口底层**：`multipart/x-mixed-replace`，`<img>` 直接显示真实画面；上层透明 canvas 叠加轨迹，按 `frame_id` 对齐 |
| 事件 | `GET /api/jobs/{id}/alerts`、`GET /api/runs/{id}/events` | 事件字段：`event_id / peak_risk_level / peak_risk_name / end_reason` |
| 复盘 | `GET /api/runs/{id}/summary|events|conflicts|speeds|timeline|charts|frame|video` | 图表名走 `charts/{name}` |
| 标定 | `POST /api/calibration/frame|preview|save` | 四点 → 单应（`CalibrationResult.pixel_to_ground`） |
| 产物 | `GET /api/runs/{id}/export/{filename}`、`POST /api/runs/{id}/open-folder` | 导出与打开目录 |
| 观测 | SSE 日志、`/api/jobs/{id}` 的 timings、`/api/tools/scenarios|ablation` | 已有 |

**需要后端新增（前端已按此设计）**

1. `GET /api/jobs/{job_id}/tracks` 或 `WS /api/jobs/{job_id}/stream`
   ```json
   {"frame":1284,"ts":1795000000.123,
    "tracks":[{"id":"V-021","cls":"vehicle","x":1.15,"lat":1.5,"v":12.2,
               "traj":[[0.2,1.5],[0.65,1.5]],"pred":[[1.15,1.5],[2.0,1.5]],
               "risk":3,"ttc":1.4,"boxes":[[812,402,904,528]]}],
    "events":[{"id":"EVT-1042","level":3,"pair":["V-021","P-088"],"ttc":0.86}],
    "timings":{"detect":7.9,"track":1.3,"conflict":0.4,"render":2.5}}
   ```
   平面视口的 `x / lat` 必须来自标定后的**米制坐标**（`analysis/calibration.py` 的 `pixel_to_ground`，即 `H⁻¹` 反投影），不是像素框中心；否则轨迹会随透视漂移。
2. `GET /api/jobs/{job_id}/config` 暴露 `speed_limit / ttc_critical / ttc_caution / horizon / speed_model / conflict_model`，用于顶栏与观测页的"配置指纹"。
3. 事件确认帧计数（`confirm_frames`）随事件下发，界面据此显示"3 f"。

### 9.3 目录结构（前端仓库内）

```
frontend/
├── src-tauri/           # Tauri 配置、sidecar 启动、窗口/托盘/更新
├── src/
│   ├── app/             # 路由、外壳（Rail/TopBar）
│   ├── screens/         # live / events / tracks / calibration / experiments / observatory
│   ├── components/      # §6 组件
│   ├── stage/           # 视口渲染器（坐标、图层、命中测试）
│   ├── lib/             # api、ws、format、units、theme
│   └── styles/          # tokens.css、base.css、print.css
└── public/fonts/        # Inter Tight / IBM Plex Mono 子集（woff2）
```

---

## 10. 打包成 exe

### 10.1 结构

```
CampusMotion.exe (Tauri)
 ├─ WebView2 Runtime（系统自带或 bootstrap 安装）
 ├─ 前端静态资源（内嵌）
 └─ sidecar: python.exe + analysis/（PyInstaller 单目录，非单文件，避免启动解压）
      └─ 监听 127.0.0.1:随机端口，启动时把 {port, token} 写到 stdout 首行
```

- 单实例：Tauri `single-instance` 插件，第二次启动激活已有窗口。
- 关闭行为：窗口关闭 → 托盘常驻；托盘"退出"才终止 sidecar（`taskkill /T` 进程树，防孤儿）。
- 端口与鉴权：sidecar 启动时随机端口 + 一次性 token；前端通过 Tauri 命令拿到 `baseUrl`，所有请求带 `X-CM-Token`。**绝不监听 0.0.0.0**。
- 崩溃恢复：sidecar 退出码非 0 时，托盘提示 + 一键重启；日志写 `%LOCALAPPDATA%/CampusMotion/logs/`。
- 安装包：Tauri NSIS（`perMachine` 可选）。首次启动检测 WebView2，缺失则静默引导安装。
- 体积预期：壳 ≈ 8 MB；Python 运行时 + torch CPU 版是主要体积（若走 GPU 推理，改为连接现有服务的"瘦客户端"模式，壳 < 15 MB）。
- 签名与更新：EV 代码签名证书；`tauri-plugin-updater` 指向内网静态目录，签名公钥内置。

### 10.2 两种部署形态（都要支持）

| 形态 | 适用 | 前端差异 |
| --- | --- | --- |
| 一体化 | 单机演示 / 答辩 | sidecar 内置，全部本地 |
| 瘦客户端 | 机房已有 GPU 服务器 | 连接远端 `http://host:port`，登录页输入地址 + 令牌，其余一致 |

---

## 11. 实施路线

| 阶段 | 内容 | 验收 |
| --- | --- | --- |
| P0 令牌与外壳（2 天） | tokens.css 双主题、Rail/TopBar/Panel/Kpi、静态占位 | 六屏骨架可切换主题，无 FOUC |
| P1 视口（5 天） | 坐标系、图层、轨迹/预测/走廊、状态机、60 fps | 用录制数据回放 26.5 m 场景，标签不重叠，1:100 比例准确 |
| P2 数据接入（4 天） | `/tracks` WS、事件流、断线重连、环形缓冲 | 断网 10 s 恢复后轨迹连续，不掉帧告警 |
| P3 复盘与图表（4 天） | 事件列表、双图、平面重构、产物 | 与 `conflicts.jsonl` 数值一致（误差 0） |
| P4 标定与实验（4 天） | 四点拾取、RMSE 反馈、运行矩阵 | 标定 RMSE 与后端一致 |
| P5 打包（3 天） | Tauri、sidecar、托盘、单实例、NSIS | 纯净 Win10/11 安装即用，退出无残留进程 |
| P6 打磨（3 天） | 键盘操作、空态/错误态、大屏 4K、打印 | 键盘全流程可用；4K 下不虚 |

**明确不做**：移动端适配、3D 场景、语音播报界面、可配置仪表盘（拖拽布局）。

---

## 12. 交付物

| 文件 | 说明 |
| --- | --- |
| `docs/design/UI-DESIGN.md` | 本方案 |
| `docs/design/design-tokens.json` | 双主题令牌（可直接生成 CSS 变量） |
| `docs/design/prototype/index.html` | 可交互原型（`?theme=light|dark&screen=live|events|observatory&static=1`） |
| `docs/design/prototype/styles.css` | 令牌 + 组件样式（1270 行） |
| `docs/design/prototype/app.js` | 视口渲染器与页面交互（1205 行） |
| `docs/design/prototype/screenshots/*.png` | 1920×1080 六张基准截图 |

本地查看：直接双击 `prototype/index.html`；截图复核：`msedge --headless=new --window-size=1920,1080 --screenshot=out.png "file:///.../index.html?static=1&theme=dark&screen=live"`。

---

## 附：与"禁止项"的对照

| 常见"科技风"手法 | 本方案的处理 |
| --- | --- |
| 霓虹发光边框 | 无；靠 1 px 线与底色差 |
| 大面积渐变 | 无；仅 8% 以内的风险填充 |
| 圆角玻璃卡片 + 投影 | 14 px 圆角面板，无阴影、无玻璃质感 |
| 动态粒子/扫描线 | 无；运动只来自数据 |
| emoji 图标 | 无；1.25 px 线性图标 |
| 满屏红色告警 | 只染涉事对象与走廊，最多两条 |
| 装饰性插画/3D 工厂 | 无；平面图与坐标即视觉主体 |

---

## 13. 设计语言 v2 修订（字体、浅色对比、组件栈）

> 本节覆盖 §2.1 色板、§2.4 材质、§3 字体；其余章节不变。可执行样张：`specimen/index.html`（`?theme=light|dark&static=1`），对应截图 `specimen/specimen-light.png`、`specimen/specimen-dark.png`；机器可读令牌：`design-tokens.json`（v2.0.0）。

### 13.1 字体选型

| 角色 | 字体 | 理由 | 许可 |
| --- | --- | --- | --- |
| 中文主字 | **MiSans** 400 / 500 / 600 | 字面窄、笔画均匀、重心居中，现代中性，不像政务字体；比思源黑体少一分"文档感"，比雅黑少一分"XP 感" | 小米字库许可：免费商用，**须在软件中注明使用 MiSans**，禁止改编与单独再分发字体文件 |
| 拉丁与数字 | **Geist**（可变字重） | 几何无衬线，数字等宽，与 MiSans 的中性气质一致；shadcn 4.x 默认字体就是 Geist | SIL OFL 1.1，可随安装包分发 |
| 兜底 | Noto Sans SC → PingFang SC → Microsoft YaHei UI → system-ui | Windows 缺字兜底，避免回落到宋体 | Noto Sans SC：SIL OFL 1.1 |

**合规处置**：把 MiSans 打进 exe 属于"随软件分发字体副本"，与协议第 3 条有张力。两条路径，二选一：
- A（推荐，零风险）：随包字体用 **Noto Sans SC**（OFL），MiSans 作为"已安装则优先"的候选，`font-family` 顺序不变；
- B（更好看）：随包 MiSans，并在"关于"页写明"本软件使用 MiSans 字体"，法务复核后执行。

**排印规则**
- 中文 `letter-spacing: 0`，不加宽、不倾斜、不做全大写。
- 英文大写只用于 10–11 px 的微型标签（`TTC`、`CAM-02`），且中文标签始终在前（"最小 TTC"而不是"MIN TTC"）。
- 所有数字 `font-variant-numeric: tabular-nums`，指标数字用 Geist，单位用中文字体降到 `ink-3`。
- 正文 14 px 起，不再出现 9–10 px 的正文（v1 的字过小是主要问题）。

### 13.2 字阶

| 档位 | 字号 / 行高 | 字重 | 字距 | 用途 |
| --- | --- | --- | --- | --- |
| Display | 32 / 40 | 600 | -0.01em | 页面主标题（"实时轨迹视口"） |
| H1 | 22 / 30 | 600 | 0 | 区块标题（"事件复盘"） |
| H2 | 16 / 24 | 600 | 0 | 面板标题 |
| Body | 14 / 22 | 400 | 0 | 正文、说明 |
| Body-S | 13 / 20 | 400 | 0 | 表格单元格、次要说明 |
| Label | 12 / 18 | 500 | 0 | 标签、字段名 |
| Caption | 11 / 16 | 500 | 0.01em | 注脚、单位说明 |
| Metric | 32 / 38 | 500 | -0.02em | KPI 数值（Geist，tabular） |

行高统一取 1.4–1.6 倍，标题 1.25 倍；层级靠**字号 + 字重 + 明度**三件事，不靠颜色。

### 13.3 色板与对比度

| 令牌 | 浅色 | 深色 | 说明 |
| --- | --- | --- | --- |
| `canvas` | `#F4F4F1` | `#0B0C0D` | 页面底，浅色同比 v1 压暗一档，避免"太亮" |
| `surface` | `#FFFFFF` | `#131517` | 面板 |
| `surface-2` | `#FAFAF7` | `#191C1E` | 次级面、悬停行 |
| `line` | `#E6E6E0` | `#24282B` | 分隔线 |
| `line-strong` | `#D5D5CD` | `#33383B` | 输入框、图框 |
| `ink` | `#17191A` | `#ECEFEA` | 主文字（17.8 : 1 / 15.8 : 1） |
| `ink-2` | `#5A6061` | `#A6ACAE` | 次文字（6.7 : 1 / 8.0 : 1） |
| `ink-3` | `#8C9193` | `#767D80` | 辅助（仅图形与非必要信息） |
| `accent` | `#C9D42B` | `#DCE63F` | 只做填充（按钮、选中、LIVE），配 `accent-ink` |
| `risk-3` | `#B3302B` | `#F0615A` | L3 临界（6.2 : 1 / 5.7 : 1） |
| `risk-2` | `#A9540E` | `#E8933B` | L2 注意（5.3 : 1 / 7.6 : 1） |
| `risk-1` | `#7E5F10` | `#D9B44A` | L1 超速（6.0 : 1 / 9.2 : 1） |
| `ok` | `#1F7A4D` | `#4CC38A` | 仅表示系统健康，不参与风险语义 |

规则：
1. 一屏只有三个语义色相——**强调（黄绿）**、**风险（红/橙/黄）**、**健康（绿）**，其余全是中性灰阶。
2. 风险色只在涉事对象、风险标签、冲突几何上出现；列表整行不上色。
3. 浅色模式不做纯白页面（`#FFFFFF` 只给卡片），深色模式不做纯黑页面（`#0B0C0D` 而非 `#000`）。
4. 所有正文对比度 ≥ 4.5 : 1，图形标记 ≥ 3 : 1。

### 13.4 圆角、描边与阴影

| 元素 | 圆角 | 边线 | 阴影 |
| --- | --- | --- | --- |
| 面板 / 卡片 | 14 px | 1 px `line` | 浅色 `0 1px 2px rgba(23,25,26,.05)`；深色无 |
| 输入框 / 下拉 | 10 px | 1 px `line-strong` | 无 |
| 按钮 | 8 px | 主按钮无边线；次按钮 1 px | 无 |
| 标签 / 徽标 | 6 px（胶囊态 999） | 1 px 同色系 12% | 无 |
| 浮层 / 菜单 | 12 px | 1 px `line` | `0 6px 16px -8px rgba(23,25,26,.12)` |

间距仍按 4 的倍数，面板内边距 20–28 px（比 v1 的 14–16 px 更松），元素间距 8 / 12 / 16。

### 13.5 图标

Lucide（ISC 许可，可商用），线性风格，`stroke-width` 1.5，尺寸 16 / 20 px，颜色继承文字色。

| 位置 | 图标 |
| --- | --- |
| 主导航 | `layout-dashboard` 总控 · `route` 轨迹 · `triangle-alert` 事件 · `sliders-horizontal` 标定 · `flask-conical` 实验 · `activity` 观测 |
| 状态 | `cctv` 摄像头 · `gauge` 速度 · `timer` 时延/TTC · `radio` 实时流 |
| 动作 | `search` · `download` · `folder-open` · `play` |
| 界面 | `sun` / `moon` 主题 · `filter` · `chevron-down` |

不用彩色图标、不用填充图标、不用 emoji。

### 13.6 组件栈结论（实测）

**shadcn：可用，推荐采用。** 在 Windows + Node 24.21 + pnpm 12.4 上完整跑通：

| 项 | 实测结果 |
| --- | --- |
| 工程 | `pnpm create vite` → React 19.3.1 / Vite 8.4.0 / TypeScript 7.0.2 |
| 样式 | Tailwind CSS 4.3.5 + `@tailwindcss/vite` |
| CLI | `shadcn@4.23.1`，`init -d -y` 通过，写入 `components.json`、`src/index.css`、`lib/utils.ts` |
| 组件底座 | 新默认样式 `base-nova`，基于 **Base UI**（`@base-ui/react@1.9.0`），不是 Radix |
| 图标 | `lucide-react@1.82.0`（registry 默认 iconLibrary 就是 lucide） |
| 字体 | 模板默认塞入 `@fontsource-variable/geist`，与 §13.1 的选择一致 |
| 组件安装 | `add button table tabs tooltip select` 全部成功 |
| 构建 | `pnpm build` 通过：JS 222 kB / CSS 44 kB（gzip 69 kB / 8.3 kB） |

三个必须知道的坑：
1. **TypeScript 7 移除了 `baseUrl`**，别名只能用 `"paths": { "@/*": ["./src/*"] }`（相对 tsconfig），shadcn 预检不会报，`tsc -b` 会报 `TS5102`。
2. Vite 8 对 `__dirname` 有弃用警告，`vite.config.ts` 里改用 `import.meta.dirname`。
3. npm registry 在本机很慢（单请求 10–12 s），装 Tailwind 用了 4 分钟；建议配镜像或提前缓存。

**Material 3：不作为组件库。** `m3.material.io/develop` 与 `/develop/web` 整页由前端渲染，抓不到可读规范正文；实现层 `@material/web` 是 Lit 组件，与 React + shadcn 并行意味着两套状态与样式体系。M3 的 tonal palette、胶囊形大按钮、"动效优先"的气质与本方案的克制工程感冲突。只借三点：state layer 的透明度档位、8 px 栅格、无障碍对比要求。

**落地方式**：`shadcn` 只提供行为与可访问性，视觉一律由本方案的令牌覆盖——把 §13.3 的颜色写进 `src/index.css` 的 `:root` / `.dark`，`@theme inline` 里映射到 `--color-*`；组件源码保持原样，不 fork、不魔改，升级只跑 `shadcn add` 覆盖。

### 13.7 对原型的改动清单（待执行）

1. 令牌替换：§13.3 颜色、§13.4 圆角与阴影、§13.2 字阶，替换 `prototype/styles.css` 与 `design-tokens.json`。
2. 主视口改为"视频 + 叠加层"：底层就是 `GET /api/jobs/{id}/mjpeg` 的 MJPEG 流（`<img>`，浏览器原生多段流解码，无需 MSE/HLS，延迟一帧），上层透明 canvas 只画轨迹、预测、走廊、标签，按响应头的 `frame_id` 逐帧对齐；删除平面图、比例尺、米尺。
3. 字号整体上调一档，删除 9–10 px 正文；中英文层级改为"中文主、英文辅"。
4. 浅色模式压暗（canvas `#F4F4F1`），面板进白，边线减淡。
5. 组件层迁移到 React + Vite + Tailwind + shadcn（与 exe 打包共用一套构建）。
6. 以 `screens/screen-dark.png` 为验收基线：版面、字阶、圆角、叠加层画法与它一致。

### 13.8 实景样张（v3 定稿）

`screens/screen-dark.png` 是把 §13.1–§13.6 落到"真正该出现的画面"上的 1920×1080 实景图：MJPEG 视频底层取自仓库 `data/demo_videos/MOT17-04-SDP-raw.mp4` 的夜间人车混行帧，叠加层按视频像素坐标系绘制（cover 映射），目标框用四角括号 + 黑边衬底以适配任何画面，L3 走廊为 14% 填充梯形。复现方式见 `screens/README.md`。

### 13.9 第一步落地：监测台孤岛（进行中）

把 §13.1–§13.8 的语言搬到已在主干的 React 孤岛（`analysis/web/next/monitor.*`，源码在 `_probe_shadcn/app/src/monitor`），完成的是"看得见的一层"：

| 位置 | 改动 |
| --- | --- |
| `src/index.css` | 追加 v3 令牌（`--cm-*`）并在 `#monitor-react-root.dark` 下覆盖 shadcn 的 `--background/--card/--muted/--border/--ring/--radius`；新增 `.cm-chip` `.cm-dot` `.cm-r0..3` `.cm-neutral` `.cm-live` `.cm-ok` `.cm-eyebrow` `.cm-num` |
| `MonitorPanel.tsx` | 卡片 14 px 圆角 + 52 px 行高头部（图标 · 实时监测 · Live Monitor · jobId · LIVE 胶囊 · 状态下拉）+ 四格指标条（在途目标 / 最大车速 / 最小 TTC / 最高风险）+ 62/38 视口与表格 + 页脚数据源 |
| `VideoStage.tsx` | 视频 `object-cover` 铺满，四角定位框、上下渐变压暗、左上半透明通道牌（LIVE FRAME / WS·JPEG·MJPEG）、左下连接+帧率、右下帧号时间戳、无帧时"等待首帧" |
| `TracksTable.tsx` | 9 px 大写字距表头、34 px 行高、编号 `V-021 / P-088`、风险用 `cm-chip` + 中文等级、等宽数字 |
| `format.ts` / `data.ts` | 新增 `trackLabel()` 与 `riskLabel()`，风险色class改为 `--cm-*` |

验收：`docs/design/island-preview/island-1.png`（1440×640），桩服务把真实构建产物挂起来、用真实帧推 MJPEG、用合成快照驱动表格。

尚未做（下一步）：①后端烧录层配色仍是旧青色 + 英文标签（`analysis/visualization.py:105` 的 `COLOR_SAFE/SPEEDING/CAUTION/CRITICAL/ZONE`、`pipeline.py:876` 的 OBB 色 `(0,220,180)`），这是视频里真正的"检测框"外观；②孤岛源码搬进仓库并纳入构建说明。

### 13.10 烧录层（视频里的检测框）对齐 v3

视频里的框、轨迹、看板是后端烧进 JPEG 的，这才是操作员真正盯着看的那一层，因此也必须服从同一套语言：颜色只承载风险，其余全部中性。

| 项 | 旧 | 新 |
| --- | --- | --- |
| 调色板 | 荧光绿 `(50,205,50)` / 亮黄 `(0,215,255)` / 橙 `(0,140,255)` / 纯红 `(0,0,255)` / 天蓝标定区 | `#767d80` 中性灰 / `#d9b44a` / `#e8933b` / `#f0615a`；标定区 `#5f686b`，与 `design-tokens.json` 同源 |
| 检测框 | 2 px 纯色实边 | 3 px 近黑衬底 + 1 px 风险色，任何背景都可读 |
| 标签 | `ID:21 VEHICLE \| 21.6 km/h [COLLISION ALERT!]` 深字亮底 | `V-021  21.6 KM/H  L3!` 近黑底 + 1 px 风险色边 + 左侧 2 px 色条 + 浅色等宽字；编号前缀与前端表格一致（V/P/B/T） |
| 顶部看板 | 整条高饱和色块 + 白字 | 近黑压暗条 + 底部 2 px 风险色线 + 浅色字，风险只用一根线表达 |
| 轨迹 | 正常绿、L2 橙、L3 红 | 无冲突中性灰，只有 L2/L3 上色 |
| 冲突连线 | 2 px 实线 | 1 px 虚线（段长 12 px、间隔 10 px） |
| 靶标 | 半径 14/4 双实心圈 | 半径 13，黑衬底 + 1 px 风险色环 + 3 px 圆心 |

约束：`cv2.putText` 只有 Hershey 字体，中文进不了画面，所有标签一律 ASCII；数量指标（TTC/MTTC/DRAC/PET/概率）与 `[VRU]` 标记保持原样，因为下游测试与文档都在引用它们。

### 14 启动动效（WebView2 启动序列）

规范：`specimen/launch.html`（可交互，`?t=毫秒&freeze` 可定格任意一帧），分镜图 `specimen/launch-storyboard.png`，总时长 **1600 ms**，60 fps。

**原则**

1. 不做 Logo 动画，不做加载百分比：启动动画只负责"交接"——把用户从空窗交给首屏，交接完立刻消失。
2. 每一段只做一件事：铺底 → 品牌落位 → 自检行 → 骨架 → 内容 → 首帧。
3. 只用不透明度、位移（≤8 px）、缩放（≤3%）与字距，不用旋转、模糊、弹跳、光效。
4. 首帧之前画面里出现的每一个数字都必须是真实值或占位 `0`，不许出现假进度条。
5. `prefers-reduced-motion` 下整段压成 120 ms 的两次淡入，其余直接跳到终态。

**时间线**

| 时间 | 画面 | 动作 | 缓动 |
| --- | --- | --- | --- |
| 0–320 | 空场 | 1 px 发丝线从中线向两侧展开，露出画布 `#0b0c0d` | e-out 320 |
| 120–600 | 品牌块 | 26 px 方块落位（scale 0.92→1）；字标字距 0.42 em → 0.14 em；副标淡入 | e-out 480 |
| 360–760 | 自检行 | 左下三行等宽状态逐行出现（步进 80 ms），尾值右对齐：`analysis service`、`calibration RMSE 0.42 px`、`camera CAM-02 25 fps` | e-std 180 |
| 760–1160 | 骨架 | 侧栏 / 顶栏 / 五格 KPI / 两块面板依次描边落位（步进 40 ms，位移 8 px） | e-out 280 |
| 980–1300 | 内容 | 骨架填充为真实内容；KPI 与风险阶梯数字 rAF 滚动，`tabular-nums` 不抖动 | 数字 320 e-out |
| 1160–1600 | 首帧 | 视频 scale 1.03→1.00、透明度 0→1；LIVE 点开始呼吸（1.8 s） | e-std 440 |

**工程约束（WebView2 特有）**

- 白闪防护：窗口创建即设 `backgroundColor = #0b0c0d`（Tauri `windows[].backgroundColor` / WinForms `Form.BackColor`），HTML 的 `<html>` 底色同一个值，启动动画只是在这块底色上做加法。
- 不等数据：启动动画与 `GET /api/health`、首次 `/tracks` 并行，谁先到谁先填；超过 1600 ms 未就绪则停在骨架态并显示"等待分析服务"，不转圈。
- 只播一次：同一次进程生命周期内不重播（路由切换、任务切换都不触发）；重播只存在于演示页。
- 与孤岛的关系：启动动画是宿主页面（`analysis/web/index.html`）的职责，孤岛只负责自己的骨架与首帧淡入，避免两套动画打架。
