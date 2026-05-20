# 随机点校准页面设计方案

## Context

基于现有的 `calibration.html` 九点固定校准流程，重新设计为：随机生成 50 个校准点，每个点点击一次即采样并消失，校准完成后采集 3 秒眼动数据并保存。回归模型继续使用 ridge。

## 可行性分析

**ridge 回归完全兼容。** `webgazer.recordScreenPosition(x, y, 'click')` 是通用的校准采样 API，它将当前眼部特征向量与屏幕坐标配对存入回归模型。回归模型不关心坐标来源是固定九点还是随机位置——只要有足够的 (眼部特征, 屏幕坐标) 样本对即可训练。随机点位如果覆盖屏幕各区域，理论上比 9 点 × 5 次重复的覆盖更均匀。

**关键约束：** `recordScreenPosition` 使用的是最近一帧动画循环中提取的 `latestEyeFeatures`，与点击事件并非精确同步。这是 WebGazer 的固有设计，与原始九点校准行为一致。

**数据窗口限制：** 点击数据 DataWindow 最大为 50。50 次随机点点击刚好填满窗口，旧数据会被新数据覆盖，符合预期。

---

## 设计方案

### 新增文件

| 文件 | 职责 |
|---|---|
| `www/random-calibration.html` | 新校准页面：canvas、动态校准点容器、进度条导航栏、帮助模态框 |
| `www/js/random_calibration.js` | 核心逻辑：随机点生成、点击采样、进度管理、3 秒数据采集与保存 |

### 不修改现有文件

完全独立的新页面，不影响 `calibration.html` 及其 JS。

---

## 详细设计

### 1. HTML 结构（`random-calibration.html`）

```
├── canvas#plotting_canvas          — 预测点可视化（同原版）
├── nav#webgazerNavbar              — 顶部导航栏
│   ├── li#Progress                 — 显示 "已采样: 0/50"
│   ├── li "Recalibrate"            — 重新开始
│   └── li "Toggle Kalman Filter"   — 开关滤波
├── div#calibrationContainer        — 动态校准点的父容器
├── div#helpModal                   — 帮助说明模态框
└── div#dataModal                   — 数据采集完成后的结果展示/下载模态框
```

参考 `calibration.html` 的布局，但移除固定的 9 个 `<input class="Calibration">` 按钮，改用 JavaScript 动态创建校准点元素。

### 2. JavaScript 核心逻辑（`random-calibration.js`）

#### 2.1 初始化阶段

```
window.onload:
  1. 初始化 WebGazer（同 main.js）:
     - setRegression('ridge')
     - saveDataAcrossSessions(true)
     - begin()
     - showVideoPreview(true)
     - showPredictionPoints(true)
     - applyKalmanFilter(true)
  2. 设置 canvas 为全屏 fixed
  3. 调用 webgazer.removeMouseEventListeners()  // 禁用默认的全局 click/mousemove 采样
  4. 显示帮助模态框（说明 50 次点击 + 3 秒数据采集流程）
  5. 用户点击 "开始校准" → startCalibration()
```

**关键：** 必须调用 `removeMouseEventListeners()` 禁用 WebGazer 默认的 document-level 点击监听，改为手动调用 `recordScreenPosition`，确保每次点击只产生一次采样。

#### 2.2 校准循环

```
全局状态:
  sampleCount = 0           // 已采样次数
  totalSamples = 50         // 目标采样数
  currentPoint = null       // 当前显示的校准点 DOM 元素

startCalibration():
  1. webgazer.clearData()   // 清空旧校准数据
  2. sampleCount = 0
  3. updateProgress()
  4. showNextPoint()

showNextPoint():
  1. 移除 currentPoint（如果存在）
  2. 如果 sampleCount >= 50:
     → startDataCollection()
     return
  3. 生成随机位置 (x, y)，要求:
     - x: [max(80, pointSize), window.innerWidth - max(80, pointSize)]
     - y: [max(120, navbarHeight + pointSize), window.innerHeight - max(80, pointSize)]
       避开顶部导航栏区域
  4. 创建 DOM 元素: 圆形按钮，直径 ~30px，红色半透明
  5. 定位到 (x, y)，position: fixed
  6. 绑定 click 事件 → onPointClick(x, y)
  7. currentPoint = 该元素
  8. 追加到 #calibrationContainer
```

#### 2.3 点击采样

```
onPointClick(x, y):
  1. webgazer.recordScreenPosition(x, y, 'click')  // 手动采样
  2. sampleCount++
  3. updateProgress()  // 更新导航栏显示
  4. 视觉反馈: 当前点闪烁绿色 200ms
  5. 移除当前点 DOM 元素
  6. 短暂延迟 200ms 后调用 showNextPoint()  // 给用户反应时间
```

**空间覆盖策略：** 纯均匀随机分布即可（`Math.random()`），50 个点在大屏幕上自然均匀分布。如需确保覆盖，可将屏幕分为 5×10 网格，每个格子内放置一个随机点，保证空间不聚集。

#### 2.4 数据采集阶段（校准完成后）

```
startDataCollection():
  1. 隐藏所有校准点，显示屏幕中央固定点（绿色大圆点）
  2. 弹出提示: "校准完成！请注视中心点，3 秒后将自动采集眼动数据并保存"
  3. 短暂倒计时 1 秒后开始

  collectedData = []  // {timestamp, x, y}[]

  4. 使用 webgazer.setGazeListener() 注册临时监听器:
     - 每帧将 {timestamp: performance.now(), x: data.x, y: data.y} 推入 collectedData

  5. setTimeout 3000ms 后:
     a. webgazer.clearGazeListener()  // 移除临时监听
     b. saveData(collectedData)
     c. 显示数据采集结果模态框

saveData(data):
  1. 构造 JSON 对象:
     {
       timestamp: ISO 日期字符串,
       sampleCount: data.length,
       duration: "3s",
       dataPoints: [{t, x, y}, ...]
     }
  2. 触发浏览器下载（Blob + URL.createObjectURL + 自动点击 <a>）
     文件名: eye_data_YYYYMMDD_HHmmss.json
  3. 同时在控制台打印数据摘要（前 5 条 + 总条数）
```

#### 2.5 辅助函数

```
updateProgress():
  导航栏文字更新为 "已采样: {sampleCount}/50"

Restart():
  同原版: 清空数据、重置状态、显示帮助模态框

generateRandomPosition():
  margin_x = 80
  margin_y = 120  // 避开顶部导航栏
  x = margin_x + Math.random() * (window.innerWidth - 2 * margin_x)
  y = margin_y + Math.random() * (window.innerHeight - 2 * margin_y)
  return {x, y}
```

---

## 完整状态机

```
页面加载
  │
  ├─ WebGazer 初始化 (ridge, 视频, 滤波)
  ├─ 移除默认鼠标监听器
  └─ 显示帮助模态框
        │
        └─ "开始校准" → startCalibration()
              │
              ▼
        清空旧数据, sampleCount = 0
              │
              ▼
        ┌─ 生成随机点 → 显示 → 等待点击 ─┐
        │                                  │
        │  点击 → recordScreenPosition     │
        │       → sampleCount++            │
        │       → 移除点                   │
        │       → sampleCount < 50? ──Yes──┘
        │              │
        │             No
        ▼              ▼
  sampleCount >= 50
        │
        ▼
  显示中央注视点 + 倒计时
  注册 gazeListener → 采集 3 秒数据
        │
        ▼
  清除 gazeListener
  数据序列化为 JSON → 触发下载
  显示结果模态框（数据点数、下载确认）
```

---

## 与原版的差异对比

| 维度 | 原版 (calibration.html) | 新版 (random-calibration.html) |
|---|---|---|
| 校准点数 | 9 个固定位置 | 50 个随机位置 |
| 每点点击次数 | 5 次 | 1 次 |
| 总点击次数 | 45 | 50 |
| 鼠标事件监听 | 依赖 WebGazer 默认全局监听 | 移除默认监听，手动调用 API |
| 采样 API | 隐式（click 冒泡 → document listener） | 显式（`recordScreenPosition`） |
| 校准后数据采集 | 5 秒精度测量（仅显示百分比） | 3 秒眼动数据采集 + JSON 下载 |
| 回归模型 | ridge | ridge（不变） |
| 空间覆盖 | 固定 3×3 网格 | 均匀随机（覆盖更全面） |

---

## 验证方案

1. 在浏览器中打开 `random-calibration.html`
2. 确认 WebGazer 初始化成功（摄像头开启、视频预览显示、预测点移动）
3. 点击 "开始校准"，验证随机点依次出现（位置不重复、不超出屏幕边缘）
4. 逐个点击 50 个点，确认：
   - 点击后点立即消失
   - 进度条正确更新
   - 预测点跟随视线移动
5. 第 50 个点点击后，确认自动进入 3 秒数据采集
6. 3 秒后，确认 JSON 文件自动下载
7. 解压 JSON 验证：包含正确的时间戳、数据点数量、x/y 坐标
8. 点击 "Recalibrate" 验证重新开始流程
