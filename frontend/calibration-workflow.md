# Calibration.html 工作流分析

## 文件组成

校准流程由以下文件协同完成：

| 文件 | 职责 |
|---|---|
| `calibration.html` | 页面结构：canvas、9 个校准点按钮、帮助模态框、导航栏 |
| `js/main.js` | 全局初始化：启动 WebGazer、配置回归模型与卡尔曼滤波 |
| `js/calibration.js` | 校准核心逻辑：校准点点击、进度追踪、流程控制 |
| `js/precision_calculation.js` | 精度计算：根据 50 个采样点算出百分比精度 |
| `js/precision_store_points.js` | 采样开关：控制是否记录预测点用于精度计算 |
| `js/resize_canvas.js` | Canvas 自适应：窗口 resize 时重设画布尺寸 |

---

## 完整工作流（按时间线）

### 阶段 1：页面加载与初始化（`window.onload`）

**入口：** `main.js:1` 中的 `window.onload` 和 `calibration.js:145` 中的 `window.addEventListener('load', docLoad)`

两者并行触发：

#### 1a. WebGazer 初始化（`main.js`）

1. 设置回归模型为 `ridge`（岭回归）
2. 注册空的 GazeListener（仅占位，不处理预测数据）
3. 调用 `saveDataAcrossSessions(true)` —— 数据持久化到 localStorage
4. 调用 `webgazer.begin()` 启动摄像头和追踪
5. 开启视频预览（`showVideoPreview(true)`）
6. 开启预测点显示（`showPredictionPoints(true)`）
7. 开启卡尔曼滤波（`applyKalmanFilter(true)`）
8. 将 canvas 设为全屏、fixed 定位

#### 1b. 页面 UI 初始化（`calibration.js` 中的 `docLoad()`）

1. 调用 `ClearCanvas()` 清空 canvas 并隐藏所有校准点
2. 调用 `helpModalShow()` 弹出帮助模态框
3. 为 9 个 `.Calibration` 按钮绑定 `click` 事件监听器

**帮助模态框有两个按钮：**
- "Close & load saved model"：直接关闭，使用 localStorage 中已有的校准数据
- "Calibrate"：调用 `Restart()`，进入完整校准流程

---

### 阶段 2：校准启动（用户点击 "Calibrate" 或 "Recalibrate"）

**函数调用链：** `Restart()` → `PopUpInstruction()`

#### `Restart()`（`main.js:39`）
1. 将导航栏 Accuracy 文字重置为 "Not yet Calibrated"
2. 调用 `webgazer.clearData()` 清空之前的校准数据
3. 调用 `ClearCalibration()` 重置所有校准点按钮状态
4. 调用 `PopUpInstruction()`

#### `ClearCalibration()`（`calibration.js:161`）
- 将所有校准点按钮恢复为红色、0.2 透明度、移除 disabled 属性
- 重置 `CalibrationPoints = {}` 和 `PointCalibrate = 0`

#### `PopUpInstruction()`（`calibration.js:21`）
- 清空 canvas
- 弹出 sweetalert 提示框，说明校准规则：
  > "请依次点击屏幕上的 9 个点，每个点需点击 5 次直到变黄"
- 用户确认后调用 `ShowCalibrationPoint()`

---

### 阶段 3：九点校准（核心循环）

#### `ShowCalibrationPoint()`（`calibration.js:150`）
- 显示全部 9 个校准点（`.Calibration` 按钮）
- **隐藏正中间的点（Pt5）**——它最后才出现

#### 校准点布局

9 个点通过 CSS 类 `.Calibration` 定位为 3×3 网格，对应屏幕的九个方位：

```
Pt1（左上）  Pt2（中上）  Pt3（右上）
Pt4（左中）  Pt5（正中）  Pt6（右中）
Pt7（左下）  Pt8（中下）  Pt9（右下）
```

#### 点击处理：`calPointClick(node)`（`calibration.js:89`）

每次点击一个校准点时：

1. **计数累加**：`CalibrationPoints[id]++`（初始为 0，每次点击 +1）
2. **视觉反馈**：透明度随点击次数线性增加（`0.2 × 次数 + 0.2`），从 0.4 → 0.6 → 0.8 → 1.0
3. **完成判定**：当某点被点击 5 次时：
   - 背景色变为黄色
   - 按钮被禁用（`disabled`）
   - 全局计数器 `PointCalibrate++`
4. **Pt5 解锁**：当 `PointCalibrate == 8`（即除 Pt5 外的 8 个点都完成），显示中间点 Pt5
5. **校准完成**：当 `PointCalibrate >= 9`（所有 9 个点都完成 5 次点击）：
   - 隐藏所有校准点
   - 重新显示 Pt5（作为精度测试的注视目标）
   - 清空 canvas
   - 调用 `calcAccuracy()`

---

### 阶段 4：精度测量（`calcAccuracy()`）

**函数：** `calibration.js:45`

1. 弹出 sweetalert 提示：
   > "请勿移动鼠标，注视中心点 5 秒，以计算预测精度"
2. 用户确认后：
   - 调用 `store_points_variable()` → 设置 `webgazer.params.storingPoints = true`，开始记录所有预测点
   - `sleep(5000)` 等待 5 秒，期间 WebGazer 持续产生并存储预测坐标
   - 调用 `stop_storing_points_variable()` → 停止记录
3. 调用 `webgazer.getStoredPoints()` 获取过去 50 个预测点（`[x50[], y50[]]`）
4. 调用 `calculatePrecision(past50)` 计算精度

#### 精度计算算法（`precision_calculation.js`）

核心思想：计算 50 个预测点与屏幕中心的距离，距离越近精度越高。

```
对每个预测点：
  distance = sqrt((centerX - predX)² + (centerY - predY)²)
  
  如果 distance ≤ halfWindowHeight：
    precision = 100 - (distance / halfWindowHeight × 100)
  如果 distance > halfWindowHeight：
    precision = 0
  如果 distance < 0（不可能发生）：
    precision = 100

最终精度 = 50 个点的 precision 平均值，四舍五入取整
```

精度以窗口高度的一半作为"0% 精度"的基准距离——预测点偏离中心超过半个屏幕高度时，精度计为 0%。

5. 将精度百分比显示在导航栏：`"Accuracy | XX%"`
6. 弹出结果框，提供两个选项：
   - **确认**：调用 `ClearCanvas()`，校准完成，系统进入正常使用状态
   - **Recalibrate**：重置 Accuracy 文字、清空数据、重置校准点、重新开始校准

---

### 阶段 5：运行状态

校准完成后，WebGazer 持续运行：

- 预测点在 canvas 上实时显示
- 视频预览显示人脸位置反馈
- 用户可通过导航栏：
  - 查看当前精度百分比
  - 点击 "Recalibrate" 重新校准
  - 点击 "Toggle Kalman Filter" 开关卡尔曼滤波
- 页面关闭时触发 `window.onbeforeunload`，调用 `webgazer.end()` 释放资源

---

## 状态机总结

```
页面加载
  │
  ├─ WebGazer 初始化（摄像头、回归模型、滤波）
  └─ UI 初始化（显示帮助模态框）
        │
        ├─ "Close & load saved model" → 使用已有数据直接进入运行状态
        │
        └─ "Calibrate" → Restart()
              │
              ▼
        弹出校准说明 → 确认
              │
              ▼
        显示 8 个校准点（Pt5 隐藏）
              │
              ▼
        用户逐一点击每个点 ×5 次
        （每点完成变黄，Pt5 在第 8 个点完成后出现）
              │
              ▼
        9 点全部完成 → calcAccuracy()
              │
              ▼
        注视中心点 5 秒（采样 50 个预测点）
              │
              ▼
        计算并显示精度百分比
              │
              ├─ 确认 → 进入运行状态
              └─ Recalibrate → 回到校准说明
```

## 关键全局变量

| 变量 | 作用 |
|---|---|
| `PointCalibrate` | 已完成校准的点数计数（0-9） |
| `CalibrationPoints` | 对象，记录每个点的点击次数 `{Pt1: 5, Pt2: 3, ...}` |
| `webgazer.params.storingPoints` | 是否正在存储预测点用于精度计算 |

## 数据流向

```
WebGazer 摄像头输入
  → 人脸检测 + 眼睛追踪
  → 回归模型（ridge）将眼部特征映射到屏幕坐标
  → 卡尔曼滤波平滑
  → 输出预测坐标 (x, y)
  → 如果 storingPoints = true，存入内部缓冲区
  → getStoredPoints() 返回最近 50 个点用于精度计算
```

校准数据（眼部特征 → 屏幕坐标的映射参数）通过 `saveDataAcrossSessions(true)` 持久化到 localStorage，页面刷新后可复用。
