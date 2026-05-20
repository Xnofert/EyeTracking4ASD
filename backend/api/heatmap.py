"""坐标 → 显著性热力图生成模块。

将原始眼动轨迹坐标点转换为显著性热力图，处理流程与训练数据生成脚本
scripts/csv2sal.py 保持一致：

  1. 距离阈值 I-VT 注视点提取（等价于 csv2sal 的 CSV 注视点输入）
  2. duration_weight 累加 + Gaussian 模糊（复用 csv2sal build_saliency 的逻辑）
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


DISTANCE_THRESHOLD = 35  # 注视/扫视判定像素距离阈值（约 1° 视角）
SIGMA = 25               # 高斯模糊 sigma，与 csv2sal 一致


def extract_fixations(
    data_points: list[dict[str, float]],
    distance_threshold: float = DISTANCE_THRESHOLD,
) -> list[dict[str, float]]:
    """从原始采样点中提取注视点（纯距离版 I-VT 算法）。

    逐对计算相邻点间的欧氏距离：
      dist < threshold  → 属于同一注视 cluster
      dist >= threshold → 扫视跳转，当前 cluster 结束并归档

    每个 cluster 输出为一个注视点，位置取质心，weight 取 cluster 内点数。

    Args:
        data_points: [{"x": float, "y": float}, ...] 原始采样坐标。
        distance_threshold: 注视判定的最大像素位移，默认 35px。

    Returns:
        [{"x": float, "y": float, "duration_weight": float}, ...] 注视点列表。
    """
    if len(data_points) < 2:
        return [
            {"x": data_points[0]["x"], "y": data_points[0]["y"], "duration_weight": 1.0}
        ]

    fixations: list[dict[str, float]] = []
    cluster_xs: list[float] = []
    cluster_ys: list[float] = []

    # 将第一个点加入首个 cluster
    px, py = data_points[0]["x"], data_points[0]["y"]
    cluster_xs.append(px)
    cluster_ys.append(py)

    for pt in data_points[1:]:
        cx, cy = pt["x"], pt["y"]
        dist = np.hypot(cx - px, cy - py)

        if dist < distance_threshold:
            # 注视：并入当前 cluster
            cluster_xs.append(cx)
            cluster_ys.append(cy)
        else:
            # 扫视：归档当前 cluster，开启新 cluster
            if cluster_xs:
                fixations.append({
                    "x": float(np.mean(cluster_xs)),
                    "y": float(np.mean(cluster_ys)),
                    "duration_weight": float(len(cluster_xs)),
                })
            cluster_xs = [cx]
            cluster_ys = [cy]

        px, py = cx, cy

    # 归档最后一个 cluster
    if cluster_xs:
        fixations.append({
            "x": float(np.mean(cluster_xs)),
            "y": float(np.mean(cluster_ys)),
            "duration_weight": float(len(cluster_xs)),
        })

    return fixations


def build_heatmap(
    fixations: list[dict[str, float]],
    img_w: int,
    img_h: int,
    sigma: float = SIGMA,
) -> np.ndarray:
    """由注视点列表生成显著性热力图（与 csv2sal 的 build_saliency 等价）。

    流程：
      1. 创建 (img_h, img_w) 全零画布。
      2. 在每个注视点 (x, y) 位置累加 duration_weight。
      3. 高斯模糊（sigma 与训练数据一致）。
      4. 归一化到 [0, 1]。

    Args:
        fixations: extract_fixations() 的输出。
        img_w: 图片宽度（像素），来自 imageSize.width。
        img_h: 图片高度（像素），来自 imageSize.height。
        sigma: 高斯模糊 sigma，默认 25。

    Returns:
        np.ndarray shape (img_h, img_w), dtype float32, 值域 [0, 1]。
    """
    heatmap = np.zeros((img_h, img_w), dtype=np.float64)

    for f in fixations:
        x = int(round(f["x"]))
        y = int(round(f["y"]))
        if 0 <= x < img_w and 0 <= y < img_h:
            heatmap[y, x] += f["duration_weight"]

    heatmap = ndimage.gaussian_filter(heatmap, sigma=sigma)

    max_val = heatmap.max()
    if max_val > 0:
        heatmap /= max_val

    return heatmap.astype(np.float32)


def coordinates_to_heatmap(
    data_points: list[dict[str, float]],
    img_w: int,
    img_h: int,
    distance_threshold: float = DISTANCE_THRESHOLD,
    sigma: float = SIGMA,
) -> np.ndarray:
    """一站式：原始采样点 → 显著性热力图。

    等价于依次调用 extract_fixations() + build_heatmap()。

    Args:
        data_points: [{"x": float, "y": float}, ...] 原始采样坐标。
        img_w, img_h: 画布尺寸。
        distance_threshold: I-VT 距离阈值。
        sigma: 高斯模糊 sigma。

    Returns:
        np.ndarray shape (img_h, img_w), dtype float32, 值域 [0, 1]。
    """
    fixations = extract_fixations(data_points, distance_threshold)
    return build_heatmap(fixations, img_w, img_h, sigma)
