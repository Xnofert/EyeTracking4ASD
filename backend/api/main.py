"""ASD 眼动筛查推理 API。

启动时加载预训练 TwoStreamNet 模型并构建图片索引表。
接收含多张图片眼动轨迹坐标的批量请求，逐一合成显著性热力图并执行推理。
"""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path

# 确保项目根目录在 sys.path 中，以便导入 src 模块
_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root))

import torch
import numpy as np
from PIL import Image
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from api.heatmap import coordinates_to_heatmap
from api.schemas import ImageGazeData, PredictRequest, PredictResponse, SinglePrediction
from src.config import load_config
from src.model import TwoStreamNet

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
RGB_MEAN = [0.485, 0.456, 0.406]
RGB_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = 224
DEFAULT_THRESHOLD = 0.5

# 项目路径
DATA_DIR = _project_root / "data" / "Saliency4ASD"
IMAGES_DIR = DATA_DIR / "Images"
CONFIG_PATH = _project_root / "config.yaml"

# 模型权重路径（可通过环境变量覆盖）
CHECKPOINT_PATH = _project_root / "outputs" / "best_model.pt"

# ---------------------------------------------------------------------------
# 全局状态（在 lifespan 中初始化）
# ---------------------------------------------------------------------------
model: TwoStreamNet | None = None
device: torch.device | None = None
image_index_map: dict[int, tuple[str, str]] = {}  # index -> (image_path, image_id)


# ---------------------------------------------------------------------------
# 模型加载 & 图片索引构建
# ---------------------------------------------------------------------------
def _get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _load_model(checkpoint_path: str, model_cfg: dict) -> TwoStreamNet:
    """加载预训练 TwoStreamNet 模型权重。

    Args:
        checkpoint_path: .pt 权重文件路径。
        model_cfg: 模型超参数字典，需与训练时一致。

    Returns:
        加载好权重并置于 eval 模式的模型。

    Raises:
        FileNotFoundError: 权重文件不存在。
    """
    if not Path(checkpoint_path).is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    net = TwoStreamNet(model_cfg=model_cfg)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    net.load_state_dict(state_dict)
    net.to(device)
    net.eval()
    return net


def _build_image_index() -> dict[int, tuple[str, str]]:
    """扫描 Saliency4ASD/Images/ 目录，建立索引→(路径, 图片ID) 映射。

    按文件名排序后分配从 0 开始的连续索引。

    Returns:
        dict: {index: (image_absolute_path, image_id)}

    Raises:
        FileNotFoundError: 图片目录不存在或为空。
    """
    if not IMAGES_DIR.is_dir():
        raise FileNotFoundError(f"Images directory not found: {IMAGES_DIR}")

    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
    img_paths = sorted(
        p for p in IMAGES_DIR.iterdir() if p.suffix.lower() in exts
    )
    if not img_paths:
        raise FileNotFoundError(f"No images found in: {IMAGES_DIR}")

    return {i: (str(p), p.stem) for i, p in enumerate(img_paths)}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期：启动时加载模型和构建图片索引，关闭时释放资源。"""
    global model, device, image_index_map

    device = _get_device()
    cfg = load_config(str(CONFIG_PATH))
    model_cfg = cfg.get("model", {})

    model = _load_model(str(CHECKPOINT_PATH), model_cfg)
    image_index_map = _build_image_index()

    yield  # 应用运行中

    model = None
    image_index_map.clear()


# ---------------------------------------------------------------------------
# FastAPI 应用实例
# ---------------------------------------------------------------------------
app = FastAPI(
    title="ASD Eye Tracking Inference API",
    description="接收多张图片的眼动轨迹坐标，合成显著性图并执行 ASD 筛查推理。",
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
def preprocess(
    rgb_path: str, heatmap: np.ndarray
) -> tuple[torch.Tensor, torch.Tensor]:
    """预处理基底图片与热力图，与训练时验证阶段保持一致。

    Args:
        rgb_path: 基底图片文件路径。
        heatmap: 显著性热力图 (H, W) float32 数组，值域 [0, 1]。

    Returns:
        (rgb_tensor, heatmap_tensor): 均为 (1, C, 224, 224) 的 batch 张量。
    """
    rgb = Image.open(rgb_path).convert("RGB")
    hm = Image.fromarray((heatmap * 255).astype(np.uint8)).convert("L")

    resize_to = [IMAGE_SIZE, IMAGE_SIZE]
    rgb = TF.resize(rgb, resize_to, interpolation=InterpolationMode.BILINEAR)
    hm = TF.resize(hm, resize_to, interpolation=InterpolationMode.BILINEAR)

    rgb_t = TF.to_tensor(rgb)
    hm_t = TF.to_tensor(hm)

    rgb_t = TF.normalize(rgb_t, mean=RGB_MEAN, std=RGB_STD)

    # 热力图扩展为 3 通道并做 ImageNet 归一化，与训练时 LinkedTransform 一致
    hm_t = hm_t.expand(3, -1, -1)
    hm_t = TF.normalize(hm_t, mean=RGB_MEAN, std=RGB_STD)

    return rgb_t.unsqueeze(0), hm_t.unsqueeze(0)


def _run_single_inference(gaze_data: ImageGazeData) -> tuple[SinglePrediction, float]:
    """对单张图片执行完整推理管线。

    Args:
        gaze_data: 单张图片的眼动数据。

    Returns:
        (SinglePrediction, logit): 推理结果与原始 logit，logit 用于后续聚合。

    Raises:
        HTTPException: 图片索引不存在。
    """
    if gaze_data.image_index not in image_index_map:
        raise HTTPException(
            status_code=404,
            detail=f"Image index {gaze_data.image_index} not found. "
                   f"Valid range: 0 ~ {len(image_index_map) - 1}",
        )

    img_path, img_id = image_index_map[gaze_data.image_index]

    # 1. 原始坐标 → 注视点提取 → 显著性热力图
    #    I-VT 距离阈值 + csv2sal 同款 Gaussian 模糊 (sigma=25)
    raw_points = [{"x": dp.x, "y": dp.y} for dp in gaze_data.data_points]
    heatmap = coordinates_to_heatmap(
        raw_points,
        img_w=gaze_data.image_size.width,
        img_h=gaze_data.image_size.height,
    )

    # 2. 预处理：双线性 resize → ImageNet 归一化
    rgb_t, hm_t = preprocess(img_path, heatmap)
    rgb_t = rgb_t.to(device)
    hm_t = hm_t.to(device)

    # 3. 模型推理
    with torch.no_grad():
        logit = model(rgb_t, hm_t).item()

    prob = float(torch.sigmoid(torch.tensor(logit)).item())
    label = "ASD" if prob >= DEFAULT_THRESHOLD else "TD"

    return SinglePrediction(
        image_index=gaze_data.image_index,
        image_id=img_id,
        label=label,
        probability=prob,
    ), logit


# ---------------------------------------------------------------------------
# 路由
# ---------------------------------------------------------------------------
@app.get("/health")
async def health_check():
    """健康检查端点。"""
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "images_indexed": len(image_index_map),
    }


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    """批量 ASD 眼动筛查推理。

    接收含多张图片眼动轨迹坐标的 JSON：
      1. 逐张：坐标 → 注视点提取 → 热力图生成 → 双流模型推理
      2. 聚合：所有图片的 logit 取均值 → sigmoid → 最终判定

    logit 均值等价于在 log-odds 空间投票，比直接平均概率更稳定。
    """
    predictions: list[SinglePrediction] = []
    logits: list[float] = []

    for gaze_data in request.images:
        pred, logit = _run_single_inference(gaze_data)
        predictions.append(pred)
        logits.append(logit)

    # logit 均值 + sigmoid → 最终聚合概率
    mean_logit = sum(logits) / len(logits)
    final_prob = float(torch.sigmoid(torch.tensor(mean_logit)).item())
    final_label = "ASD" if final_prob >= DEFAULT_THRESHOLD else "TD"

    return PredictResponse(
        predictions=predictions,
        final_label=final_label,
        final_probability=final_prob,
    )
