"""ASD 眼动筛查模型推理脚本。

读取训练好的模型权重，接受刺激图像和注视热力图两张输入，输出分类结果和概率。

用法:
    python scripts/infer.py --checkpoint outputs/best_fold0.pt --rgb stimulus.png --heatmap fixation.png
    python scripts/infer.py --checkpoint outputs/best_fold0.pt --rgb a.png --heatmap b.png --device cuda --threshold 0.6
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from src.config import load_config
from src.model import TwoStreamNet

RGB_MEAN = [0.485, 0.456, 0.406]
RGB_STD = [0.229, 0.224, 0.225]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ASD eye-tracking dual-modal inference")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="训练好的模型权重路径 (.pt)")
    parser.add_argument("--rgb", type=str, required=True,
                        help="刺激图像路径 (RGB)")
    parser.add_argument("--heatmap", type=str, required=True,
                        help="注视热力图路径 (单通道灰度图)")
    parser.add_argument("--config", type=str, default="config.yaml",
                        help="模型配置文件，需与训练时一致 (default: config.yaml)")
    parser.add_argument("--device", type=str, default=None,
                        help="推理设备 (default: 自动检测 cuda > mps > cpu)")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="ASD/TD 分类阈值 (default: 0.5)")
    parser.add_argument("--image_size", type=int, default=224,
                        help="模型输入分辨率 (default: 224)")
    return parser.parse_args()


def preprocess(rgb_path: str, hm_path: str, image_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """加载并预处理图像：resize → 归一化，与训练时验证阶段保持一致。"""
    rgb = Image.open(rgb_path).convert("RGB")
    heatmap = Image.open(hm_path).convert("L")

    size = [image_size, image_size]
    rgb = TF.resize(rgb, size, interpolation=InterpolationMode.BILINEAR)
    heatmap = TF.resize(heatmap, size, interpolation=InterpolationMode.BILINEAR)

    rgb_t = TF.to_tensor(rgb)
    hm_t = TF.to_tensor(heatmap)

    rgb_t = TF.normalize(rgb_t, mean=RGB_MEAN, std=RGB_STD)

    return rgb_t.unsqueeze(0), hm_t.unsqueeze(0)


def get_device(device_str: str | None = None) -> torch.device:
    if device_str:
        return torch.device(device_str)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    args = parse_args()

    device = get_device(args.device)
    print(f"Device: {device}")

    # 加载模型配置（需与训练时一致）并实例化模型
    cfg = load_config(args.config)
    model_cfg = cfg.get("model", {})
    model = TwoStreamNet(model_cfg=model_cfg)

    state_dict = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    print(f"Loaded checkpoint: {args.checkpoint}")

    # 预处理输入两张图
    rgb, heatmap = preprocess(args.rgb, args.heatmap, args.image_size)
    rgb = rgb.to(device)
    heatmap = heatmap.to(device)

    # 推理
    with torch.no_grad():
        logit = model(rgb, heatmap)
        prob = torch.sigmoid(logit).item()

    label = "ASD" if prob >= args.threshold else "TD"

    print(f"\n{'=' * 40}")
    print(f"  Prediction:  {label}")
    print(f"  Prob (ASD):  {prob:.4f}")
    print(f"  Threshold:   {args.threshold}")
    print(f"{'=' * 40}")


if __name__ == "__main__":
    main()
