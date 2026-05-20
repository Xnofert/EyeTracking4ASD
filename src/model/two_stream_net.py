from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import ResNet50_Weights, ResNet18_Weights


def _build_branch_rgb() -> nn.Module:
    """ResNet-50 去掉 avgpool 和 fc，输出 (B, 2048, 7, 7)。
    使用 OrderedDict 保留子模块名称，使 unfreeze_branches 可按 layer4 匹配。"""
    resnet = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    children = list(resnet.named_children())[:-2]
    return nn.Sequential(OrderedDict(children))


def _build_branch_heatmap() -> nn.Module:
    """ResNet-18 去掉 avgpool 和 fc，输出 (B, 512, 7, 7)。
    使用 OrderedDict 保留子模块名称，使 unfreeze_branches 可按 layer4 匹配。"""
    resnet = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    children = list(resnet.named_children())[:-2]
    return nn.Sequential(OrderedDict(children))


class TwoStreamNet(nn.Module):
    """中层融合双流网络：Heatmap 生成空间注意力调制 RGB 特征图后融合。

    数据流:
      RGB     (B,3,224,224) → ResNet-50  → (B,2048,7,7) ─┐
      Heatmap (B,1,224,224) → ResNet-18  → (B,512,7,7)  ─┤
                                                             │
        Heatmap feat → Conv(512→256) → Conv(256→1) → Sigmoid
                                                             │
        rgb * (1 + attention_map)  ─────────────────────────┘
                                                             │
        rgb_proj (Conv 2048→512)            heatmap_feat (B,512,7,7)
              └──────── Concat(dim=1) ──────────┘
                             │
                Conv(1024→256,k1) + BN + ReLU
                Conv(256→256,k3,p1) + BN + ReLU
                Dropout2d
                             │
                           GAP → (B,256)
                             │
                       BN → Dropout → Linear(256→1)
    """

    RGB_FEAT_DIM = 2048
    HEATMAP_FEAT_DIM = 512
    FUSION_DIM = 256

    def __init__(self, model_cfg: dict | None = None):
        super().__init__()
        model_cfg = model_cfg or {}
        dropout = model_cfg.get("dropout", 0.5)
        dropout_2d = model_cfg.get("dropout_2d", 0.3)

        self.branch_rgb = _build_branch_rgb()
        self.branch_heatmap = _build_branch_heatmap()

        # 从 heatmap 特征生成空间注意力图
        self.attn_conv = nn.Sequential(
            nn.Conv2d(self.HEATMAP_FEAT_DIM, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 1, kernel_size=1),
            nn.Sigmoid(),
        )

        # RGB 通道压缩投影，使拼接时与 heatmap 等宽 (512:512)
        self.rgb_proj = nn.Sequential(
            nn.Conv2d(self.RGB_FEAT_DIM, self.HEATMAP_FEAT_DIM, kernel_size=1, bias=False),
            nn.BatchNorm2d(self.HEATMAP_FEAT_DIM),
            nn.ReLU(inplace=True),
        )

        # 融合卷积块：1×1 通道混合 → 3×3 空间上下文 → Dropout2d 正则化
        fused_in = self.HEATMAP_FEAT_DIM * 2  # 1024
        self.fusion = nn.Sequential(
            nn.Conv2d(fused_in, self.FUSION_DIM, kernel_size=1, bias=False),
            nn.BatchNorm2d(self.FUSION_DIM),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.FUSION_DIM, self.FUSION_DIM, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(self.FUSION_DIM),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout_2d),
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.norm = nn.BatchNorm1d(self.FUSION_DIM)

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.FUSION_DIM, 1),
        )

        # 保存最近一次 forward 的注意力图，便于可视化
        self.attention_map: torch.Tensor | None = None

        self._init_heads()

    def _init_heads(self):
        for m in (
            list(self.attn_conv.modules())
            + list(self.rgb_proj.modules())
            + list(self.fusion.modules())
            + list(self.classifier.modules())
        ):
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, rgb: torch.Tensor, heatmap: torch.Tensor) -> torch.Tensor:
        feat_rgb = self.branch_rgb(rgb)                      # (B, 2048, 7, 7)
        feat_hm = self.branch_heatmap(heatmap)                       # (B, 512, 7, 7)

        attention = self.attn_conv(feat_hm)                   # (B, 1, 7, 7)
        self.attention_map = attention.detach()

        rgb_attended = feat_rgb * (1.0 + attention)           # 残差注意力
        rgb_proj = self.rgb_proj(rgb_attended)                # (B, 512, 7, 7)

        fused = torch.cat([rgb_proj, feat_hm], dim=1)         # (B, 1024, 7, 7)
        fused = self.fusion(fused)                            # (B, 256, 7, 7)
        fused = self.pool(fused).flatten(1)                   # (B, 256)
        fused = self.norm(fused)                              # (B, 256)
        return self.classifier(fused)                         # (B, 1)

    def freeze_branches(self):
        for param in self.branch_rgb.parameters():
            param.requires_grad = False
        for param in self.branch_heatmap.parameters():
            param.requires_grad = False

    def unfreeze_branches(self, unfreeze_all=False):
        high_level_names = ["layer4"]

        for branch in (self.branch_rgb, self.branch_heatmap):
            for name, param in branch.named_parameters():
                if unfreeze_all or any(hl in name for hl in high_level_names):
                    param.requires_grad = True
