# 模型全流程总结

这是一个**基于眼动热力图的双流网络 ASD（自闭症谱系障碍）筛查系统**，包含训练和推理两条完整管线。

---

## 一、数据管线

**数据集**: Saliency4ASD，包含 ASD 组和 TD（典型发育）组的图片及眼动注视热力图。

**数据加载** ([asd_dataset.py](src/dataset/asd_dataset.py)):
1. 扫描 `Images/`（共享原图）+ `ASD_Heatmap/` / `TD_Heatmap/`（按类别分开的热力图）目录
2. 每张热力图匹配对应原图，生成 `(img_path, hm_path, label)` 样本
3. `LinkedTransform` 联动增强：对 RGB 和热力图施加**完全相同的**几何变换（翻转、旋转、裁剪），热力图不做亮度扰动，保持空间对齐

**划分策略** ([trainer.py:84-136](src/train/trainer.py#L84-L136)): 三种模式 — `random`（样本级分层）、`group_by_image`（图片级 GroupKFold）、`stratified_per_image`（每张图内部分层拆分，推荐默认）

---

## 二、模型架构 — `TwoStreamNet`

核心设计是**中层融合 + 空间注意力**的双流网络 ([two_stream_net.py](src/model/two_stream_net.py)):

```
RGB (B,3,224,224)           Heatmap (B,1,224,224) → expand为3通道
      │                              │
  ResNet-50                       ResNet-18
  (去掉avgpool/fc)                (去掉avgpool/fc)
      │                              │
  (B,2048,7,7)                  (B,512,7,7)
      │                              │
      │                    ┌─→ Conv(512→256) → Conv(256→1) → Sigmoid
      │                    │        │
      │                    │   attention_map (B,1,7,7)
      │                    │        │
      └──→ rgb * (1 + attn) ←──────┘  (残差注意力调制)
      │
  Conv(2048→512) + BN + ReLU  ("rgb_proj")
      │
  (B,512,7,7)  ──── Concat(dim=1) ──── (B,512,7,7) feat_hm
                         │
                  (B,1024,7,7)
                         │
              Conv(1024→256,k1) + BN + ReLU
              Conv(256→256,k3) + BN + ReLU
                    Dropout2d
                         │
                  (B,256,7,7)
                         │
                      GAP → (B,256)
                         │
                  BN → Dropout → Linear(256→1)
                         │
                      logit
```

**关键设计点**:
- **残差注意力**: `rgb * (1 + attention)` 而非 `rgb * attention`，避免注意力图直接压制原始特征
- **非对称骨干**: RGB 用 ResNet-50（2048 维），热力图用 ResNet-18（512 维），RGB 信息量更大
- **预训练权重**: 两个分支均加载 ImageNet 预训练权重（ResNet50 V2, ResNet18 V1）

---

## 三、训练管线 ([trainer.py](src/train/trainer.py))

1. **两阶段训练**:
   - **冻结阶段** (前 `freeze_epochs=10` 个 epoch): ResNet 分支冻结，仅训练注意力模块、融合层和分类头
   - **解冻阶段**: 解冻 `layer4`（最高层），全部参数参与微调
2. **损失函数**: `BCEWithLogitsLoss` + `pos_weight`（处理类别不平衡）+ **标签平滑** (0.1)
3. **优化器**: AdamW，解冻时重建优化器（避免 momentum 状态不匹配）
4. **调度器**: CosineAnnealingLR
5. **早停**: 基于 val_loss 连续不下降，patience=10
6. **评估指标**: AUC-ROC、Sensitivity、Specificity
7. **K 折交叉验证**: 每折保存最佳 checkpoint

---

## 四、推理 API ([api/main.py](api/main.py))

接收前端传来的批量眼动原始坐标，逐张处理：

```
前端坐标 (x, y 序列)
      │
  I-VT 距离阈值算法 (threshold=35px)
  提取注视点 + duration_weight
      │
  Gaussian 模糊 (sigma=25) → 显著性热力图
      │
  双线性 resize 224×224 + ImageNet 归一化
      │
  TwoStreamNet 推理 → logit
      │
  多张图片 logit 取均值 → sigmoid → 最终概率
      │
  ASD (≥0.5) / TD (<0.5)
```

**聚合策略**: 在 log-odds 空间取均值（logit 平均）后做 sigmoid，比直接平均概率更稳定。

---

## 五、总结

整体流程可概括为：

> **眼动轨迹 → 注视点提取 → 显著性热力图 → 双流 ResNet 中层融合 + 空间注意力 → 二分类判定 ASD/TD**

模型的核心创新在于用热力图特征生成空间注意力图来调制 RGB 特征，实现"看哪里"（热力图）与"看什么"（RGB 原图）的信息融合。
