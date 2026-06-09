"""骨架特征适配器（P2 预留接口）

定义标准骨架 tensor shape 与 SkeletonFeatureEncoder 空壳模块。
当前不接真实姿态估计器，仅定义 API 表面，为后续集成预留接口。

常量：
  SKELETON_SHAPE — 标准骨架 tensor shape (keypoints, xyz)
                   例如 COCO 17 关键点 + xyz: (17, 3)

模块：
  SkeletonFeatureEncoder — 骨架特征编码器（placeholder）
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

# 标准骨架 tensor shape: (keypoints, xyz)
# COCO 17 关键点，每个关键点 3 维坐标 (x, y, confidence)
SKELETON_SHAPE: tuple[int, int] = (17, 3)


class SkeletonFeatureEncoder(nn.Module):
    """骨架特征编码器（placeholder）

    将骨架 tensor 展平后通过线性投影映射到固定维度特征空间。
    当前为骨架实现，后续将替换为基于 GCN / Transformer 的真实编码器。

    参数：
        input_dim:  输入维度，默认 17 * 3 = 51
        output_dim: 输出特征维度，默认 128
    """

    def __init__(self, input_dim: int = 51, output_dim: int = 128) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.proj = nn.Linear(input_dim, output_dim)

    def forward(self, skeleton: Tensor) -> Tensor:
        """前向传播

        参数：
            skeleton: 骨架 tensor，任意形状，展平后末尾维度需匹配 input_dim

        返回：
            features: Tensor[B, output_dim]
        """
        # 展平除 batch 维度外的所有维度
        x = skeleton.reshape(skeleton.shape[0], -1)
        return self.proj(x)
