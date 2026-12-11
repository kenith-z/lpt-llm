"""LPT v2 模型通用基础层。"""

from __future__ import annotations

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """均方根归一化。"""

    def __init__(self, dim, eps=1e-6):
        """初始化 RMSNorm scale 参数。"""
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        """按最后一维均方根归一化输入。"""
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(variance + self.eps) * self.weight


def build_position_ids(attention_mask):
    """按 attention_mask 生成从 0 开始的紧凑位置 id。"""
    return attention_mask.long().cumsum(dim=-1).sub(1).clamp_min(0)
