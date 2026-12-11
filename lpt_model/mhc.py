"""mHC (Manifold-Constrained Hyper-Connections) 实现

基于 DeepSeek V4.1 的流形约束超连接机制。

核心思想：
- 残差流携带为 hc_mult 个并行副本（通常为 4）
- 每个子层（Attention/FFN）前：hc_pre 折叠副本到单流
- 每个子层后：hc_post 展开回多副本并混合残差
- 混合系数通过 Sinkhorn 双随机归一化保证流形约束

参考：DeepSeek V4.1 model.py line 910-989, kernel.py line 407-474
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple
from torch.utils.checkpoint import checkpoint


def hc_split_sinkhorn(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """将混合系数拆分为 pre/post/comb 并对 comb 应用 Sinkhorn 双随机归一化

    Args:
        mixes: [B, L, mix_hc] 混合系数，其中 mix_hc = (2 + hc_mult) * hc_mult
        hc_scale: [3] scale 参数（pre, post, comb）
        hc_base: [mix_hc] bias 参数
        hc_mult: 副本数量
        sinkhorn_iters: Sinkhorn 迭代次数
        eps: 数值稳定性 epsilon

    Returns:
        pre: [B, L, hc_mult] 折叠权重
        post: [B, L, hc_mult] 展开权重
        comb: [B, L, hc_mult, hc_mult] 残差组合权重（双随机矩阵）
    """
    B, L, _ = mixes.shape

    # 拆分 mixes 为 pre/post/comb 部分
    # pre: [0, hc_mult)
    # post: [hc_mult, 2*hc_mult)
    # comb: [2*hc_mult, (2+hc_mult)*hc_mult)
    pre_mix = mixes[:, :, :hc_mult]
    post_mix = mixes[:, :, hc_mult:2*hc_mult]
    comb_mix = mixes[:, :, 2*hc_mult:].reshape(B, L, hc_mult, hc_mult)

    # 应用 scale 和 base
    # pre: sigmoid + eps（确保非零）
    pre = torch.sigmoid(pre_mix * hc_scale[0] + hc_base[:hc_mult]) + eps

    # post: 2 * sigmoid（范围 [0, 2]）
    post = 2 * torch.sigmoid(post_mix * hc_scale[1] + hc_base[hc_mult:2*hc_mult])

    # comb: 先 softmax 再 Sinkhorn 双随机归一化
    comb_base = hc_base[2*hc_mult:].reshape(hc_mult, hc_mult)
    comb = comb_mix * hc_scale[2] + comb_base

    # Step 1: 行 softmax + eps
    comb = F.softmax(comb, dim=-1) + eps

    # Step 2: 列归一化
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)

    # Step 3: Sinkhorn 迭代（交替行/列归一化）
    for _ in range(sinkhorn_iters - 1):
        # 行归一化
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        # 列归一化
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)

    return pre, post, comb


class HyperConnectionsMixin:
    """mHC (Hyper-Connections) 混合类

    为 TransformerBlock 提供 mHC 功能：
    - hc_mixes: 计算混合系数
    - hc_pre: 折叠多副本到单流
    - hc_post: 展开单流回多副本并混合残差
    """

    def init_hc_params(
        self,
        dim: int,
        hc_mult: int = 4,
        hc_sinkhorn_iters: int = 20,
        hc_eps: float = 1e-6,
        norm_eps: float = 1e-5
    ):
        """初始化 mHC 参数

        Args:
            dim: 隐藏维度
            hc_mult: 副本数量
            hc_sinkhorn_iters: Sinkhorn 迭代次数
            hc_eps: Sinkhorn epsilon
            norm_eps: RMSNorm epsilon
        """
        self.hc_mult = hc_mult
        self.hc_sinkhorn_iters = hc_sinkhorn_iters
        self.hc_eps = hc_eps
        self.norm_eps = norm_eps

        # mix_hc = (2 + hc_mult) * hc_mult
        # 包含 pre (hc_mult) + post (hc_mult) + comb (hc_mult * hc_mult)
        mix_hc = (2 + hc_mult) * hc_mult
        hc_dim = hc_mult * dim

        # Attention 的 mHC 参数（FP32）
        self.hc_attn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim, dtype=torch.float32))
        self.hc_attn_base = nn.Parameter(torch.empty(mix_hc, dtype=torch.float32))
        self.hc_attn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32))

        # FFN 的 mHC 参数（FP32）
        self.hc_ffn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim, dtype=torch.float32))
        self.hc_ffn_base = nn.Parameter(torch.empty(mix_hc, dtype=torch.float32))
        self.hc_ffn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32))

        # 初始化参数
        self._init_hc_weights()

    def _init_hc_weights(self):
        """初始化 mHC 权重"""
        # 路由投影从零开始，先使用稳定的静态混合，再由训练学习输入相关路由。
        # 这样开启 mHC 不会在第一步随机改变已有主干的残差尺度。
        nn.init.zeros_(self.hc_attn_fn)
        nn.init.zeros_(self.hc_ffn_fn)

        # pre 的初始权重采用和为 1 的非均匀分布，避免多副本折叠时放大输入。
        # 该分布沿用 mHC 参考实现对四路残差的初始化口径。
        probabilities = {
            2: (0.25, 0.75),
            4: (0.0625, 0.1875, 0.25, 0.5),
        }.get(self.hc_mult)
        if probabilities is None:
            probabilities = tuple(1.0 / self.hc_mult for _ in range(self.hc_mult))
        with torch.no_grad():
            self.hc_attn_base.zero_()
            self.hc_ffn_base.zero_()
            pre_bias = torch.logit(torch.tensor(probabilities, dtype=torch.float32))
            self.hc_attn_base[: self.hc_mult].copy_(pre_bias)
            self.hc_ffn_base[: self.hc_mult].copy_(pre_bias)

        # post=1，comb 接近单位矩阵，初始化时近似普通残差块。
        if self.hc_mult > 1:
            diagonal = torch.log(
                torch.tensor((1.0 - (self.hc_mult - 1) / 16.0) * 16.0)
            )
            with torch.no_grad():
                for base in (self.hc_attn_base, self.hc_ffn_base):
                    base[2 * self.hc_mult :].view(self.hc_mult, self.hc_mult).diagonal().fill_(diagonal)

        # 其余 scale 参数从 1 开始。
        nn.init.ones_(self.hc_attn_scale)
        nn.init.ones_(self.hc_ffn_scale)

    def hc_mixes(
        self,
        x: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """计算 mHC 混合系数

        Args:
            x: [B, L, hc_mult, dim] 输入（多副本）
            hc_fn: [mix_hc, hc_dim] 投影权重
            hc_scale: [3] scale 参数
            hc_base: [mix_hc] bias 参数

        Returns:
            pre: [B, L, hc_mult] 折叠权重
            post: [B, L, hc_mult] 展开权重
            comb: [B, L, hc_mult, hc_mult] 残差组合权重
        """
        # 展平多副本维度：[B, L, hc_mult, dim] -> [B, L, hc_mult * dim]。
        # 路由投影和 RMS 统计保持 FP32，保证 Sinkhorn 输入的数值口径稳定。
        x_flat = x.flatten(2).float()
        rsqrt = torch.rsqrt(x_flat.square().mean(-1, keepdim=True) + self.norm_eps)
        mixes = F.linear(x_flat, hc_fn) * rsqrt

        # 拆分并应用 Sinkhorn
        sinkhorn_args = (
            mixes,
            hc_scale,
            hc_base,
            self.hc_mult,
            self.hc_sinkhorn_iters,
            self.hc_eps,
        )
        if torch.is_grad_enabled() and any(
            isinstance(value, torch.Tensor) and value.requires_grad
            for value in sinkhorn_args
        ):
            # Sinkhorn 的 20 轮归一化会形成一条较长的反向保存链。
            # 只对该小算子做检查点，反向时重算归一化，避免长期保留每轮
            # 的 comb 临时张量。整层 checkpoint 已开启时这里只增加少量重算。
            return checkpoint(hc_split_sinkhorn, *sinkhorn_args, use_reentrant=False)
        return hc_split_sinkhorn(*sinkhorn_args)

    def hc_pre(self, x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
        """折叠多副本到单流

        Args:
            x: [B, L, hc_mult, dim] 输入（多副本）
            pre_mix: [B, L, hc_mult] 折叠权重

        Returns:
            [B, L, dim] 折叠后的单流
        """
        # 读映射必须归一化。sigmoid 初始值为 0.5，四路直接求和会把
        # 输入放大为 2 倍，导致 mHC 开启后即使路由参数接近零也改变
        # 原模型的残差尺度。按副本维归一化后，等值副本的读出仍为原流。
        normalized_pre = pre_mix / pre_mix.sum(dim=-1, keepdim=True).clamp_min(self.hc_eps)
        # 用收缩运算直接得到 [B, L, H]，避免先物化一个 FP32 的
        # [B, L, M, H] 乘积张量。权重仍在 FP32 中归一化，再转换到
        # 主干 dtype 参与副本读取。
        return torch.einsum(
            "blm,blmh->blh",
            normalized_pre.to(dtype=x.dtype),
            x,
        )

    def hc_post(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor
    ) -> torch.Tensor:
        """展开单流回多副本并混合残差

        Args:
            x: [B, L, dim] 子层输出（单流）
            residual: [B, L, hc_mult, dim] 残差（多副本）
            post: [B, L, hc_mult] 展开权重
            comb: [B, L, hc_mult, hc_mult] 残差组合权重（输出×输入）

        Returns:
            [B, L, hc_mult, dim] 展开后的多副本
        """
        # post * x: [B, L, hc_mult, 1] * [B, L, 1, dim] -> [B, L, hc_mult, dim]
        # post 是路由计算的 FP32 结果。转换到主干 dtype，避免在每个
        # block 的副本流上额外保留一份 FP32 激活。
        x_expanded = post.to(dtype=x.dtype).unsqueeze(-1) * x.unsqueeze(-2)

        # 残差组合：comb @ residual
        # comb: [B, L, hc_mult_out, hc_mult_in]
        # residual: [B, L, hc_mult_in, dim]
        # 结果: [B, L, hc_mult_out, dim]
        #
        # 修复说明（2026-11-02）：
        # 原实现使用广播和 dim=2 求和，相当于 comb.T @ residual（转置后乘法）
        # 现改用 torch.matmul 实现正确的矩阵乘法语义 comb @ residual
        # 测试用例：comb=[[0.6,0.3,0.1],[0.1,0.6,0.3],[0.3,0.1,0.6]], residual=[1,2,4]
        # 期望输出：[1.6, 2.5, 2.9]（原错误输出：[2.0, 1.9, 3.1]）
        #
        # 注意：comb 来自 hc_split_sinkhorn，是 float32；residual 可能是 bfloat16 或其他类型
        # matmul 要求两个输入 dtype 相同，所以需要先转换 comb 为 residual 的类型
        residual_combined = torch.matmul(comb.to(residual.dtype), residual)

        # x_expanded 是新分配的结果，原地叠加残差可以避免再次分配
        # 一个完整的 [B, L, M, H] 峰值张量。
        x_expanded.add_(residual_combined)
        return x_expanded.type_as(x)


# 导出公共 API
__all__ = [
    'hc_split_sinkhorn',
    'HyperConnectionsMixin',
]
