"""优化的 Attention 后端实现

提供 PyTorch 优化的 Attention 实现。

策略：
1. 算子融合减少内存访问
2. 优化 MLA 投影路径
3. 支持 Sparse Attention
4. 使用 PyTorch 原生操作保证兼容性

参考：DeepSeek V4.1 kernel.py
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from typing import Optional, Tuple
import math


def _optimized_mla_projection(
    q: torch.Tensor,
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_compressed: torch.Tensor,
    kv_nope: torch.Tensor,
    kv_pe: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """优化的 MLA 投影（Q/K/V 分离）

    融合多个投影操作，减少内存访问。

    Args:
        q: [B, L, q_lora_rank] 压缩 query
        q_nope: [q_lora_rank, n_heads * qk_nope_head_dim]
        q_pe: [q_lora_rank, n_heads * qk_rope_head_dim]
        kv_compressed: [B, L, kv_lora_rank + qk_rope_head_dim]
        kv_nope: [kv_lora_rank, n_kv_heads * (qk_nope_head_dim + v_head_dim)]
        kv_pe: [qk_rope_head_dim, n_kv_heads]

    Returns:
        q_out: [B, L, n_heads, head_dim] 完整 query
        k_out: [B, L, n_kv_heads, head_dim] 完整 key
        v_out: [B, L, n_kv_heads, v_head_dim] value
    """
    # Q 投影（融合 nope 和 pe）
    q_nope_out = torch.matmul(q, q_nope)  # [B, L, n_heads * qk_nope_head_dim]
    q_pe_out = torch.matmul(q, q_pe)      # [B, L, n_heads * qk_rope_head_dim]

    # 拼接（在最后一维）
    q_out = torch.cat([q_nope_out, q_pe_out], dim=-1)

    # KV 投影
    kv_lora_rank = kv_nope.size(0)
    kv_compressed_lora = kv_compressed[:, :, :kv_lora_rank]
    kv_compressed_pe = kv_compressed[:, :, kv_lora_rank:]

    # nope 投影（包含 K_nope 和 V）
    kv_nope_out = torch.matmul(kv_compressed_lora, kv_nope)

    # pe 投影（只有 K_pe）
    k_pe_out = torch.matmul(kv_compressed_pe, kv_pe)

    return q_out, kv_nope_out, k_pe_out


def optimized_scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    is_causal: bool = True,
    scale: Optional[float] = None,
    enable_gqa: bool = False,
) -> torch.Tensor:
    """优化的 Scaled Dot-Product Attention

    使用 PyTorch 原生实现（无需 torch.compile）。

    Args:
        query: [B, n_heads, L_q, head_dim]
        key: [B, n_heads, L_k, head_dim]
        value: [B, n_heads, L_k, v_head_dim]
        attn_mask: 可选的 attention mask，支持两种形式：
            - bool 类型：**True 表示允许，False 表示屏蔽**（与 PyTorch SDPA 一致）
            - float 类型：作为加法偏置（例如 log 概率）
        dropout_p: dropout 概率
        is_causal: 是否使用 causal mask（自回归场景）
        scale: 可选的缩放因子，默认为 1/sqrt(head_dim)

    Returns:
        output: [B, n_heads, L_q, v_head_dim]

    注意：
        - bool mask 语义与 PyTorch F.scaled_dot_product_attention 一致：
          True = 允许注意力，False = 屏蔽（设为 -inf）
        - 全屏蔽行（所有位置都是 -inf）会输出零向量，避免 NaN
    """
    # 同时指定因果和用户掩码时先求交集。SDPA 负责全屏蔽行的零输出和反向传播。
    if is_causal and attn_mask is not None:
        causal = torch.ones(query.size(-2), key.size(-2), dtype=torch.bool, device=query.device).tril()
        if attn_mask.dtype == torch.bool:
            attn_mask = attn_mask & causal
        else:
            attn_mask = attn_mask.masked_fill(~causal, float("-inf"))
        is_causal = False

    return F.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
        scale=scale,
        enable_gqa=enable_gqa,
    )


def optimized_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sparse_indices: torch.Tensor,
    is_causal: bool = True,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """优化的 Sparse Attention

    使用稀疏索引进行高效的 attention 计算（PyTorch 原生）。

    Args:
        query: [B, n_heads, L_q, head_dim]
        key: [B, n_heads, L_k, head_dim]
        value: [B, n_heads, L_k, v_head_dim]
        sparse_indices: [B, L_q, topk] 稀疏索引，指向每个 query 位置应关注的 key 位置
        is_causal: 是否使用 causal mask（自回归场景）
            - True: query 在位置 i 不能看到位置 > i 的 key
            - False: 允许双向注意力
        scale: 可选的缩放因子，默认为 1/sqrt(head_dim)

    Returns:
        output: [B, n_heads, L_q, v_head_dim]

    注意：
        - 全屏蔽行（所有候选都在未来）会输出零向量，避免 NaN
        - sparse_indices 中的索引应在 [0, L_k) 范围内
    """
    B, n_heads, L_q, head_dim = query.shape
    _, _, L_k, v_head_dim = value.shape
    topk = sparse_indices.size(-1)

    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)

    # 扩展 sparse_indices 到所有 heads
    # [B, L_q, topk] -> [B, n_heads, L_q, topk]
    sparse_indices_expanded = sparse_indices.unsqueeze(1).expand(B, n_heads, L_q, topk)

    # Gather sparse keys and values
    # key: [B, n_heads, L_k, head_dim] -> [B, n_heads, L_q, topk, head_dim]
    key_sparse = torch.gather(
        key.unsqueeze(2).expand(B, n_heads, L_q, L_k, head_dim),
        dim=3,
        index=sparse_indices_expanded.unsqueeze(-1).expand(B, n_heads, L_q, topk, head_dim)
    )

    # value: [B, n_heads, L_k, v_head_dim] -> [B, n_heads, L_q, topk, v_head_dim]
    value_sparse = torch.gather(
        value.unsqueeze(2).expand(B, n_heads, L_q, L_k, v_head_dim),
        dim=3,
        index=sparse_indices_expanded.unsqueeze(-1).expand(B, n_heads, L_q, topk, v_head_dim)
    )

    # 计算 attention scores
    # query: [B, n_heads, L_q, head_dim] -> [B, n_heads, L_q, 1, head_dim]
    # key_sparse: [B, n_heads, L_q, topk, head_dim]
    attn_scores = torch.sum(
        query.unsqueeze(3) * key_sparse,
        dim=-1
    ) * scale  # [B, n_heads, L_q, topk]

    # 应用 causal mask（如果启用）
    if is_causal:
        # 为每个 query 位置生成位置索引 [B, L_q, 1]
        query_positions = torch.arange(L_q, device=query.device).unsqueeze(0).unsqueeze(-1).expand(B, L_q, 1)
        # sparse_indices: [B, L_q, topk] 是 key 的位置
        # causal 约束: query_pos < key_pos 的位置应该被屏蔽
        causal_mask = sparse_indices > query_positions  # [B, L_q, topk]
        # 扩展到所有 heads: [B, n_heads, L_q, topk]
        causal_mask = causal_mask.unsqueeze(1).expand(B, n_heads, L_q, topk)
        # 屏蔽未来位置
        attn_scores = attn_scores.masked_fill(causal_mask, float('-inf'))

    # Softmax（处理全屏蔽行，避免 NaN）
    attn_weights = F.softmax(attn_scores, dim=-1)  # [B, n_heads, L_q, topk]

    # 检测并修复 NaN（全屏蔽行）
    # 当所有候选位置都被 causal mask 屏蔽时，softmax 会产生 NaN
    # 将 NaN 替换为 0，表示该行不关注任何位置（输出零向量）
    attn_weights = torch.where(
        torch.isnan(attn_weights),
        torch.zeros_like(attn_weights),
        attn_weights
    )

    # 加权求和
    # attn_weights: [B, n_heads, L_q, topk, 1]
    # value_sparse: [B, n_heads, L_q, topk, v_head_dim]
    output = torch.sum(
        attn_weights.unsqueeze(-1) * value_sparse,
        dim=3
    )  # [B, n_heads, L_q, v_head_dim]

    return output


def fused_rope_and_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    qk_nope_head_dim: int,
    attn_mask: Optional[torch.Tensor] = None,
    is_causal: bool = True,
) -> torch.Tensor:
    """融合 RoPE 和 Attention 计算

    减少中间张量分配，优化内存访问。

    Args:
        q: [B, n_heads, L, head_dim] 完整 query（包含 nope 和 rope 部分）
        k: [B, n_heads, L, head_dim] 完整 key（包含 nope 和 rope 部分）
        v: [B, n_heads, L, v_head_dim] value
        rope_cos: [B, L, qk_rope_head_dim] 或 [L, qk_rope_head_dim] RoPE 余弦表
        rope_sin: [B, L, qk_rope_head_dim] 或 [L, qk_rope_head_dim] RoPE 正弦表
        qk_nope_head_dim: nope 部分的维度
        attn_mask: 可选的 attention mask
        is_causal: 是否使用 causal mask

    Returns:
        output: [B, n_heads, L, v_head_dim]
    """
    B, n_heads, L, head_dim = q.shape
    qk_rope_head_dim = head_dim - qk_nope_head_dim

    # 确保 rope_cos 和 rope_sin 的维度正确
    if rope_cos.dim() == 2:
        # [L, qk_rope_head_dim] -> [1, L, qk_rope_head_dim]
        rope_cos = rope_cos.unsqueeze(0)
        rope_sin = rope_sin.unsqueeze(0)

    # 禁止宽度为 1 的错误表被广播到整个旋转分量。
    if rope_cos.shape[-1] != qk_rope_head_dim or rope_sin.shape[-1] != qk_rope_head_dim:
        raise ValueError(f"RoPE cos/sin 的最后一维必须等于 {qk_rope_head_dim}。")

    # 分离 nope 和 rope 部分
    q_nope = q[..., :qk_nope_head_dim]  # [B, n_heads, L, qk_nope_head_dim]
    q_rope = q[..., qk_nope_head_dim:]  # [B, n_heads, L, qk_rope_head_dim]
    k_nope = k[..., :qk_nope_head_dim]  # [B, n_heads, L, qk_nope_head_dim]
    k_rope = k[..., qk_nope_head_dim:]  # [B, n_heads, L, qk_rope_head_dim]

    # 应用 RoPE（使用 _rotate_half 旋转公式，与 LPTV2 主线一致）
    #
    # LPTV2 RoPE 维度排列：前半维为"实部"，后半维为"虚部"
    # 例如 qk_rope_head_dim=8 时：[x0, x1, x2, x3, x4, x5, x6, x7]
    # 前半 [x0,x1,x2,x3] 对应实部，后半 [x4,x5,x6,x7] 对应虚部
    #
    # _rotate_half(x) 实现：chunk 成两半，交换并取负，拼接为 [-x4,-x5,-x6,-x7, x0,x1,x2,x3]
    # RoPE 公式：x_rotated = x * cos + _rotate_half(x) * sin
    #          = [x0..x3, x4..x7] * cos + [-x4..-x7, x0..x3] * sin
    #          = [x0*cos - x4*sin, ..., x4*cos + x0*sin, ...]
    #
    # 注意：这与相邻偶/奇交错排列 [x0,x4, x1,x5, x2,x6, x3,x7] 不同，
    # 必须使用与 position_encoding.py:35,270 相同的 _rotate_half 定义

    def _rotate_half_local(x):
        """把最后一个维度拆成两半并交换符号，形成 RoPE 的旋转基元。"""
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    # 扩展 rope_cos/sin 到 n_heads 维度: [B, L, qk_rope_head_dim] -> [B, 1, L, qk_rope_head_dim]
    rope_cos_expanded = rope_cos.unsqueeze(1)  # [B, 1, L, qk_rope_head_dim]
    rope_sin_expanded = rope_sin.unsqueeze(1)  # [B, 1, L, qk_rope_head_dim]

    # 应用旋转：x_rotated = x * cos + _rotate_half(x) * sin
    q_rope_rotated = q_rope * rope_cos_expanded + _rotate_half_local(q_rope) * rope_sin_expanded
    k_rope_rotated = k_rope * rope_cos_expanded + _rotate_half_local(k_rope) * rope_sin_expanded

    # 拼接 nope 和 rope
    q_full = torch.cat([q_nope, q_rope_rotated], dim=-1)
    k_full = torch.cat([k_nope, k_rope_rotated], dim=-1)

    # 调用优化的 attention
    return optimized_scaled_dot_product_attention(
        q_full, k_full, v,
        attn_mask=attn_mask,
        is_causal=is_causal
    )


# 导出公共 API
__all__ = [
    'optimized_scaled_dot_product_attention',
    'optimized_sparse_attention',
    'fused_rope_and_attention',
]
