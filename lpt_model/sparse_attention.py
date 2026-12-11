"""V4.1 Sparse Attention 实现（参考 deepseekv41/kernel.py line 310-403）

实现 V4.1 的 sparse attention，支持：
1. K/V 共享：单个 head_dim 向量同时作为 K 和 V
2. 稀疏索引：通过 topk_idxs 指定每个 query 关注的位置
3. Attention Sink：首个 token 的 learnable bias
4. 数值稳定的 softmax
"""

import torch
import torch.nn.functional as F


def sparse_attn_pytorch(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """
    纯 PyTorch 实现 V4.1 sparse attention

    参考：deepseekv41/kernel.py line 310-403

    Args:
        q: [batch, seq_q, num_heads, head_dim] - Query
        kv: [batch, seq_kv, head_dim] - 共享的 K/V（V4.1: 单个向量）
        attn_sink: [num_heads] - Attention sink bias
        topk_idxs: [batch, seq_q, topk] - 稀疏索引（-1 表示无效）
        scale: float - Softmax scale (1 / sqrt(head_dim))

    Returns:
        o: [batch, seq_q, num_heads, head_dim] - Output
    """
    batch, seq_q, num_heads, _ = q.shape
    topk = topk_idxs.size(-1)

    # 1. 处理无效索引（-1）
    valid_mask = (topk_idxs >= 0)  # [batch, seq_q, topk]
    indices = topk_idxs.clamp(min=0)  # 将 -1 替换为 0（后续用 mask 过滤）

    # 直接索引原始 KV，使重复位置的梯度累加到对应样本的 KV 行。
    # 若先将 KV 扩展到 query 维再 gather，反向会分配 [B, Q, KV长度, D] 的临时梯度。
    batch_indices = torch.arange(batch, device=kv.device)[:, None, None]
    kv_gathered = kv[batch_indices, indices]  # [batch, seq_q, topk, head_dim]

    # 3. Compute attention scores
    # q: [batch, seq_q, num_heads, head_dim]
    # kv_gathered: [batch, seq_q, topk, head_dim]
    # scores: [batch, seq_q, num_heads, topk]
    q_scaled = q * scale
    scores = torch.einsum('bqhd,bqkd->bqhk', q_scaled, kv_gathered)

    # 4. Mask invalid positions
    scores = scores.masked_fill(~valid_mask.unsqueeze(2), float('-inf'))

    # 5. Add attention sink
    # V4.1 kernel: sink 在 softmax 时加入分母，但不贡献输出
    # 实现方式：在 topk 维度扩展一个位置用于 sink
    # attn_sink: [num_heads] → [1, 1, num_heads, 1]
    attn_sink_expanded = attn_sink.view(1, 1, num_heads, 1)
    scores_with_sink = torch.cat([scores, attn_sink_expanded.expand(batch, seq_q, -1, 1)], dim=-1)
    # scores_with_sink: [batch, seq_q, num_heads, topk+1]

    # 6. Softmax
    attn_weights = F.softmax(scores_with_sink, dim=-1)
    # attn_weights: [batch, seq_q, num_heads, topk+1]

    # 7. 分离 sink 权重和 KV 权重
    kv_weights = attn_weights[..., :topk]  # [batch, seq_q, num_heads, topk]
    # sink_weights = attn_weights[..., topk:]  # [batch, seq_q, num_heads, 1] - 不需要使用

    # 8. Weighted sum（V = K，使用 kv_gathered）
    # kv_weights: [batch, seq_q, num_heads, topk]
    # kv_gathered: [batch, seq_q, topk, head_dim]
    # output: [batch, seq_q, num_heads, head_dim]
    output = torch.einsum('bqhk,bqkd->bqhd', kv_weights, kv_gathered)

    return output


def sparse_attn(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    """
    V4.1 sparse attention 的 PyTorch 实现

    与 V4.1 kernel.py (line 392-403) 接口完全一致
    """
    return sparse_attn_pytorch(q, kv, attn_sink, topk_idxs, softmax_scale)
