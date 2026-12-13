"""MLA 滑窗索引、共享 KV 稀疏注意力及其 PyTorch 对照实现。"""

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


# 仅限制每块展开的 KV。头维 192、窗口 512 时，4096 个 BF16 查询整段展开需 768 MiB。
_KV_BLOCK_BYTES = 64 * 1024 * 1024


def build_window_indices(
    batch_size, query_length, key_length, window_size, *, device, attention_mask=None, segment_ids=None,
):
    """批量生成局部 KV 下标。查询对应键序列末尾，短窗口从左排列并在右侧补 -1。"""
    positions = torch.arange(key_length - query_length, key_length, device=device, dtype=torch.int32)
    offsets = torch.arange(window_size, device=device, dtype=torch.int32)
    starts = (positions - window_size + 1).clamp_min_(0)
    indices = starts[:, None] + offsets
    visible = indices <= positions[:, None]
    # 窗口尚未填满时，右端补位不能越界读取元数据。补位最终仍由 visible 屏蔽。
    indices.clamp_max_(key_length - 1)
    # 未传掩码时，模型补的全 1 张量只有本次查询的宽度，不含历史键。
    if attention_mask is not None and attention_mask.size(1) >= key_length:
        visible = visible & attention_mask[:, -key_length:].bool()[:, indices]
    if segment_ids is not None and segment_ids.size(1) >= key_length:
        key_segments = segment_ids[:, -key_length:][:, indices]
        query_segments = segment_ids[:, -query_length:, None]
        visible = visible & (key_segments == query_segments) & (query_segments != 0)
    return indices.expand(batch_size, -1, -1).masked_fill(~visible, -1)


def sparse_attn_pytorch(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """整段 PyTorch 对照。Q 为 [B, Q, H, D]，所有头共享 [B, K, D] 的 KV。"""
    # 直接索引原始 KV，使重复位置的梯度累加到对应样本的 KV 行。
    batch_indices = torch.arange(q.size(0), device=kv.device)[:, None, None]
    kv_gathered = kv[batch_indices, topk_idxs.clamp_min(0)]
    return _attend(q, kv_gathered, attn_sink, topk_idxs, scale)


def _attend(q, kv_gathered, attn_sink, topk_idxs, scale):
    """每行同时归一化所有可见位置与 sink，只有可见 KV 参与输出加权。"""
    batch, seq_q, num_heads, _ = q.shape
    scores = torch.einsum("bqhd,bqkd->bqhk", q * scale, kv_gathered)
    scores = scores.masked_fill(topk_idxs.unsqueeze(2) < 0, -torch.inf)
    # 即使整行都不可见，sink 仍为 softmax 提供唯一有限值，因而输出为零。
    sink = attn_sink.view(1, 1, num_heads, 1).expand(batch, seq_q, -1, 1)
    weights = F.softmax(torch.cat((scores, sink), dim=-1), dim=-1)
    return torch.einsum("bqhk,bqkd->bqhd", weights[..., :-1], kv_gathered)


def sparse_attn(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    """按查询分块。每行保留完整候选和一次 sink 归一化，不改变稀疏索引的顺序。"""
    row_bytes = q.size(0) * topk_idxs.size(-1) * kv.size(-1) * kv.element_size()
    if q.size(1) * row_bytes <= _KV_BLOCK_BYTES:
        return sparse_attn_pytorch(q, kv, attn_sink, topk_idxs, softmax_scale)

    # 整块用 2 的幂行数，减少不规则矩阵形状引起的舍入差异，末块只算剩余查询。
    max_rows = max(1, _KV_BLOCK_BYTES // row_bytes)
    block_size = 1 << (max_rows.bit_length() - 1)
    # 训练时只保存原始 KV 与索引。否则 autograd 会一直持有所有块展开的 KV。
    recompute = torch.is_grad_enabled() and (q.requires_grad or kv.requires_grad or attn_sink.requires_grad)
    outputs = []
    for start in range(0, q.size(1), block_size):
        rows = slice(start, start + block_size)
        queries, indices = q[:, rows], topk_idxs[:, rows]
        if recompute:
            # 训练沿用直接索引的反向累加顺序，避免 gather 在确定性反向中的额外开销。
            out = checkpoint(
                sparse_attn_pytorch, queries, kv, attn_sink, indices, softmax_scale,
                use_reentrant=False, preserve_rng_state=False,
            )
        else:
            # 只展平每个样本内的查询和候选，沿连续通道整行读取，索引在通道维用零步长广播。
            take = indices.clamp_min(0).long().flatten(1).unsqueeze(-1).expand(-1, -1, kv.size(-1))
            gathered = kv.gather(1, take).unflatten(1, indices.shape[1:])
            out = _attend(queries, gathered, attn_sink, indices, softmax_scale)
            del gathered
        outputs.append(out)
    return torch.cat(outputs, dim=1)
