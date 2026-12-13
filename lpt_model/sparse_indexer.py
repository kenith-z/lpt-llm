"""V4.1 Sparse Attention Indexer 实现

Indexer 为每个 query 选择 topk 个最相关的压缩位置：
- 独立的索引 Q/K 投影与分块打分
- 通过 weights_proj 学习头权重组合
- 支持两级 topk：候选块过滤 + 精细选择
- 返回稀疏索引供 sparse_attn 使用

参考：deepseekv41/model.py line 488-581
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# 每块 [批次, 查询, 头, 压缩组] 打分张量的元素预算，半精度下约 16 MiB。
_SCORE_TILE_ELEMENTS = 8 * 1024 * 1024


class Indexer(nn.Module):
    """为每个 query 选择 topk 个压缩位置

    核心机制：
    1. 独立的 Q 投影（从共享的 q_lora_rank）
    2. 独立的 K 投影（从 compressor 的 latent）
    3. 计算 attention score 并通过 weights_proj 组合
    4. TopK 选择，返回位置索引

    两级 TopK（可选）：
    - Level 1: candidate_source_layer 按块粗选
    - Level 2: 在候选块内精细选择

    Args:
        config: ModelConfig 配置
        layer_id: 当前层 id
    """

    def __init__(self, config, layer_id: int):
        super().__init__()

        self.layer_id = layer_id
        self.compress_ratio = config.sparse_compress_ratio
        self.index_topk = config.sparse_index_topk
        self.n_heads = config.sparse_index_n_heads
        self.index_head_dim = config.sparse_index_head_dim
        self.q_lora_rank = config.q_lora_rank
        self.rope_head_dim = config.qk_rope_head_dim
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size
        self.layer_norm_eps = config.layer_norm_eps

        # 索引源层负责把共享 latent 投影为 index K。KV 压缩源和索引源
        # 可以是不同层，因此不能用 sparse_kv_source_layers 判断 owns_k。
        self.owns_k = layer_id in config.sparse_index_source_layers

        # 两级 TopK 配置
        self.is_candidate_source = layer_id == config.sparse_candidate_source_layer
        self.uses_candidates = 0 <= config.sparse_candidate_source_layer < layer_id
        self.candidate_topk_blocks = config.sparse_candidate_topk_blocks
        self.candidate_block_size = config.sparse_candidate_block_size

        # Softmax scale
        self.softmax_scale = self.index_head_dim ** -0.5

        # Q 投影：从 q_lora_rank 到 index heads
        self.wq_b = nn.Linear(
            self.q_lora_rank,
            self.n_heads * self.index_head_dim,
            dtype=torch.bfloat16,
            bias=False
        )

        # 头权重投影
        self.weights_proj = nn.Linear(
            self.hidden_size,
            self.n_heads,
            dtype=torch.bfloat16,
            bias=False
        )

        # 如果拥有 K，创建 K 投影
        if self.owns_k:
            self.wk = nn.Linear(
                self.head_dim,
                self.index_head_dim,
                dtype=torch.bfloat16,
                bias=False
            )
            self.k_norm = nn.RMSNorm(self.index_head_dim, eps=self.layer_norm_eps)

            # 修复问题5：移除模块级缓存，改为使用请求状态中的缓存
            # K cache 将从 previous_index_k 读取，不再使用模块级 buffer

        # RoPE freqs_cis（需要从 Attention 层传入）
        self.freqs_cis = None

    def forward(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        latent: torch.Tensor | None,
        start_pos: int,
        offset: int,
        rope_cache,
        position_ids: torch.Tensor | None = None,
        shared_index_k: torch.Tensor | None = None,
        shared_candidates: torch.Tensor | None = None,
        previous_index_k: torch.Tensor | None = None,
        segment_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        index_rope_lengths: tuple[int, int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        计算每个 query 的 topk 压缩位置索引

        Args:
            x: [batch, seq_len, hidden_size] - 原始输入（用于 weights_proj）
            qr: [batch, seq_len, q_lora_rank] - Q 的低秩表示
            latent: [batch, n_latents, head_dim] 或 None - 压缩后的 latent（未 RoPE）
            start_pos: 当前位置
            offset: 索引偏移（用于多源拼接）
            rope_cache: LongRoPE2 对象（用于计算 RoPE）
            position_ids: [batch, seq_len] - 位置 ID
            shared_index_k: 共享的 index K cache（非源层使用）
            shared_candidates: 共享的候选块 mask（Level 2 使用）
            previous_index_k: [batch, n_compressed, index_head_dim] - 上一次的 index K cache

        Returns:
            (topk_idxs, new_index_k):
                - topk_idxs: [batch, seq_len, index_topk] (int32)
                    - 每个 query 的 topk 压缩位置索引
                    - 不可达位置标记为 -1
                    - 索引已加上 offset
                - new_index_k: [batch, n_compressed, index_head_dim] 或 None
                    - 更新后的 index K cache（仅源层返回）
        """
        bsz, seqlen, _ = x.size()
        ratio = self.compress_ratio
        end_pos = start_pos + seqlen

        query_length, key_length = index_rope_lengths or (None, None)
        index_k_cache = previous_index_k

        # 1. 更新 index K cache（如果是源层且有新 latent）
        if self.owns_k and latent is not None:
            # 修复 D：保持 dtype 一致性，避免 BF16 模型的 dtype mismatch
            # K 投影和归一化
            k = self.k_norm(self.wk(latent))

            # 计算压缩位置的 position_ids
            # latent 代表每组的第一个 token，位置为 j * ratio
            n_groups = latent.size(1)
            first_group = start_pos // ratio
            compress_positions = ratio * torch.arange(
                first_group, first_group + n_groups, device=x.device, dtype=torch.long
            ).unsqueeze(0).expand(bsz, -1)

            # 应用 RoPE（使用 LongRoPE）
            k_nope = k[..., :-self.rope_head_dim]
            k_rope = k[..., -self.rope_head_dim:]  # [batch, n_groups, rope_dim]

            # 转换为 [batch, 1, n_groups, rope_dim] 以匹配 RoPE 接口（单头）
            k_rope = k_rope.unsqueeze(1)  # [batch, 1, n_groups, rope_dim]

            k_rope = rope_cache.apply_to_query(k_rope, compress_positions, sequence_length=key_length)
            k_rope = k_rope.squeeze(1)  # [batch, n_groups, rope_dim]

            k = torch.cat([k_nope, k_rope], dim=-1)

            # 仅保存已完成的组，新请求分支不会改写传入的历史。
            index_k_cache = k if previous_index_k is None else torch.cat(
                (previous_index_k[:, :first_group].to(k), k), dim=1
            )

        # 2. 读取 index K（源层用自己的，非源层用共享的）
        if self.owns_k:
            index_k = index_k_cache[:bsz, : end_pos // ratio]
        else:
            index_k = shared_index_k[:bsz, : end_pos // ratio]

        # 3. 计算 index Q
        q = self.wq_b(qr).unflatten(-1, (self.n_heads, self.index_head_dim))

        # 应用 RoPE（使用 LongRoPE）
        q_nope = q[..., :-self.rope_head_dim]
        q_rope = q[..., -self.rope_head_dim:]  # [batch, seq_len, n_heads, rope_dim]

        # 转换为 [batch, n_heads, seq_len, rope_dim] 以匹配 RoPE 接口
        q_rope = q_rope.transpose(1, 2)  # [batch, n_heads, seq_len, rope_dim]

        # 生成 position_ids
        if position_ids is None:
            position_ids = torch.arange(
                start_pos, end_pos,
                device=x.device, dtype=torch.long
            ).unsqueeze(0).expand(bsz, -1)

        q_rope = rope_cache.apply_to_query(q_rope, position_ids, sequence_length=query_length)

        # 转换回 [batch, seq_len, n_heads, rope_dim]
        q_rope = q_rope.transpose(1, 2)

        q = torch.cat([q_nope, q_rope], dim=-1).to(dtype=index_k.dtype)
        selected = self._select_topk(
            x, q, index_k, start_pos, offset, segment_ids, attention_mask, shared_candidates,
        )
        return selected, index_k_cache if self.owns_k else None

    @torch.no_grad()
    def _select_topk(self, x, q, index_k, start_pos, offset, segment_ids, attention_mask, shared_candidates):
        """选择结果只有整数索引或布尔掩码，分块打分无需保留反向图。"""
        bsz, seqlen, _ = x.shape
        ratio = self.compress_ratio
        end_pos = start_pos + seqlen
        group_count = end_pos // ratio
        weights = self.weights_proj(x) * (self.softmax_scale * self.n_heads ** -0.5)
        compress_lens = (torch.arange(start_pos + 1, end_pos + 1, device=x.device) // ratio).unsqueeze(-1)
        group_positions = torch.arange(group_count, device=x.device)

        # 压缩组从全局位置 0 起算，外部元数据则以当前 token 结尾。
        grouped_length = group_count * ratio
        if segment_ids is not None:
            segments = F.pad(segment_ids, (end_pos - segment_ids.size(1), 0))
            groups = segments[:, :grouped_length].unflatten(1, (-1, ratio))
            group_id = groups[:, :, 0]
            same_segment = (groups == group_id.unsqueeze(-1)).all(-1) & group_id.ne(0)
            query_segments = segment_ids[:, -seqlen:]
        if attention_mask is not None:
            # 无历史 mask 的常规续写默认历史有效。压缩器池化时已排除
            # 部分组中的 padding，整组 padding 则不能参与路由。
            active = F.pad(attention_mask, (end_pos - attention_mask.size(1), 0), value=1)
            has_tokens = active[:, :grouped_length].unflatten(1, (-1, ratio)).bool().any(-1)

        # 仅按查询分块，保留每一行完整的压缩组轴，避免局部 TopK 合并改变并列选择。
        rows = max(1, _SCORE_TILE_ELEMENTS // max(1, bsz * self.n_heads * group_count))
        topk = min(self.index_topk, group_count)
        selections = []
        for start in range(0, seqlen, rows):
            tile = slice(start, start + rows)
            scores = torch.einsum("bshd,btd->bsht", q[:, tile], index_k)
            # 共享 K 和头权重精度不同时保留乘法的类型提升，避免接近的分数被截成并列。
            scores.relu_()
            scale = weights[:, tile, :, None]
            scores = (scores.mul_(scale) if scores.dtype == scale.dtype else scores * scale).sum(dim=2)
            scores.masked_fill_(group_positions >= compress_lens[tile], -torch.inf)
            if segment_ids is not None:
                visible = same_segment[:, None, :] & (group_id[:, None, :] == query_segments[:, tile, None])
                scores.masked_fill_(~visible, -torch.inf)
            if attention_mask is not None:
                scores.masked_fill_(~has_tokens[:, None, :], -torch.inf)

            if self.is_candidate_source:
                selections.append(select_candidate_blocks(
                    scores, compress_lens[tile], self.candidate_topk_blocks, self.candidate_block_size,
                ))
                continue
            if self.uses_candidates:
                scores.masked_fill_(~shared_candidates[:, tile], -torch.inf)
            idxs = scores.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values
            valid = scores.gather(-1, idxs).isfinite()
            selections.append(torch.where(valid, idxs + offset, -1).int())

        return selections[0] if len(selections) == 1 else torch.cat(selections, dim=1)


def select_candidate_blocks(
    logits: torch.Tensor,
    compress_lens: torch.Tensor | int,
    topk_blocks: int,
    block_size: int,
) -> torch.Tensor:
    """Level 1: 选择 topk 个候选块

    Args:
        logits: [..., n_positions] - 每个位置的分数
        compress_lens: int 或 [...] - 每个 query 可见的位置数
        topk_blocks: 保留的块数
        block_size: 每个块的大小

    Returns:
        mask: [..., n_positions] (bool) - 候选块 mask
    """
    width = logits.size(-1)

    # 1. 按块取最大分数
    scores = F.pad(logits, (0, -width % block_size), value=-torch.inf)
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)

    # 2. 包含最新 token 的块固定保留（避免被旧的完整块超越）
    last = (compress_lens - 1) // block_size
    latest_visible = (torch.arange(num_blocks, device=logits.device) == last) & scores.isfinite()
    scores = scores.masked_fill(latest_visible, torch.inf)

    # 3. TopK 块
    top = scores.topk(min(topk_blocks, num_blocks), dim=-1)

    # 4. 生成 mask
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(
        -1, top.indices, top.values > -torch.inf
    )

    # 5. 展开回位置粒度
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]
