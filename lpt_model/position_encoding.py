"""LongRoPE2 位置编码适配层。

这里不再手写一套“像 LongRoPE2”的实现，而是直接以官方下载的
`lpt_model.longrope` 三个 rotary 组件为底层：
- LongRoPEScaledRotaryEmbedding
- DynamicLongRoPEScaledRotaryEmbedding
- MixedLongRoPEScaledRotaryEmbedding

当前 LPT 推理仍采用 factor-switch inference：
- 短上下文使用原始 RoPE
- 超过 original_max_len 后切到静态 LongRoPE
- 中途跨阈值时需要重建 layer_states

训练侧可以独立选择 static / dynamic / mixed。mixed 模式按 position_ids 判断
原始窗口，因此能兼容 sequence packing 后每个样本各自从 0 开始的位置编号。
"""

import torch
import torch.nn as nn

from lpt_config import (
    LONGROPE2_DYNAMIC_EMBEDDING_MODE,
    LONGROPE2_MIXED_EMBEDDING_MODE,
    LONGROPE2_STATIC_EMBEDDING_MODE,
)

from .longrope import (
    DynamicLongRoPEScaledRotaryEmbedding,
    LongRoPEScaledRotaryEmbedding,
    MixedLongRoPEScaledRotaryEmbedding,
)


def _rotate_half(x):
    """把最后一个维度拆成两半并交换符号，形成 RoPE 的旋转基元。"""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _normalize_long_factors(head_dim, original_max_len, target_length, long_factors):
    """把标量、None 或向量形式的 long_factors 统一成逐维列表。"""
    rotary_dims = head_dim // 2

    if long_factors is None:
        return [max(target_length / original_max_len, 1.0)] * rotary_dims
    if isinstance(long_factors, (int, float)):
        return [float(long_factors)] * rotary_dims

    return list(long_factors)


class LongRoPE2RotaryPositionEncoding(nn.Module):
    """LPT 对 LongRoPE2 官方 rotary 组件的适配层。"""

    def __init__(
        self,
        head_dim,
        max_seq_len,
        base=10000.0,
        original_max_len=2048,
        target_length=None,
        long_factors=None,
        magnitude_scaling_policy="su",
        mscale_factors=None,
        embedding_mode=LONGROPE2_MIXED_EMBEDDING_MODE,
        mixed_original_window=None,
        beta_fast=32.0,
        beta_slow=1.0,
        yarn_attention_factor=None,
    ):
        super().__init__()
        self.original_max_len = original_max_len
        self.target_length = target_length
        self.embedding_mode = str(embedding_mode)
        if mixed_original_window is None:
            mixed_original_window = original_max_len
        self.mixed_original_window = int(mixed_original_window)
        self.rescale_factors = _normalize_long_factors(
            head_dim=head_dim,
            original_max_len=original_max_len,
            target_length=target_length,
            long_factors=long_factors,
        )
        # original / long / dynamic 三套 embedding 共存，便于按 profile 切换训练与推理策略。

        self.original_embedding = LongRoPEScaledRotaryEmbedding(
            dim=head_dim,
            rescale_factors=[1.0] * (head_dim // 2),
            max_position_embeddings=original_max_len,
            original_max_position_embeddings=original_max_len,
            base=base,
            magnitude_scaling_policy="1.0",
            model_type="LPT",
            beta_fast=beta_fast,
            beta_slow=beta_slow,
            yarn_attention_factor=yarn_attention_factor,
        )
        self.long_embedding = LongRoPEScaledRotaryEmbedding(
            dim=head_dim,
            rescale_factors=self.rescale_factors,
            max_position_embeddings=target_length,
            original_max_position_embeddings=original_max_len,
            base=base,
            magnitude_scaling_policy=magnitude_scaling_policy,
            model_type="LPT",
            mscale_factors=mscale_factors,
            beta_fast=beta_fast,
            beta_slow=beta_slow,
            yarn_attention_factor=yarn_attention_factor,
        )
        self.dynamic_embedding = DynamicLongRoPEScaledRotaryEmbedding(
            dim=head_dim,
            rescale_factors=self.rescale_factors,
            max_position_embeddings=target_length,
            original_max_position_embeddings=original_max_len,
            base=base,
            magnitude_scaling_policy=magnitude_scaling_policy,
            model_type="LPT",
            mscale_factors=mscale_factors,
            beta_fast=beta_fast,
            beta_slow=beta_slow,
            yarn_attention_factor=yarn_attention_factor,
        )

        self.max_seq_len = max_seq_len

    def should_use_rescaled_rope(self, position_ids=None, sequence_length=None):
        """判断当前位置是否已经越过原始窗口，需要使用 rescaled RoPE。"""
        if sequence_length is None:
            sequence_length = position_ids.max().item() + 1
        return sequence_length > self.original_max_len

    def _forward_cos_sin(self, embedding, q, position_ids, sequence_length=None):
        """调用底层 LongRoPE 组件，取出 cos/sin 缓存。"""
        seq_len = (
            int(sequence_length)
            if sequence_length is not None
            else int(position_ids.max().item()) + 1
        )
        return embedding(q, position_ids, seq_len=seq_len)

    def _lookup_mixed_cos_sin(self, q, position_ids, sequence_length=None):
        """mixed 模式下按 position_ids 划分原始窗口与长窗区域。"""
        original_cos, original_sin = self._forward_cos_sin(
            self.original_embedding,
            q,
            position_ids,
            sequence_length=sequence_length,
        )
        long_cos, long_sin = self._forward_cos_sin(
            self.long_embedding,
            q,
            position_ids,
            sequence_length=sequence_length,
        )
        original_window_mask = position_ids.lt(self.mixed_original_window).unsqueeze(-1)
        cos = torch.where(original_window_mask, original_cos, long_cos)
        sin = torch.where(original_window_mask, original_sin, long_sin)
        return cos, sin

    def _lookup_rescaled_cos_sin(self, q, position_ids, sequence_length=None):
        """在 dynamic / mixed / static 三类 rescaled 策略之间选择。"""
        if self.embedding_mode == LONGROPE2_DYNAMIC_EMBEDDING_MODE:
            return self._forward_cos_sin(
                self.dynamic_embedding,
                q,
                position_ids,
                sequence_length=sequence_length,
            )
        if self.embedding_mode == LONGROPE2_MIXED_EMBEDDING_MODE:
            return self._lookup_mixed_cos_sin(
                q,
                position_ids,
                sequence_length=sequence_length,
            )
        return self._forward_cos_sin(
            self.long_embedding,
            q,
            position_ids,
            sequence_length=sequence_length,
        )

    def _lookup_cos_sin(self, q, position_ids, sequence_length=None):
        """按调用方提供的有效长度选择短窗或长窗。"""
        if sequence_length is None:
            sequence_length = int(position_ids.max().item()) + 1
        else:
            sequence_length = int(sequence_length)
        if self.should_use_rescaled_rope(sequence_length=sequence_length):
            cos, sin = self._lookup_rescaled_cos_sin(
                q,
                position_ids,
                sequence_length=sequence_length,
            )
        else:
            cos, sin = self._forward_cos_sin(
                self.original_embedding,
                q,
                position_ids,
                sequence_length=sequence_length,
            )
        return cos.unsqueeze(1), sin.unsqueeze(1)

    def build_mixed_embedding(self, start_token_idx, original_embeddings, device=None):
        """暴露 MixedLongRoPE 组件，便于后续训练/实验直接复用。"""
        return MixedLongRoPEScaledRotaryEmbedding(
            dim=self.original_embedding.dim,
            rescale_factors=self.rescale_factors,
            start_token_idx=start_token_idx,
            original_embeddings=original_embeddings,
            max_position_embeddings=self.long_embedding.max_position_embeddings,
            original_max_position_embeddings=self.long_embedding.original_max_position_embeddings,
            base=self.long_embedding.base,
            magnitude_scaling_policy="su",
            model_type="LPT",
            device=device,
        )

    def apply_to_query(self, q, position_ids, sequence_length=None):
        """只对 Q 应用 RoPE，供单边注入路径复用。"""
        cos, sin = self._lookup_cos_sin(
            q,
            position_ids,
            sequence_length=sequence_length,
        )
        return (q * cos) + (_rotate_half(q) * sin)

    def apply_to_query_and_key(self, q, k, position_ids, sequence_length=None):
        """同时对 Q/K 应用 RoPE，供标准 Attention 路径复用。"""
        cos, sin = self._lookup_cos_sin(
            q,
            position_ids,
            sequence_length=sequence_length,
        )
        q_out = (q * cos) + (_rotate_half(q) * sin)
        k_out = (k * cos) + (_rotate_half(k) * sin)
        return q_out, k_out

    def forward(self, q, k, position_ids, sequence_length=None):
        return self.apply_to_query_and_key(
            q,
            k,
            position_ids,
            sequence_length=sequence_length,
        )


def build_rotary_position_encoding(config, max_seq_len, *, embedding_mode=None):
    """根据 ModelConfig 构造 LongRoPE2 位置编码。"""
    # 这里不直接读取全局默认值，而是以 checkpoint / config 中的显式字段为准，
    # 这样训练、推理和评测在切换 LongRoPE2 策略时不会悄悄漂移。
    if embedding_mode is None:
        embedding_mode = config.longrope2_inference_embedding_mode
    return LongRoPE2RotaryPositionEncoding(
        head_dim=config.rotary_head_dim,
        max_seq_len=max_seq_len,
        base=config.rope_base,
        original_max_len=config.original_max_len,
        target_length=config.longrope2_target_length,
        long_factors=config.longrope2_long_factors,
        magnitude_scaling_policy=config.longrope2_magnitude_scaling_policy,
        mscale_factors=config.longrope2_mscale_factors,
        embedding_mode=embedding_mode,
        mixed_original_window=config.longrope2_mixed_original_window,
        beta_fast=config.yarn_beta_fast,
        beta_slow=config.yarn_beta_slow,
        yarn_attention_factor=config.yarn_attention_factor,
    )
