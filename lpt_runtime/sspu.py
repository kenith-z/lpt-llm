"""SSPU (Sequence-Segment Parallelism) 实现

序列分段并行，用于长序列训练加速。

核心思想：
- 将长序列分成多个 segment
- 每个 segment 独立计算 attention
- 跨 segment 通信优化
- KV cache 分段管理

参考：DeepSeek V4.1 序列并行实现
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Optional, Tuple, List
import math


class SequenceSegmentManager:
    """序列分段管理器

    管理序列的分段切分和重组。
    """

    def __init__(self, segment_size: int = 2048):
        """
        Args:
            segment_size: 每个 segment 的长度
        """
        self.segment_size = segment_size

    def split_sequence(
        self,
        x: torch.Tensor,
        dim: int = 1
    ) -> List[torch.Tensor]:
        """将序列切分为多个 segment

        Args:
            x: [..., L, ...] 输入张量
            dim: 序列维度

        Returns:
            segments: 切分后的 segment 列表
        """
        seq_len = x.size(dim)
        num_segments = math.ceil(seq_len / self.segment_size)

        segments = []
        for i in range(num_segments):
            start = i * self.segment_size
            end = min((i + 1) * self.segment_size, seq_len)

            # 使用 narrow 进行高效切片
            segment = x.narrow(dim, start, end - start)
            segments.append(segment)

        return segments

    def merge_segments(
        self,
        segments: List[torch.Tensor],
        dim: int = 1
    ) -> torch.Tensor:
        """合并多个 segment 为完整序列

        Args:
            segments: segment 列表
            dim: 序列维度

        Returns:
            x: 合并后的张量
        """
        return torch.cat(segments, dim=dim)


class SSPUKVCacheManager:
    """SSPU KV Cache 管理器

    管理分段的 KV cache。
    """

    def __init__(
        self,
        segment_size: int = 2048,
        num_layers: int = 32,
        num_kv_heads: int = 8,
        head_dim: int = 128,
        device: torch.device = torch.device('cpu'),
        dtype: torch.dtype = torch.float32,
    ):
        """
        Args:
            segment_size: segment 大小
            num_layers: 层数
            num_kv_heads: KV head 数量
            head_dim: head 维度
            device: 设备
            dtype: 数据类型
        """
        self.segment_size = segment_size
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.device = device
        self.dtype = dtype

        # 分段 KV cache
        # {layer_id: [(k_segment, v_segment), ...]}
        self.segmented_cache: dict[int, List[Tuple[torch.Tensor, torch.Tensor]]] = {}

    def init_cache(
        self,
        batch_size: int,
        max_segments: int = 8,
    ):
        """初始化缓存

        Args:
            batch_size: batch size
            max_segments: 最大 segment 数量
        """
        for layer_id in range(self.num_layers):
            self.segmented_cache[layer_id] = []

            for _ in range(max_segments):
                k_cache = torch.zeros(
                    batch_size, self.num_kv_heads, self.segment_size, self.head_dim,
                    device=self.device, dtype=self.dtype
                )
                v_cache = torch.zeros(
                    batch_size, self.num_kv_heads, self.segment_size, self.head_dim,
                    device=self.device, dtype=self.dtype
                )
                self.segmented_cache[layer_id].append((k_cache, v_cache))

    def update_segment(
        self,
        layer_id: int,
        segment_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        start_pos: int = 0,
    ):
        """更新某个 segment 的 KV cache

        Args:
            layer_id: 层 ID
            segment_idx: segment 索引
            k: [B, n_kv_heads, L, head_dim] key
            v: [B, n_kv_heads, L, head_dim] value
            start_pos: 在 segment 内的起始位置
        """
        if layer_id not in self.segmented_cache:
            return

        if segment_idx >= len(self.segmented_cache[layer_id]):
            return

        k_cache, v_cache = self.segmented_cache[layer_id][segment_idx]
        seq_len = k.size(2)

        # 更新 cache
        k_cache[:, :, start_pos:start_pos + seq_len, :] = k
        v_cache[:, :, start_pos:start_pos + seq_len, :] = v

    def get_segment(
        self,
        layer_id: int,
        segment_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """获取某个 segment 的 KV cache

        Args:
            layer_id: 层 ID
            segment_idx: segment 索引

        Returns:
            k_cache: [B, n_kv_heads, segment_size, head_dim]
            v_cache: [B, n_kv_heads, segment_size, head_dim]
        """
        if layer_id not in self.segmented_cache:
            raise KeyError(f"Layer {layer_id} not in cache")

        if segment_idx >= len(self.segmented_cache[layer_id]):
            raise IndexError(f"Segment {segment_idx} out of range")

        return self.segmented_cache[layer_id][segment_idx]

    def clear(self):
        """清空缓存"""
        self.segmented_cache.clear()


class SSPUAttention(nn.Module):
    """SSPU Attention 包装器

    支持序列分段的 attention 计算。

    跨段通信模式按段追加 KV，并在段之间传递 LayerState，确保前文上下文
    和返回状态连续。显式关闭跨段通信时，各段独立计算。
    """

    def __init__(
        self,
        attention_module: nn.Module,
        segment_size: int = 2048,
        cross_segment_comm: bool = True,
    ):
        """初始化 SSPU Attention 包装器

        Args:
            attention_module: 原始 attention 模块
            segment_size: 每个 segment 的大小（token 数量）
            cross_segment_comm: 是否启用跨段通信
        """
        super().__init__()
        self.attention = attention_module
        self.segment_size = segment_size
        self.cross_segment_comm = bool(cross_segment_comm)
        self.segment_manager = SequenceSegmentManager(segment_size)

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor = None,
        **kwargs
    ):
        """分段序列并行前向传播

        Args:
            x: [B, L, H] 输入
            position_ids: [B, L] 位置 ID，如果为 None 则自动生成
            **kwargs: 其他参数（rope_cache, attention_mask, segment_ids 等）

        Returns:
            如果 attention 返回单个张量：output [B, L, H]
            如果 attention 返回 (张量, LayerState)：(output [B, L, H], merged_state)

        注意：
            - 当前实现是串行分段，真正的并行需要分布式通信支持
            - 关闭 cross_segment_comm 时，各段按独立序列执行，状态也按该模式返回
            - 真实 Attention 返回 (output, layer_state) 时，需要正确处理 tuple 解包和状态合并
        """
        B, L, H = x.shape

        # 如果序列长度小于 segment_size，直接计算
        if L <= self.segment_size:
            return self.attention(x, position_ids=position_ids, **kwargs)

        # 生成每个段的 position_ids
        if position_ids is None:
            position_ids = torch.arange(L, device=x.device).unsqueeze(0).expand(B, -1)

        output_segments = []
        initial_state = kwargs.pop("layer_state", None)
        previous_state = initial_state
        if self.cross_segment_comm and getattr(self.attention, "indexer", None) is not None:
            # 未分段索引 Q 按整个调用的查询位置选频率，索引 K 则按最后一个
            # 已完成压缩组的组首选频率。保留两者，避免各段自行触发长窗切换。
            sparse = initial_state.sparse_attention if initial_state is not None else None
            end_pos = L + (sparse.token_count if sparse is not None else 0)
            ratio = self.attention.compress_ratio
            kwargs["index_rope_lengths"] = (
                int(position_ids.max().item()) + 1,
                max(0, end_pos // ratio - 1) * ratio + 1,
            )
        shared_sparse_state = kwargs.pop("shared_sparse_state", None)
        # 关闭 KV 时不创建临时页，也不截断梯度。每段重算本次调用的
        # 可见前缀，只取新增位置的输出；代价是重复计算较早的 token。
        replay_prefix = self.cross_segment_comm and not kwargs.get("use_kv_cache", True)
        page_cache = getattr(self.attention, "paged_kv_cache", None)
        defer_fp4 = self.cross_segment_comm and not replay_prefix and getattr(page_cache, "quant_enabled", False)
        for start in range(0, L, self.segment_size):
            end = min(start + self.segment_size, L)
            query_start = 0 if replay_prefix else start
            segment_kwargs = dict(kwargs)
            if defer_fp4:
                # 完整 prefill 在块内使用原精度 KV。仅跨调用的页需要量化。
                segment_kwargs["defer_page_write"] = end < L
            if self.cross_segment_comm:
                segment_kwargs["layer_state"] = initial_state if replay_prefix else previous_state
            if shared_sparse_state is not None:
                # 后续索引层应消费源层在同一分段产生的候选及压缩组。
                segment_kwargs["shared_sparse_state"] = shared_sparse_state.setdefault(start, {})

            for name in ("attention_mask", "segment_ids"):
                metadata = kwargs.get(name)
                if metadata is None:
                    continue
                # 元数据末端对应本次输入末端；宽度差包含调用之前的历史。
                history = metadata.size(-1) - L
                key_start = 0 if self.cross_segment_comm else history + start
                key_end = history + end
                if metadata.dim() == 2:
                    segment_kwargs[name] = metadata[:, key_start:key_end]
                elif metadata.dim() == 4:
                    rows = slice(None) if metadata.size(-2) == 1 else slice(
                        metadata.size(-2) - L + query_start, metadata.size(-2) - L + end
                    )
                    segment_kwargs[name] = metadata[:, :, rows, key_start:key_end]
            result = self.attention(
                x[:, query_start:end], position_ids=position_ids[:, query_start:end], **segment_kwargs
            )
            if isinstance(result, tuple):
                output_segment, previous_state = result
            else:
                output_segment = result
            output_segments.append(output_segment[:, start - query_start:])

        # 合并输出张量
        output = self.segment_manager.merge_segments(output_segments, dim=1)

        # 跨段模式返回最后一段状态，供后续 decode 继续追加页池。
        if isinstance(result, tuple):
            return output, previous_state

        return output


def enable_sspu(
    model: nn.Module,
    segment_size: int = 2048,
    cross_segment_comm: bool = True,
) -> nn.Module:
    """为模型启用 SSPU

    将模型中的 Attention 层替换为 SSPUAttention。

    Args:
        model: 原始模型
        segment_size: segment 大小
        cross_segment_comm: 是否启用跨段通信

    Returns:
        model: 启用 SSPU 的模型
    """
    # 遍历模型，查找 Attention 层
    for name, module in model.named_children():
        # 如果是 Attention 层，包装为 SSPUAttention
        if 'attn' in name.lower() or 'attention' in name.lower():
            if isinstance(module, nn.Module) and not isinstance(module, SSPUAttention):
                sspu_attn = SSPUAttention(
                    module,
                    segment_size=segment_size,
                    cross_segment_comm=cross_segment_comm,
                )
                setattr(model, name, sspu_attn)

        # 递归处理子模块
        elif isinstance(module, nn.Module):
            enable_sspu(module, segment_size, cross_segment_comm)

    return model


# 导出公共 API
__all__ = [
    'SequenceSegmentManager',
    'SSPUKVCacheManager',
    'SSPUAttention',
    'enable_sspu',
]
