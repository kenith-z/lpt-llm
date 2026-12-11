"""LPT v2 请求级状态骨架。

本模块只定义状态边界与生命周期元数据，不承载具体算子实现。
Paged KV、RetNetAssist 与 xLSTMAssist 必须物理隔离，避免缓存裁剪误伤辅助状态。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import torch


ATTENTION_LAYER_STATE_V2_TYPE = "attention_layer_state_v2"
RETNET_ASSIST_STATE_TYPE = "retnet_assist_state"
MOE_LAYER_STATE_TYPE = "moe_layer_state"
XLSTM_MEMORY_STATE_TYPE = "xlstm_memory_state"




@dataclass(frozen=True)
class StateReleaseMetadata:
    """request-bound 状态释放元数据。"""

    request_id: str
    released: bool = False
    release_reason: str | None = None
    released_at_token_count: int | None = None

    def __post_init__(self):
        """规范化字段类型。"""
        object.__setattr__(self, "request_id", str(self.request_id))
        if self.released_at_token_count is not None:
            object.__setattr__(self, "released_at_token_count", int(self.released_at_token_count))

    def mark_released(self, reason, token_count=None):
        """标记为显式释放；Paged KV 裁剪不应调用这个入口。"""
        return replace(
            self,
            released=True,
            release_reason=str(reason),
            released_at_token_count=None if token_count is None else int(token_count),
        )

    def to_dict(self):
        """转换为可写入 checkpoint/runtime metadata 的轻量字典。"""
        return {
            "request_id": self.request_id,
            "released": self.released,
            "release_reason": self.release_reason,
            "released_at_token_count": self.released_at_token_count,
        }


@dataclass(frozen=True)
class PagedKVReference:
    """Paged KV 页表引用，只保存 Attention 局部窗口真实 token 的 K/V。"""

    request_id: str
    layer_index: int
    page_ids: tuple[int, ...] = ()
    token_count: int = 0
    window_token_count: int = 0
    row_token_counts: Any = None
    row_window_token_counts: Any = None

    def __post_init__(self):
        """规范化字段类型。"""
        object.__setattr__(self, "request_id", str(self.request_id))
        object.__setattr__(self, "layer_index", int(self.layer_index))
        object.__setattr__(self, "page_ids", tuple(int(page_id) for page_id in self.page_ids))
        object.__setattr__(self, "token_count", int(self.token_count))
        object.__setattr__(self, "window_token_count", int(self.window_token_count))
        for name in ("row_token_counts", "row_window_token_counts"):
            value = getattr(self, name)
            if value is not None and hasattr(value, "to"):
                object.__setattr__(self, name, value.to(dtype=torch.long))

    def trim(self, kept_page_ids, *, token_count=None, window_token_count=None):
        """返回裁剪后的 Paged KV 引用，不触碰任何 Assist state。"""
        return replace(
            self,
            page_ids=tuple(int(page_id) for page_id in kept_page_ids),
            token_count=self.token_count if token_count is None else int(token_count),
            window_token_count=(
                self.window_token_count
                if window_token_count is None
                else int(window_token_count)
            ),
        )

    def to_dict(self):
        """序列化页表引用；不包含真实 K/V 张量内容。"""
        return {
            "request_id": self.request_id,
            "layer_index": self.layer_index,
            "page_ids": list(self.page_ids),
            "token_count": self.token_count,
            "window_token_count": self.window_token_count,
        }


@dataclass(frozen=True)
class SparseAttentionState:
    """Sparse Attention 压缩 latent 和索引 K 缓存状态。

    用于跨层共享压缩结果：
    - compress_latent: 压缩后的 KV latent（RoPE 前），供 Indexer 使用
    - compress_latent_with_rope: 压缩后的 KV latent（RoPE 后），供 Attention 使用
    - index_k: Indexer 的 K cache（RoPE 后），供非源层共享
    - token_count: 累计处理的 token 数量
    - compressor_kv_state: Compressor 的部分组 KV 状态（decode 模式）
    - compressor_score_state: Compressor 的部分组 score 状态（decode 模式）
    """

    request_id: str
    layer_index: int
    compress_latent: Any = None  # [batch, n_groups, head_dim] 压缩 latent（RoPE 前）
    compress_latent_with_rope: Any = None  # [batch, n_groups, head_dim] 压缩 latent（RoPE 后）
    index_k: Any = None  # [batch, n_compressed, index_head_dim] Indexer K cache
    token_count: int = 0
    # 修复问题5：将模块级缓存移入请求状态
    compressor_kv_state: Any = None  # [batch, compress_ratio, head_dim] Compressor 的部分组 KV
    compressor_score_state: Any = None  # [batch, compress_ratio, head_dim] Compressor 的部分组 score
    row_token_counts: Any = None
    row_group_counts: Any = None

    def __post_init__(self):
        """规范化字段类型。"""
        object.__setattr__(self, "request_id", str(self.request_id))
        object.__setattr__(self, "layer_index", int(self.layer_index))
        object.__setattr__(self, "token_count", int(self.token_count))
        for name in ("row_token_counts", "row_group_counts"):
            value = getattr(self, name)
            if value is not None and hasattr(value, "to"):
                object.__setattr__(self, name, value.to(dtype=torch.long))

    def to_dict(self):
        """序列化状态元数据；不包含实际张量内容。"""
        return {
            "request_id": self.request_id,
            "layer_index": self.layer_index,
            "token_count": self.token_count,
            "has_compress_latent": self.compress_latent is not None,
            "has_compress_latent_with_rope": self.compress_latent_with_rope is not None,
            "has_index_k": self.index_k is not None,
            "has_compressor_kv_state": self.compressor_kv_state is not None,
            "has_compressor_score_state": self.compressor_score_state is not None,
        }


@dataclass(frozen=True)
class AttentionLayerState:
    """Attention v2 状态，只持有 Paged KV 引用或 dense KV 兼容槽。"""

    request_id: str
    layer_index: int
    paged_kv_ref: PagedKVReference | None = None
    dense_kv_state: tuple[Any, ...] = ()
    state_type: str = ATTENTION_LAYER_STATE_V2_TYPE
    # 稠密滑窗会裁掉旧 KV，逻辑位置仍按所有已消费 token 累计。
    dense_token_count: int = 0
    row_token_counts: Any = None
    row_window_token_counts: Any = None
    row_paged_kv_refs: Any = None

    def __post_init__(self):
        """规范化字段类型。"""
        object.__setattr__(self, "request_id", str(self.request_id))
        object.__setattr__(self, "layer_index", int(self.layer_index))
        object.__setattr__(self, "dense_kv_state", tuple(self.dense_kv_state))
        if self.dense_kv_state and not self.dense_token_count:
            object.__setattr__(self, "dense_token_count", int(self.dense_kv_state[0].size(-2)))
        for name in ("row_token_counts", "row_window_token_counts"):
            value = getattr(self, name)
            if value is not None and hasattr(value, "to"):
                object.__setattr__(self, name, value.to(dtype=torch.long))

    def trim_paged_kv(self, kept_page_ids, *, token_count=None, window_token_count=None):
        """只替换 Paged KV 引用，保持 Attention 状态其它字段不变。"""
        if self.paged_kv_ref is None:
            return self
        return replace(
            self,
            paged_kv_ref=self.paged_kv_ref.trim(
                kept_page_ids,
                token_count=token_count,
                window_token_count=window_token_count,
            ),
        )

    def to_dict(self):
        """序列化 Attention 状态摘要，dense KV 只暴露张量数量。"""
        return {
            "state_type": self.state_type,
            "request_id": self.request_id,
            "layer_index": self.layer_index,
            "paged_kv_ref": None if self.paged_kv_ref is None else self.paged_kv_ref.to_dict(),
            "dense_kv_tensor_count": len(self.dense_kv_state),
        }


@dataclass(frozen=True)
class RetNetAssistState:
    """RetNetAssist 全局摘要状态，独立于 Attention KV 生命周期。"""

    request_id: str
    layer_index: int
    state_slot: int | None = None
    summary: Any = None
    token_count: int = 0
    summary_norm: float | None = None
    q_adapter_delta_norm: float | None = None
    k_adapter_delta_norm: float | None = None
    context_adapter_delta_norm: float | None = None
    alpha_q: float | None = None
    alpha_k: float | None = None
    alpha_context: float | None = None
    release_metadata: StateReleaseMetadata | None = None
    state_type: str = RETNET_ASSIST_STATE_TYPE
    # 标量计数用于请求统计；递归计算使用每行实际可见的历史长度。
    row_token_counts: Any = None
    row_history_counts: Any = None
    last_segment_ids: Any = None

    def __post_init__(self):
        """规范化字段类型。"""
        object.__setattr__(self, "request_id", str(self.request_id))
        object.__setattr__(self, "layer_index", int(self.layer_index))
        state_slot = self.layer_index if self.state_slot is None else int(self.state_slot)
        object.__setattr__(self, "state_slot", state_slot)
        object.__setattr__(self, "token_count", int(self.token_count))
        for field_name in (
            "summary_norm",
            "q_adapter_delta_norm",
            "k_adapter_delta_norm",
            "context_adapter_delta_norm",
            "alpha_q",
            "alpha_k",
            "alpha_context",
        ):
            value = getattr(self, field_name)
            if value is not None:
                object.__setattr__(self, field_name, float(value))
        release_metadata = self.release_metadata or StateReleaseMetadata(self.request_id)
        object.__setattr__(self, "release_metadata", release_metadata)

    def mark_released(self, reason, token_count=None):
        """标记 RetNet 状态已释放，实际张量由状态池移除。"""
        return replace(
            self,
            release_metadata=self.release_metadata.mark_released(reason, token_count),
        )

    def to_dict(self):
        """序列化 RetNet 观测指标，不序列化 summary 张量。"""
        return {
            "state_type": self.state_type,
            "request_id": self.request_id,
            "layer_index": self.layer_index,
            "state_slot": self.state_slot,
            "token_count": self.token_count,
            "summary_norm": self.summary_norm,
            "q_adapter_delta_norm": self.q_adapter_delta_norm,
            "k_adapter_delta_norm": self.k_adapter_delta_norm,
            "context_adapter_delta_norm": self.context_adapter_delta_norm,
            "alpha_q": self.alpha_q,
            "alpha_k": self.alpha_k,
            "alpha_context": self.alpha_context,
            "release_metadata": self.release_metadata.to_dict(),
        }


@dataclass(frozen=True)
class MoELayerState:
    """MoE 路由观测状态；专家本身保持无状态。"""

    request_id: str
    layer_index: int
    expert_token_counts: tuple[int, ...] = ()
    router_entropy: float | None = None
    load_balance_loss: float | None = None
    router_z_loss: float | None = None
    state_type: str = MOE_LAYER_STATE_TYPE

    def __post_init__(self):
        """规范化字段类型。"""
        object.__setattr__(self, "request_id", str(self.request_id))
        object.__setattr__(self, "layer_index", int(self.layer_index))
        object.__setattr__(
            self,
            "expert_token_counts",
            tuple(int(value) for value in self.expert_token_counts),
        )

    def to_dict(self):
        """序列化 MoE 运行指标，供资源和 baseline 报告使用。"""
        return {
            "state_type": self.state_type,
            "request_id": self.request_id,
            "layer_index": self.layer_index,
            "expert_token_counts": list(self.expert_token_counts),
            "router_entropy": self.router_entropy,
            "load_balance_loss": self.load_balance_loss,
            "router_z_loss": self.router_z_loss,
        }


@dataclass(frozen=True)
class xLSTMMemoryState:
    """xLSTMAssist FFN 侧记忆状态，独立于 Attention 与 RetNetAssist。"""

    request_id: str
    layer_index: int
    memory: Any = None
    token_count: int = 0
    last_decay_token_count: int = 0
    decay_count: int = 0
    reset_count: int = 0
    last_reset_reason: str | None = None
    effective_beta: float | None = None
    memory_norm: float | None = None
    adapter_delta_norm: float | None = None
    release_metadata: StateReleaseMetadata | None = None
    state_type: str = XLSTM_MEMORY_STATE_TYPE
    row_token_counts: Any = None
    row_history_counts: Any = None
    last_segment_ids: Any = None
    row_last_decay: Any = None
    row_decay_counts: Any = None
    row_reset_counts: Any = None

    def __post_init__(self):
        """规范化字段类型。"""
        object.__setattr__(self, "request_id", str(self.request_id))
        object.__setattr__(self, "layer_index", int(self.layer_index))
        object.__setattr__(self, "token_count", int(self.token_count))
        object.__setattr__(self, "last_decay_token_count", int(self.last_decay_token_count))
        object.__setattr__(self, "decay_count", int(self.decay_count))
        object.__setattr__(self, "reset_count", int(self.reset_count))
        for field_name in ("effective_beta", "memory_norm", "adapter_delta_norm"):
            value = getattr(self, field_name)
            if value is not None:
                object.__setattr__(self, field_name, float(value))
        release_metadata = self.release_metadata or StateReleaseMetadata(self.request_id)
        object.__setattr__(self, "release_metadata", release_metadata)

    def mark_released(self, reason, token_count=None):
        """标记 xLSTM 状态已释放，实际张量由状态池移除。"""
        return replace(
            self,
            release_metadata=self.release_metadata.mark_released(reason, token_count),
        )

    def to_dict(self):
        """序列化 xLSTM 记忆指标，不写入 memory 张量本体。"""
        return {
            "state_type": self.state_type,
            "request_id": self.request_id,
            "layer_index": self.layer_index,
            "token_count": self.token_count,
            "last_decay_token_count": self.last_decay_token_count,
            "decay_count": self.decay_count,
            "reset_count": self.reset_count,
            "last_reset_reason": self.last_reset_reason,
            "effective_beta": self.effective_beta,
            "memory_norm": self.memory_norm,
            "adapter_delta_norm": self.adapter_delta_norm,
            "release_metadata": self.release_metadata.to_dict(),
        }


@dataclass(frozen=True)
class LayerStateV2:
    """单层 v2 状态组合，五类状态互相隔离。"""

    attention: AttentionLayerState | None = None
    retnet_assist: RetNetAssistState | None = None
    moe: MoELayerState | None = None
    xlstm_memory: xLSTMMemoryState | None = None
    sparse_attention: SparseAttentionState | None = None  # 修复 A/C：跨层共享压缩状态

    @property
    def request_id(self):
        """返回本层状态绑定的 request_id；空状态返回 None。"""
        for state in (self.attention, self.retnet_assist, self.moe, self.xlstm_memory, self.sparse_attention):
            if state is not None:
                return state.request_id
        return None

    @property
    def layer_index(self):
        """返回本层状态绑定的 layer_index；空状态返回 None。"""
        for state in (self.attention, self.retnet_assist, self.moe, self.xlstm_memory, self.sparse_attention):
            if state is not None:
                return state.layer_index
        return None

    def trim_paged_kv(self, kept_page_ids, *, token_count=None, window_token_count=None):
        """只裁剪 Attention Paged KV；Assist 状态对象保持原样。"""
        if self.attention is None:
            return self
        return replace(
            self,
            attention=self.attention.trim_paged_kv(
                kept_page_ids,
                token_count=token_count,
                window_token_count=window_token_count,
            ),
        )

    def release_assist_states(self, reason, token_count=None):
        """显式释放 Assist 状态；Attention Paged KV 生命周期由页池单独负责。"""
        return replace(
            self,
            retnet_assist=(
                None
                if self.retnet_assist is None
                else self.retnet_assist.mark_released(reason, token_count)
            ),
            xlstm_memory=(
                None
                if self.xlstm_memory is None
                else self.xlstm_memory.mark_released(reason, token_count)
            ),
        )

    def to_dict(self):
        """按子状态边界序列化整层状态。"""
        return {
            "request_id": self.request_id,
            "layer_index": self.layer_index,
            "attention": None if self.attention is None else self.attention.to_dict(),
            "retnet_assist": None if self.retnet_assist is None else self.retnet_assist.to_dict(),
            "moe": None if self.moe is None else self.moe.to_dict(),
            "xlstm_memory": None if self.xlstm_memory is None else self.xlstm_memory.to_dict(),
            "sparse_attention": None if self.sparse_attention is None else self.sparse_attention.to_dict(),
        }
