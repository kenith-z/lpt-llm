"""LPT v2 主干模型。

本文件实现 v2 P1 的最小可运行主干：
- Local SDPA Attention 主干，FA3/FA2 只作为后续评估后端保留在选择器中。
- Shared RetNetAssist 生成低维摘要，默认通过 Q-only adapter 调制 query。
- Paged KV cache 以页池保存局部窗口 K/V，Assist 状态与 KV 生命周期隔离。
- 同质 SwiGLU-MoE FFN，router 使用 FP32，experts 无状态。

代码注释重点对齐 `help/LPTv2模型定型方案.md`：
- 训练 forward 默认关闭 KV cache，避免把训练 K/V 写入运行态页池。
- RetNetAssist 只通过低秩 adapter 影响当前 Q/K 或上下文残差，不写入 Paged KV。
- xLSTMMemory 只作为 FFN 输入 adapter，不作为 expert、router target 或 Attention 状态。
- Paged KV、RetNetAssistState、xLSTMMemoryState 三类状态由 request_id 隔离。
"""

from __future__ import annotations

from dataclasses import replace

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sparse_attention import sparse_attn
from .mhc import HyperConnectionsMixin

from lpt_config import (
    TrainingGlobalConfig,
    InferenceGlobalConfig,
    PAGED_KV_CACHE_BACKEND,
    count_retnet_assist_enabled_layers,
    is_retnet_assist_enabled_for_layer,
    is_xlstm_memory_enabled_for_layer,
    ModelConfig,
)
from lpt_runtime import grouped_swiglu_cpu, grouped_swiglu_cuda, resolve_attention_backend
from lpt_runtime.optimized_kernels import optimized_scaled_dot_product_attention

from .common import RMSNorm, build_position_ids
from .position_encoding import build_rotary_position_encoding
from .state_v2 import (
    AttentionLayerState,
    LayerStateV2,
    MoELayerState,
    PagedKVReference,
    RetNetAssistState,
    xLSTMMemoryState,
    SparseAttentionState,
)
from .state_pool_v2 import RetNetAssistStatePool, xLSTMMemoryStatePool


DEFAULT_REQUEST_ID = "default"


def _attention_history_length(layer_states):
    """历史位置取累计 token 数，不随滑窗淘汰或压缩而缩短。"""
    if layer_states is None:
        return 0
    history = 0
    states = layer_states.values() if isinstance(layer_states, dict) else layer_states
    for state in states:
        if state is None:
            continue
        if state.sparse_attention is not None:
            history = max(history, state.sparse_attention.token_count)
        attention = state.attention
        if attention is not None:
            ref = attention.paged_kv_ref
            if ref is not None:
                history = max(history, ref.token_count)
            elif attention.dense_token_count:
                history = max(history, attention.dense_token_count)
    return history


def _slice_tail_mask(attention_mask, key_length):
    """取与当前 K/V 长度对齐的 attention mask 尾段。"""
    if attention_mask is None:
        return None
    return attention_mask[:, -key_length:]


def _retnet_group_id(config, layer_index):
    """把层号映射到 RetNet 参数/状态共享组。"""
    return int(layer_index) // int(config.retnet_sharing_group_size)


def _retnet_parameter_slot_for_layer(config, layer_index):
    """计算当前层应该复用的 RetNet 参数槽位。"""
    if not is_retnet_assist_enabled_for_layer(config, layer_index):
        return None
    sharing = str(config.retnet_parameter_sharing)
    if sharing == "global":
        return 0
    if sharing == "group":
        return _retnet_group_id(config, layer_index)
    return int(layer_index)


def _retnet_state_slot_for_layer(config, layer_index):
    """计算当前层应该绑定的 RetNet request-bound 状态槽位。"""
    if not is_retnet_assist_enabled_for_layer(config, layer_index):
        return int(layer_index)
    sharing = str(config.retnet_state_sharing)
    if sharing == "group":
        return _retnet_group_id(config, layer_index)
    return int(layer_index)


def _retnet_layer_to_state_slots(config):
    """生成 layer -> state_slot 映射，供状态池和 block 初始化复用。"""
    return tuple(_retnet_state_slot_for_layer(config, layer_index) for layer_index in range(int(config.num_layers)))


def _retnet_state_slot_count(config):
    """返回状态池需要预留的 RetNet slot 数量。"""
    slots = {
        _retnet_state_slot_for_layer(config, layer_index)
        for layer_index in range(int(config.num_layers))
        if is_retnet_assist_enabled_for_layer(config, layer_index)
    }
    return max(slots) + 1 if slots else int(config.num_layers)


def _build_local_attention_mask(
    attention_mask,
    query_length,
    key_length,
    device,
    *,
    window_size,
    segment_ids=None,
    allow_mask_elision=True,
):
    """构造 sliding-window causal mask，兼容 prefill、decode 与 sequence packing。"""
    key_positions = torch.arange(key_length, device=device)
    query_positions = torch.arange(
        key_length - query_length,
        key_length,
        device=device,
    )
    causal_mask = key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
    window_mask = key_positions.unsqueeze(0) >= (
        query_positions.unsqueeze(1) - int(window_size) + 1
    )
    mask = (causal_mask & window_mask).unsqueeze(0).unsqueeze(0)

    tail_attention_mask = _slice_tail_mask(attention_mask, key_length)
    if tail_attention_mask is not None:
        # 只屏蔽当前 K/V 可见范围内的 padding；prefill/decode 拼接历史 K/V 后，
        # 前缀 token 已通过 key_length 对齐，因此这里不能直接使用完整 attention_mask。
        # 未显式提供历史 mask 时，模型为新增输入生成全 1 mask。
        if tail_attention_mask.size(-1) < key_length:
            tail_attention_mask = F.pad(tail_attention_mask, (key_length - tail_attention_mask.size(-1), 0), value=1)
        key_padding_mask = tail_attention_mask[:, None, None, :].to(device=device, dtype=torch.bool)
        mask = mask & key_padding_mask

    if segment_ids is not None:
        key_ids = segment_ids[:, -key_length:]
        if key_ids.size(-1) < key_length:
            # 对齐只覆盖最近窗口的 packing 元数据，缺失段号的旧键不可见。
            key_ids = F.pad(key_ids, (key_length - key_ids.size(-1), 0))
        key_segment_ids = key_ids[:, None, None, :].to(device=device, dtype=torch.long)
        query_segment_ids = segment_ids[:, -query_length:][:, None, :, None].to(device=device, dtype=torch.long)
        # sequence packing 通过 segment_id 阻断同一 packed row 内不同样本之间的监督泄漏。
        segment_mask = (query_segment_ids == key_segment_ids) & query_segment_ids.ne(0)
        mask = mask & segment_mask

    # 推理阶段保留全可见 mask 折叠语义；训练快路径直接交给 SDPA，避免
    # ``bool(mask.all())`` 为一个仅用于算子选择的判断同步整条 CUDA stream。
    if allow_mask_elision and bool(mask.all()):
        return None
    return mask


class PagedKVCache:
    """轻量页池，用 page 引用保存每层局部窗口 K/V。"""

    def __init__(self, page_block_size, attention_window_size, *, quant_enabled=False, quant_group_size=128):
        self.page_block_size = int(page_block_size)
        self.attention_window_size = int(attention_window_size)
        self.quant_enabled = bool(quant_enabled)
        self.quant_group_size = int(quant_group_size)
        self._next_page_id = 1
        # 未量化页保存 (K, V)，量化页保存 (packed_K, scale_K, packed_V, scale_V, hidden_size)。
        self._pages: dict[int, tuple] = {}
        self._request_layer_pages: dict[tuple[str, int], tuple[int, ...]] = {}

    @property
    def allocated_page_count(self):
        """当前页池中实际持有的页数量，用于资源报告和泄漏排查。"""
        return len(self._pages)

    @property
    def allocated_bytes(self):
        """估算页池内 K/V 张量占用字节数，不包含 Python 容器开销。"""
        total_bytes = 0
        for page in self._pages.values():
            if self.quant_enabled:
                page_key, scale_key, page_value, scale_value, _ = page[:5]
                total_bytes += page_key.numel() * page_key.element_size()
                total_bytes += page_value.numel() * page_value.element_size()
                total_bytes += scale_key.numel() * scale_key.element_size()
                total_bytes += scale_value.numel() * scale_value.element_size()
            else:
                page_key, page_value = page
                total_bytes += page_key.numel() * page_key.element_size()
                total_bytes += page_value.numel() * page_value.element_size()
        return int(total_bytes)

    def reset(self, request_id=None):
        """释放页池；指定 request_id 时只释放该请求相关页。"""
        if request_id is None:
            self._pages.clear()
            self._request_layer_pages.clear()
            return

        request_id = str(request_id)
        for key, page_ids in list(self._request_layer_pages.items()):
            if key[0] != request_id:
                continue
            for page_id in page_ids:
                self._pages.pop(page_id, None)
            self._request_layer_pages.pop(key, None)

    def read(self, paged_kv_ref):
        """按页表引用还原连续 K/V 张量。"""
        if paged_kv_ref is None or not paged_kv_ref.page_ids:
            return None, None
        keys = []
        values = []
        for page_id in paged_kv_ref.page_ids:
            page = self._pages[page_id]
            if self.quant_enabled:
                from lpt_runtime.quantization import dequantize_fp4
                packed_key, scale_key, packed_value, scale_value, hidden_size, dtype_name = page
                target_dtype = getattr(torch, dtype_name.removeprefix("torch."))
                page_key = dequantize_fp4(
                    packed_key, scale_key, group_size=self.quant_group_size,
                    target_dtype=target_dtype,
                )[..., :hidden_size].to(target_dtype)
                page_value = dequantize_fp4(
                    packed_value, scale_value, group_size=self.quant_group_size,
                    target_dtype=target_dtype,
                )[..., :hidden_size].to(target_dtype)
            else:
                page_key, page_value = page
            keys.append(page_key)
            values.append(page_value)
        return torch.cat(keys, dim=2), torch.cat(values, dim=2)

    def fork_row(self, ref, row, request_id):
        """为独立续写的一行建立单独页表。"""
        return self.fork_rows(ref, [row], request_id)

    def fork_rows(self, ref, rows, request_id, *, append=False):
        """提取仍活动的批行，直接保留原页的量化编码。

        一个行级状态可能为同一请求提供多个独立页引用。调用方在一次
        分叉中逐个复制这些引用时，必须把页登记追加到目标请求，不能让
        后一个引用覆盖前一个引用的生命周期记录。
        """
        pages = []
        for source_id in ref.page_ids:
            page_id = self._next_page_id
            self._next_page_id += 1
            pages.append(page_id)
            self._pages[page_id] = tuple(
                value[rows] if isinstance(value, torch.Tensor) else value
                for value in self._pages[source_id]
            )
        new_pages = tuple(pages)
        key = (request_id, ref.layer_index)
        if append:
            pages = list(self._request_layer_pages.get(key, ())) + list(new_pages)
        else:
            for page_id in self._request_layer_pages.get(key, ()):
                self._pages.pop(page_id, None)
        self._request_layer_pages[key] = tuple(pages)
        row_token_counts = ref.row_token_counts
        row_window_counts = ref.row_window_token_counts
        if row_token_counts is not None:
            row_token_counts = row_token_counts[list(rows)]
        if row_window_counts is not None:
            row_window_counts = row_window_counts[list(rows)]
        token_count = ref.token_count
        window_count = ref.window_token_count
        if len(rows) == 1:
            if row_token_counts is not None:
                token_count = int(row_token_counts[0].item())
            if row_window_counts is not None:
                window_count = int(row_window_counts[0].item())
            row_token_counts = None
            row_window_counts = None
        return replace(ref, request_id=request_id, page_ids=new_pages,
                       token_count=token_count, window_token_count=window_count,
                       row_token_counts=row_token_counts,
                       row_window_token_counts=row_window_counts)

    def configure_quantization(self, enabled, dtype="fp4", group_size=128):
        """设置页池量化策略，必须在首次写入前配置。"""
        if self._pages:
            raise RuntimeError("Paged KV 页池已有数据，不能在运行中切换量化格式。")
        if dtype != "fp4":
            raise ValueError("Paged KV 当前仅支持 fp4。")
        self.quant_enabled = bool(enabled)
        self.quant_group_size = int(group_size)
        if self.quant_group_size <= 0:
            raise ValueError("quant_group_size 必须为正整数。")

    def _store_page(self, key_tensor, value_tensor):
        if not self.quant_enabled:
            return key_tensor, value_tensor
        from lpt_runtime.quantization import quantize_fp4
        hidden_size = int(key_tensor.size(-1))
        padded_size = ((hidden_size + self.quant_group_size - 1) // self.quant_group_size) * self.quant_group_size
        if padded_size != hidden_size:
            pad = padded_size - hidden_size
            key_tensor = torch.nn.functional.pad(key_tensor, (0, pad))
            value_tensor = torch.nn.functional.pad(value_tensor, (0, pad))
        packed_key, scale_key = quantize_fp4(key_tensor, group_size=self.quant_group_size)
        packed_value, scale_value = quantize_fp4(value_tensor, group_size=self.quant_group_size)
        return packed_key, scale_key, packed_value, scale_value, hidden_size, str(key_tensor.dtype)

    def update(self, request_id, layer_index, new_key, new_value, previous_ref=None):
        """追加 K/V 后按局部窗口裁剪，并返回新的页表引用。"""
        previous_key, previous_value = self.read(previous_ref)
        if previous_key is not None:
            full_key = torch.cat([previous_key.to(new_key.device), new_key], dim=2)
            full_value = torch.cat([previous_value.to(new_value.device), new_value], dim=2)
        else:
            full_key = new_key
            full_value = new_value

        token_count = (previous_ref.token_count if previous_ref is not None else 0) + new_key.size(2)
        return self._store_window(request_id, layer_index, full_key, full_value, token_count)

    def attention_window_state(self, request_id, layer_index, keys, values, past_state,
                               query_length, defer_page_write):
        """同一逻辑块的中间分段保留原精度窗口，只在块末写入正式页。"""
        history = 0
        if past_state is not None:
            ref = past_state.paged_kv_ref
            history = ref.token_count if ref is not None else past_state.dense_token_count
        token_count = history + query_length
        if defer_page_write:
            return AttentionLayerState(
                request_id, layer_index,
                dense_kv_state=(keys[:, :, -self.attention_window_size:].detach(),
                                values[:, :, -self.attention_window_size:].detach()),
                dense_token_count=token_count,
            )
        ref = self._store_window(request_id, layer_index, keys.detach(), values.detach(), token_count)
        return AttentionLayerState(request_id, layer_index, paged_kv_ref=ref)

    def _store_window(self, request_id, layer_index, full_key, full_value, token_count,
                      *, row_token_counts=None, row_window_token_counts=None):
        """将已合并的窗口写入页池，保留裁剪前的逻辑长度。"""
        request_id = str(request_id)
        layer_index = int(layer_index)
        if full_key.size(2) > self.attention_window_size:
            # Paged KV 只保留局部窗口内真实 token 的 K/V；全局摘要由 RetNet/xLSTM
            # 独立状态池维护，不能依赖这里的窗口裁剪生命周期。
            full_key = full_key[:, :, -self.attention_window_size:]
            full_value = full_value[:, :, -self.attention_window_size:]

        key = (request_id, layer_index)
        for page_id in self._request_layer_pages.get(key, ()):
            # 当前实现以“重写该 request/layer 页表”的方式保持简单可靠。
            # 旧页先释放，新的窗口内容再按 page_block_size 重新切页。
            self._pages.pop(page_id, None)

        page_ids = []
        for start in range(0, full_key.size(2), self.page_block_size):
            end = min(start + self.page_block_size, full_key.size(2))
            page_id = self._next_page_id
            self._next_page_id += 1
            page_ids.append(page_id)
            self._pages[page_id] = self._store_page(
                full_key[:, :, start:end], full_value[:, :, start:end]
            )
        self._request_layer_pages[key] = tuple(page_ids)
        return PagedKVReference(
            request_id=request_id,
            layer_index=layer_index,
            page_ids=tuple(page_ids),
            token_count=token_count,
            window_token_count=int(full_key.size(2)),
            row_token_counts=row_token_counts,
            row_window_token_counts=row_window_token_counts,
        )

    def runtime_metadata(self):
        """返回 Paged KV 当前页池元数据，不包含实际 K/V 张量内容。"""
        request_layers = []
        for (request_id, layer_index), page_ids in sorted(self._request_layer_pages.items()):
            token_count = 0
            element_count = 0
            dtype = None
            device = None
            for page_id in page_ids:
                page = self._pages[page_id]
                if self.quant_enabled:
                    page_key, scale_key, page_value, scale_value, _, _ = page
                    token_count += int(page_key.size(2))
                    element_count += int(page_key.numel() + page_value.numel() + scale_key.numel() + scale_value.numel())
                    dtype = page[-1].removeprefix("torch.")
                    device = str(page_key.device)
                else:
                    page_key, page_value = page
                    token_count += int(page_key.size(2))
                    element_count += int(page_key.numel() + page_value.numel())
                    dtype = str(page_key.dtype).removeprefix("torch.")
                    device = str(page_key.device)
            request_layers.append(
                {
                    "request_id": request_id,
                    "layer_index": int(layer_index),
                    "page_ids": list(page_ids),
                    "page_count": len(page_ids),
                    "window_token_count": token_count,
                    "element_count": element_count,
                    "dtype": dtype,
                    "device": device,
                    "quantized": self.quant_enabled,
                    "quant_group_size": self.quant_group_size if self.quant_enabled else None,
                    "storage_dtype": "int8" if self.quant_enabled else dtype,
                }
            )
        return {
            "cache_backend": "paged_kv",
            "page_block_size": self.page_block_size,
            "attention_window_size": self.attention_window_size,
            "allocated_page_count": self.allocated_page_count,
            "allocated_bytes": self.allocated_bytes,
            "request_layers": request_layers,
        }


def _row_counter(state, field, reference, default=0):
    """读取行计数。早期构造的单行状态只有请求级计数。"""
    value = getattr(state, field, None)
    if value is not None:
        return value.to(device=reference.device)
    return torch.full((reference.size(0),), default, dtype=torch.long, device=reference.device)


def _attention_row_history(layer_states, batch_size, device):
    """读取每行历史有效长度，批内不等长续写不能使用批最大值。"""
    counts = None
    states = layer_states.values() if isinstance(layer_states, dict) else layer_states
    if states is not None:
        for state in states:
            if state is None:
                continue
            sparse = state.sparse_attention
            if sparse is not None:
                value = (sparse.row_token_counts.to(device=device, dtype=torch.long)
                         if sparse.row_token_counts is not None
                         else torch.full((batch_size,), int(sparse.token_count), device=device, dtype=torch.long))
                counts = value if counts is None else torch.maximum(counts, value)
            attention = state.attention
            if attention is None:
                continue
            if attention.row_token_counts is not None:
                value = attention.row_token_counts.to(device=device, dtype=torch.long)
            elif attention.paged_kv_ref is not None and attention.paged_kv_ref.row_token_counts is not None:
                value = attention.paged_kv_ref.row_token_counts.to(device=device, dtype=torch.long)
            elif attention.dense_token_count:
                value = torch.full((batch_size,), int(attention.dense_token_count), device=device, dtype=torch.long)
            else:
                continue
            counts = value if counts is None else torch.maximum(counts, value)
    if counts is None:
        return torch.zeros(batch_size, device=device, dtype=torch.long)
    return counts


def _memory_visibility(x, attention_mask, segment_ids, state):
    """按有效 token 找相邻段边界；padding 不改变上一有效段号。"""
    length = x.size(1)
    valid = (torch.ones(x.shape[:2], device=x.device, dtype=torch.bool)
             if attention_mask is None else attention_mask[:, -length:].bool())
    previous = getattr(state, "last_segment_ids", None)
    if segment_ids is None:
        return valid, previous, None
    segments = segment_ids[:, -length:]
    valid = valid & segments.ne(0)
    if previous is None:
        previous = segments.new_zeros(segments.size(0))
    positions = torch.arange(1, length + 1, device=x.device)
    latest = torch.where(valid, positions, 0).cummax(dim=1).values
    latest_segments = torch.cat((previous[:, None], segments), dim=1).gather(1, latest)
    before = torch.cat((previous[:, None], latest_segments[:, :-1]), dim=1)
    return valid, latest_segments[:, -1], valid & before.ne(0) & before.ne(segments)


def _memory_prefix(values, valid, prior, counts, resets):
    """计算每行当前段的前缀均值；重置位置自身是新记忆的首个 token。"""
    sums = (values * valid.unsqueeze(-1)).cumsum(dim=1, dtype=torch.float32 if values.element_size() < 4 else values.dtype)
    active = valid.long().cumsum(dim=1)
    history = counts[:, None]
    if resets is not None:
        positions = torch.arange(1, values.size(1) + 1, device=values.device)
        starts = torch.where(resets, positions, 0).cummax(dim=1).values
        # starts 为 1 基的重置位置，索引 0 对应块开始前的零前缀。
        offsets = (starts - 1).clamp_min(0)
        sums = sums - torch.cat((torch.zeros_like(sums[:, :1]), sums), dim=1).gather(
            1, offsets.unsqueeze(-1).expand_as(sums))
        active = active - torch.cat((torch.zeros_like(active[:, :1]), active), dim=1).gather(1, offsets)
        history = torch.where(starts.eq(0), history, 0)
    total = active + history
    raw = (sums + prior.to(sums.dtype).unsqueeze(1) * history.unsqueeze(-1)) / total.clamp_min(1).unsqueeze(-1)
    # 无效位置不能生成新的辅助记忆激活。即使上层注意力后端把该位置
    # 保留下来，padding 或异段 token 也不会通过 adapter 影响后续有效位置。
    raw = torch.where(valid.unsqueeze(-1), raw, prior.to(raw.dtype).unsqueeze(1))
    return raw.to(values.dtype), total[:, -1]


class SharedRetNetAssist(nn.Module):
    """跨层共享的 RetNetAssist 轻量摘要模块。"""

    def __init__(self, config):
        super().__init__()
        self.hidden_size = int(config.hidden_size)
        self.state_dim = int(config.retnet_state_dim)
        self.input_proj = nn.Linear(self.hidden_size, self.state_dim, bias=False)
        self.state_proj = nn.Linear(self.state_dim, self.state_dim, bias=False)
        self.activation = nn.SiLU()

    def _initial_summary(self, x):
        """创建与 batch/device/dtype 对齐的 RetNet 初始摘要。"""
        return torch.zeros(
            x.size(0),
            self.state_dim,
            device=x.device,
            dtype=x.dtype,
        )

    def forward(
        self,
        x_norm,
        attention_mask=None,
        previous_state=None,
        request_id=DEFAULT_REQUEST_ID,
        layer_index=0,
        state_slot=None,
        collect_runtime_state=True,
        segment_ids=None,
    ):
        """返回每个 token 的摘要序列和更新后的 request-bound 状态。"""
        projected = self.activation(self.input_proj(x_norm))
        valid, last_segments, resets = _memory_visibility(projected, attention_mask, segment_ids, previous_state)
        previous_count = getattr(previous_state, "token_count", 0)
        counts = _row_counter(previous_state, "row_token_counts", projected, previous_count)
        history = _row_counter(previous_state, "row_history_counts", projected, previous_count)
        prior = (self._initial_summary(x_norm) if previous_state is None or previous_state.summary is None
                 else previous_state.summary.to(x_norm))
        raw, final_history = _memory_prefix(projected, valid, prior, history, resets)
        summary_sequence = self.state_proj(raw)
        summary_sequence = torch.where(valid.unsqueeze(-1), summary_sequence, torch.zeros_like(summary_sequence))
        final_summary = raw[:, -1]
        final_counts = counts + valid.sum(dim=1)
        final_count = int(final_counts.max()) if collect_runtime_state else 0
        summary_norm = None
        if collect_runtime_state and not torch.is_grad_enabled():
            summary_norm = float(final_summary.float().norm(dim=-1).mean().detach().cpu())
        new_state = RetNetAssistState(
            request_id=request_id,
            layer_index=layer_index,
            state_slot=layer_index if state_slot is None else state_slot,
            summary=final_summary.detach(),
            token_count=final_count,
            row_token_counts=final_counts,
            row_history_counts=final_history,
            last_segment_ids=last_segments,
            summary_norm=summary_norm,
        )
        return summary_sequence, new_state


class QOnlyRetNetAdapter(nn.Module):
    """RetNetAssist 低秩 adapter；默认只调制 Q，第 24 项可同时调制 K。"""

    def __init__(self, config):
        super().__init__()
        self.num_heads = int(config.num_heads)
        self.num_kv_heads = int(config.num_kv_heads)
        self.head_dim = int(config.head_dim)
        # MLA 只投影旋转子空间，GQA 的整个头宽参与旋转。
        self.qk_rope_head_dim = config.rotary_head_dim
        self.down_projection = nn.Linear(config.retnet_state_dim, config.retnet_adapter_rank, bias=False)
        self.up_projection = nn.Linear(
            config.retnet_adapter_rank,
            self.num_heads * self.qk_rope_head_dim,  # V4.1: 只投影到 RoPE 部分
            bias=False,
        )
        self.alpha_q = nn.Parameter(torch.tensor(float(config.retnet_adapter_alpha_q_init), dtype=torch.float32))
        self.alpha_q.requires_grad_(bool(config.retnet_adapter_alpha_q_trainable))

    def _apply(self, fn):
        """保持 RetNet scale 参数始终为 FP32，避免半精度下小 scale 被吞掉。"""
        super()._apply(fn)
        self.alpha_q.data = self.alpha_q.data.float()
        if self.alpha_q.grad is not None:
            self.alpha_q.grad.data = self.alpha_q.grad.data.float()
        return self

    def _query_delta(self, summary_sequence, query_rope):
        """把低维摘要投影到 Q 的 RoPE 部分形状（V4.1: 只作用于 RoPE 部分）。"""
        delta = self.up_projection(self.down_projection(summary_sequence))
        return delta.view(query_rope.size(0), query_rope.size(2), self.num_heads, self.qk_rope_head_dim).transpose(1, 2)

    def forward(self, summary_sequence, query):
        """只调制 Q 的默认路径，保持 K/V cache 语义稳定。"""
        delta = self._query_delta(summary_sequence, query)
        alpha = self.alpha_q.to(dtype=query.dtype)
        return query + alpha * delta

    def apply_to_qk(
        self,
        summary_sequence,
        query_rope,
        key_rope,
        *,
        collect_runtime_metrics=True,
    ):
        """V4.1: 只调制 Q/K 的 RoPE 部分，返回调制后的 Q/K RoPE 以及 adapter 观测指标。"""
        q_delta = self._query_delta(summary_sequence, query_rope)
        alpha_q = self.alpha_q.to(dtype=query_rope.dtype)
        query_rope = query_rope + alpha_q * q_delta

        # MQA: K 只有单头，取 Q delta 的第一个头
        k_delta = q_delta[:, :1, :, :]  # [batch, 1, seq, qk_rope_head_dim]
        key_rope = key_rope + alpha_q * k_delta

        metrics = {
            "q_adapter_delta_norm": None,
            "k_adapter_delta_norm": None,
            "alpha_q": None,
            "alpha_k": None,
        }
        if collect_runtime_metrics and not torch.is_grad_enabled():
            metrics = {
                "q_adapter_delta_norm": float(q_delta.float().norm(dim=-1).mean().detach().cpu()),
                "k_adapter_delta_norm": float(k_delta.float().norm(dim=-1).mean().detach().cpu()),
                "alpha_q": float(self.alpha_q.detach().cpu()),
                "alpha_k": None,
            }
        return query_rope, key_rope, metrics


class RetNetContextAdapter(nn.Module):
    """RetNetAssist 低秩上下文注入 adapter。

    该模块只复用 SharedRetNetAssist 产生的 summary_sequence，不新增检索状态；
    注入位置放在 Attention 输出投影之后，由 block 外层残差统一完成
    ``x = x + attention_output``。
    """

    def __init__(self, config):
        super().__init__()
        self.hidden_size = int(config.hidden_size)
        self.down_projection = nn.Linear(config.retnet_state_dim, config.retnet_adapter_rank, bias=False)
        self.up_projection = nn.Linear(config.retnet_adapter_rank, self.hidden_size, bias=False)
        self.alpha_context = nn.Parameter(
            torch.tensor(float(config.retnet_context_adapter_alpha), dtype=torch.float32)
        )

    def _apply(self, fn):
        """保持 context 注入 scale 为 FP32，便于小初值稳定训练。"""
        super()._apply(fn)
        self.alpha_context.data = self.alpha_context.data.float()
        if self.alpha_context.grad is not None:
            self.alpha_context.grad.data = self.alpha_context.grad.data.float()
        return self

    def forward(self, summary_sequence, hidden, *, collect_runtime_metrics=True):
        """在 Attention 输出投影后注入轻量上下文残差。"""
        delta = self.up_projection(self.down_projection(summary_sequence))
        alpha = self.alpha_context.to(dtype=hidden.dtype)
        output = hidden + alpha * delta
        metrics = {
            "context_adapter_delta_norm": None,
            "alpha_context": None,
        }
        if collect_runtime_metrics and not torch.is_grad_enabled():
            metrics = {
                "context_adapter_delta_norm": float(delta.float().norm(dim=-1).mean().detach().cpu()),
                "alpha_context": float(self.alpha_context.detach().cpu()),
            }
        return output, metrics


        return summary_sequence, new_state


class MLALocalAttentionMixer(nn.Module):
    """MLA (Multi-head Latent Attention) 局部注意力混合器。

    使用低秩 Q/KV 投影实现 KV cache 压缩 3-5×：
    - Q 路径：H → q_lora_rank → num_heads × head_dim
    - KV 路径：H → (kv_lora_rank + qk_rope_head_dim) → num_heads × (qk_nope_head_dim + v_head_dim)
    - RoPE 分离：qk_nope_head_dim 不应用 RoPE，qk_rope_head_dim 应用 RoPE
    - Paged KV 存储低秩表示，实际 cache 大小由 kv_lora_rank 决定

    基于 DeepSeek R1 (modeling_deepseek_R1.py line 656-805)
    """

    def __init__(
        self,
        config,
        layer_index,
        retnet_assist,
        q_adapter,
        context_adapter,
        paged_kv_cache,
        *,
        retnet_state_slot=None,
    ):
        super().__init__()
        self.config = config
        self.layer_index = int(layer_index)
        self.retnet_state_slot = self.layer_index if retnet_state_slot is None else int(retnet_state_slot)

        # 基础维度
        self.hidden_size = int(config.hidden_size)
        self.num_heads = int(config.num_heads)
        self.num_kv_heads = int(config.num_kv_heads)
        self.head_dim = int(config.head_dim)
        self.dropout_rate = float(config.dropout_rate)

        # MLA 维度
        self.q_lora_rank = int(config.q_lora_rank)
        self.qk_nope_head_dim = int(config.qk_nope_head_dim)
        self.qk_rope_head_dim = int(config.qk_rope_head_dim)
        self.v_head_dim = self.head_dim  # V 使用完整 head_dim
        self.o_lora_rank = int(config.o_lora_rank)
        self.o_groups = int(config.o_groups)

        # 辅助模块
        self.retnet_assist = retnet_assist
        self.paged_kv_cache = paged_kv_cache
        self.q_adapter = q_adapter
        self.context_adapter = context_adapter

        # Q 投影：三层低秩结构（V4.1 标准）
        self.wq_a = nn.Linear(self.hidden_size, self.q_lora_rank, bias=False)
        self.q_norm = nn.LayerNorm(self.q_lora_rank, eps=config.layer_norm_eps)
        self.wq_b = nn.Linear(self.q_lora_rank, self.num_heads * self.head_dim, bias=False)

        # KV 投影：单层 MQA（V4.1 标准）
        # 输出 head_dim（单头），所有 Q 头共享
        self.wkv = nn.Linear(self.hidden_size, self.head_dim, bias=False)
        self.kv_norm = nn.LayerNorm(self.head_dim, eps=config.layer_norm_eps)

        # O 投影：分组低秩（V4.1 标准）
        # O 投影：分组低秩（V4.1: block-diagonal over groups，使用 einsum）
        # wo_a: [o_groups, o_lora_rank, head_dim_per_group] - block-diagonal weight
        # wo_b: [o_groups * o_lora_rank] → [hidden_size]
        self.wo_a = nn.Parameter(
            torch.randn(
                self.o_groups,
                self.o_lora_rank,
                self.num_heads * self.head_dim // self.o_groups,
            ) * 0.02
        )
        self.wo_b = nn.Linear(self.o_groups * self.o_lora_rank, self.hidden_size, bias=False)

        # Attention 后端决策
        self.backend_decision = resolve_attention_backend(
            config.attention_backend_policy,
            priority=config.attention_backend_priority,
        )

        # Softmax scale
        self.softmax_scale = self.head_dim ** (-0.5)

        # V4.1: Attention sink（learnable bias）
        self.attn_sink = nn.Parameter(torch.zeros(self.num_heads))

        # Sparse Attention: Compressor 和 Indexer（条件创建）
        self.sparse_enabled = config.sparse_attention_enabled
        if self.sparse_enabled:
            from .sparse_compressor import Compressor
            from .sparse_indexer import Indexer

            # 判断是否是 KV 源层（执行压缩）
            self.is_kv_source = self.layer_index in config.sparse_kv_source_layers
            # 判断是否是索引源层（计算 topk）
            self.is_index_source = self.layer_index in config.sparse_index_source_layers

            # 创建 Compressor（如果是源层）
            if self.is_kv_source:
                self.compressor = Compressor(config, self.layer_index)
            else:
                self.compressor = None

            # 创建 Indexer（如果是源层）
            if self.is_index_source:
                self.indexer = Indexer(config, self.layer_index)
            else:
                self.indexer = None

            self.compress_ratio = config.sparse_compress_ratio
            self.index_topk = config.sparse_index_topk
        else:
            self.compressor = None
            self.indexer = None
            self.is_kv_source = False
            self.is_index_source = False

    def _retnet_enabled_for_layer(self):
        """本层是否参与 RetNetAssist 参数和状态更新。"""
        return is_retnet_assist_enabled_for_layer(self.config, self.layer_index)

    def _read_past_kv(self, attention_state):
        """读取上一轮 decode/prefill 保存的 K/V，兼容 paged 与 dense fallback。"""
        if attention_state is None:
            return None, None
        if attention_state.paged_kv_ref is not None:
            return self.paged_kv_cache.read(attention_state.paged_kv_ref)
        if attention_state.dense_kv_state:
            return attention_state.dense_kv_state
        return None, None

    def forward(
        self,
        x_norm,
        position_ids,
        rope_cache,
        rope_sequence_length=None,
        attention_mask=None,
        segment_ids=None,
        layer_state=None,
        request_id=DEFAULT_REQUEST_ID,
        use_kv_cache=True,
        collect_runtime_state=True,
        shared_sparse_state=None,
        index_rope_lengths=None,
        defer_page_write=False,
    ):
        """执行 MLA 局部注意力（V4.1 MQA 架构），并返回新的 Attention/RetNet 状态。

        Args:
            x_norm: LayerNorm 后的输入 [batch, seq, hidden]
            position_ids: 位置 ID
            rope_cache: LongRoPE2RotaryPositionEncoding 对象
            rope_sequence_length: RoPE 序列长度
            attention_mask: 注意力掩码
            segment_ids: 段落 ID（用于 sequence packing）
            layer_state: LayerStateV2，包含 attention/retnet_assist 状态
            request_id: 请求 ID
            use_kv_cache: 是否使用 KV cache
            collect_runtime_state: 是否收集运行态状态

        Returns:
            attention_output: 注意力输出
            new_state: 更新后的 LayerStateV2
        """
        layer_state = layer_state or LayerStateV2()
        batch_size, query_length, _ = x_norm.shape

        # ========== Q 投影（三层低秩，V4.1 标准）==========
        # H → q_lora_rank → num_heads × head_dim
        q_compressed = self.wq_a(x_norm)
        q_compressed = self.q_norm(q_compressed)
        q = self.wq_b(q_compressed)
        q = q.view(batch_size, query_length, self.num_heads, self.head_dim).transpose(1, 2)

        # ========== KV 投影（单层 MQA，V4.1 标准）==========
        # H → head_dim（单头，所有 Q 头共享）
        # V4.1: K 和 V 共享同一个向量
        kv = self.wkv(x_norm)
        kv = self.kv_norm(kv)
        # kv: [batch, seq, head_dim]

        # V4.1 MQA: K 和 V 共享同一个 head_dim 向量
        # 扩展到单 KV 头维度：[batch, seq, head_dim] → [batch, 1, seq, head_dim]
        kv = kv.unsqueeze(1)

        # 拆分 K 的 nope 和 rope 部分（V 使用完整的 kv）
        # head_dim = qk_nope_head_dim + qk_rope_head_dim
        k_nope = kv[..., :self.qk_nope_head_dim]
        k_pe = kv[..., self.qk_nope_head_dim:]

        # V 使用完整的 kv 向量（V4.1 MQA: K 和 V 共享）
        v = kv

        # ========== Q 拆分：nope + rope ==========
        q_nope, q_pe = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        # ========== RetNetAssist 摘要（可选）==========
        summary_sequence = None
        if self._retnet_enabled_for_layer():
            summary_sequence, retnet_state = self.retnet_assist(
                x_norm,
                attention_mask=attention_mask,
                segment_ids=segment_ids,
                previous_state=layer_state.retnet_assist,
                request_id=request_id,
                layer_index=self.layer_index,
                state_slot=self.retnet_state_slot,
                collect_runtime_state=collect_runtime_state,
            )
            # Q/K adapter 调制（应用到 rope 部分）
            q_pe, k_pe, adapter_metrics = self.q_adapter.apply_to_qk(
                summary_sequence,
                q_pe,
                k_pe,
                collect_runtime_metrics=collect_runtime_state,
            )
            retnet_state = replace(retnet_state, **adapter_metrics)
        else:
            retnet_state = None

        # ========== RoPE 应用（只应用到 rope 部分）==========
        q_pe, k_pe = rope_cache(
            q_pe,
            k_pe,
            position_ids,
            sequence_length=rope_sequence_length,
        )

        # ========== 重组 Q 和 K ==========
        # Q: [batch, num_heads, seq, head_dim] = [nope | rope]
        query_states = torch.cat([q_nope, q_pe], dim=-1)
        # K: [batch, 1, seq, head_dim] = [nope | rope] (MQA 单头)
        key_states = torch.cat([k_nope, k_pe], dim=-1)
        # V: [batch, 1, seq, v_head_dim] (MQA 单头)
        value_states = v

        # ========== Paged KV Cache 管理 ==========
        use_kv_cache = bool(use_kv_cache)
        past_k, past_v = self._read_past_kv(layer_state.attention) if use_kv_cache else (None, None)

        # ========== Sparse Attention: 修复问题1/4/5 - 跨层共享、decode缓存、请求状态 ==========
        # 从状态中读取历史压缩 latent 和 index K
        previous_sparse_state = layer_state.sparse_attention
        past_compress_latent = None
        past_index_k = None
        past_token_count = 0
        # 修复问题5：从请求状态读取compressor和indexer的缓存
        past_compressor_kv_state = None
        past_compressor_score_state = None

        if previous_sparse_state is not None:
            past_compress_latent = previous_sparse_state.compress_latent
            past_index_k = previous_sparse_state.index_k
            past_token_count = previous_sparse_state.token_count
            past_compressor_kv_state = previous_sparse_state.compressor_kv_state
            past_compressor_score_state = previous_sparse_state.compressor_score_state

        # KV 源层和索引源层可以位于不同 block。LPTV2 在层循环中维护本轮
        # 共享字典，索引源层从这里读取前一源层刚生成的 latent/index K。
        if shared_sparse_state is None:
            shared_sparse_state = {}
        if not self.is_kv_source:
            past_compress_latent = shared_sparse_state.get("compress_latent", past_compress_latent)

        # 计算当前全局位置（修复 C：使用累计 token_count 而非 past_k.size(2)）
        compress_start_pos = past_token_count
        current_token_count = past_token_count + query_length

        compress_kv = None
        new_compress_kv = None
        compress_idxs = None
        index_k = None
        new_compressor_kv_state = None
        new_compressor_score_state = None

        # ========== Sparse Attention: Compressor（压缩 KV）==========
        if self.sparse_enabled and self.compressor is not None:
            # 修复问题5：传入请求状态中的缓存
            new_compress_kv, new_compressor_kv_state, new_compressor_score_state = self.compressor(
                x_norm,
                start_pos=compress_start_pos,
                previous_kv_state=past_compressor_kv_state,
                previous_score_state=past_compressor_score_state,
                # 压缩器只写入本次新增的 token，decode 掩码还包含历史 KV。
                attention_mask=_slice_tail_mask(attention_mask, query_length),
                segment_ids=_slice_tail_mask(segment_ids, query_length),
            )
            compress_kv = new_compress_kv
            # compress_kv: [batch, n_groups, head_dim] 或 None

            # 修复问题1&4：拼接历史压缩 latent（RoPE 前）
            # 这样 compress_kv 包含从开始到当前的所有压缩组
            if compress_kv is not None and past_compress_latent is not None:
                compress_kv = torch.cat([
                    past_compress_latent.to(device=compress_kv.device, dtype=compress_kv.dtype),
                    compress_kv
                ], dim=1)
            elif past_compress_latent is not None:
                compress_kv = past_compress_latent.to(device=x_norm.device, dtype=x_norm.dtype)
        elif self.sparse_enabled and past_compress_latent is not None:
            # 非 KV 源层复用前一源层的压缩结果，不重复执行 Compressor。
            compress_kv = past_compress_latent.to(device=x_norm.device, dtype=x_norm.dtype)

        # 源层发布本次新增组及累计组。分离的索引层只投影新增组，
        # 其历史索引来自本层的请求状态；未形成新组时仍应查询历史。
        if self.is_kv_source:
            shared_sparse_state["new_compress_latent"] = new_compress_kv
            shared_sparse_state["compress_latent"] = compress_kv
        if self.indexer is not None and compress_kv is not None:
            selected, index_k = self.indexer(
                x=x_norm,
                qr=q_compressed,
                latent=shared_sparse_state.get("new_compress_latent"),
                start_pos=compress_start_pos,
                offset=0,
                rope_cache=rope_cache,
                position_ids=position_ids,
                previous_index_k=past_index_k,
                index_rope_lengths=index_rope_lengths,
                shared_candidates=shared_sparse_state.get("candidates"),
                segment_ids=segment_ids,
                attention_mask=attention_mask,
            )
            if self.indexer.is_candidate_source:
                shared_sparse_state["candidates"] = selected
            else:
                compress_idxs = selected

        # ========== 拼接历史 KV ==========
        if use_kv_cache and past_k is not None:
            key_states = torch.cat([past_k.to(device=key_states.device, dtype=key_states.dtype), key_states], dim=2)
            value_states = torch.cat([past_v.to(device=value_states.device, dtype=value_states.dtype), value_states], dim=2)

        # 修复问题4：在拼接历史KV后，计算正确的窗口offset并加到压缩索引上
        window_kv_length = key_states.size(2)
        if compress_idxs is not None:
            # 将压缩索引加上窗口KV的长度，使其指向正确的位置
            compress_idxs = torch.where(
                compress_idxs >= 0,
                compress_idxs + window_kv_length,
                compress_idxs
            )

        attention_state = None
        if use_kv_cache:
            if self.config.cache_backend == PAGED_KV_CACHE_BACKEND:
                attention_state = self.paged_kv_cache.attention_window_state(
                    request_id, self.layer_index, key_states, value_states,
                    layer_state.attention, query_length, defer_page_write,
                )
            else:
                attention_state = AttentionLayerState(
                    request_id=request_id,
                    layer_index=self.layer_index,
                    dense_kv_state=(key_states.detach(), value_states.detach()),
                )

        # ========== V4.1 Sparse Attention ==========
        # V4.1: K 和 V 共享同一个向量，移除单头维度
        # key_states: [batch, 1, seq, head_dim] → [batch, seq, head_dim]
        # value_states: [batch, 1, seq, head_dim] - 不使用，因为 V = K
        kv_shared = key_states.squeeze(1)  # [batch, seq, head_dim]

        # Sparse Attention: 处理压缩 KV（应用 RoPE）
        compress_kv_with_rope = None
        if compress_kv is not None:
            # compress_kv: [batch, n_groups, head_dim]
            # 需要应用 RoPE 到 rope 部分
            compress_k_nope = compress_kv[..., :self.qk_nope_head_dim]
            compress_k_pe = compress_kv[..., self.qk_nope_head_dim:]

            # 修复 C：计算压缩位置的 RoPE（使用全局位置）
            # 每组代表 compress_ratio 个 token，位置为 j * compress_ratio
            n_groups = compress_kv.size(1)
            compress_positions = torch.arange(
                0, n_groups * self.compress_ratio, self.compress_ratio,
                device=compress_kv.device, dtype=torch.long
            ).unsqueeze(0).expand(batch_size, -1)  # [batch, n_groups]

            # 应用 RoPE（只到 k_pe）
            compress_k_pe = compress_k_pe.unsqueeze(1)  # [batch, 1, n_groups, rope_dim]
            _, compress_k_pe = rope_cache(
                compress_k_pe,  # dummy q
                compress_k_pe,
                compress_positions,
                sequence_length=rope_sequence_length,
            )
            compress_k_pe = compress_k_pe.squeeze(1)  # [batch, n_groups, rope_dim]

            # 重组压缩 K
            compress_kv_with_rope = torch.cat([compress_k_nope, compress_k_pe], dim=-1)

            # 拼接窗口 KV + 压缩 KV
            kv_shared = torch.cat([kv_shared, compress_kv_with_rope], dim=1)
            # kv_shared: [batch, seq + n_groups, head_dim]

        # 生成 topk_idxs（窗口 + 压缩）
        window_size = self.config.attention_window_size
        seq_len = key_states.size(2)

        # 修复问题2：逐样本生成窗口索引，不使用第0行扩展到整个batch
        # 修复问题3：压缩区也需要应用padding/packing隔离
        # 1. 窗口索引（滑窗模式 + padding/packing 隔离）
        topk_idxs_list = []
        for batch_idx in range(batch_size):
            batch_topk_idxs = []
            for query_idx in range(query_length):
                start = max(0, query_idx + seq_len - query_length - window_size + 1)
                end = query_idx + seq_len - query_length + 1
                indices = torch.arange(start, end, device=x_norm.device, dtype=torch.int32)

                # 修复问题2：逐样本应用 attention_mask 和 segment_ids 隔离
                valid_mask = torch.ones(len(indices), dtype=torch.bool, device=x_norm.device)

                # Padding 隔离：屏蔽被 mask 掉的位置
                if attention_mask is not None and len(indices) > 0:
                    mask_len = attention_mask.size(1)
                    if mask_len >= seq_len:
                        # 使用当前样本的 mask，而非第0行
                        key_attention_mask = attention_mask[batch_idx, -seq_len:]
                        if end <= seq_len:
                            key_mask_slice = key_attention_mask[start:end]
                            valid_mask = valid_mask & key_mask_slice.bool()

                # Segment 隔离：sequence packing 时只看相同 segment 的 token
                if segment_ids is not None and len(indices) > 0:
                    seg_len = segment_ids.size(1)
                    if seg_len >= seq_len:
                        # 使用当前样本的 segment_ids，而非第0行
                        key_segment_ids = segment_ids[batch_idx, -seq_len:]
                        query_segment_id = segment_ids[batch_idx, -query_length + query_idx]
                        if end <= seq_len:
                            key_segment_slice = key_segment_ids[start:end]
                            # 只保留相同 segment 的位置（segment_id=0 表示 padding，也要屏蔽）
                            valid_mask = valid_mask & (key_segment_slice == query_segment_id) & (query_segment_id != 0)

                # 将无效位置标记为 -1
                indices = torch.where(valid_mask, indices, torch.tensor(-1, dtype=torch.int32, device=x_norm.device))

                # Pad 到 window_size（用 -1 表示无效）
                if len(indices) < window_size:
                    pad_len = window_size - len(indices)
                    pad = torch.full((pad_len,), -1, device=x_norm.device, dtype=torch.int32)
                    indices = torch.cat([indices, pad])
                batch_topk_idxs.append(indices)
            topk_idxs_list.append(torch.stack(batch_topk_idxs))  # [query_length, window_size]
        topk_idxs = torch.stack(topk_idxs_list)  # [batch, query_length, window_size]

        if compress_idxs is not None:
            # Indexer 已在候选选择之前应用因果、padding 和 packing 约束。
            topk_idxs = torch.cat([topk_idxs, compress_idxs], dim=-1)

        # V4.1 sparse attention
        # q: [batch, num_heads, query_length, head_dim] → [batch, query_length, num_heads, head_dim]
        query_transposed = query_states.transpose(1, 2)
        out = sparse_attn(
            query_transposed,
            kv_shared,
            self.attn_sink,
            topk_idxs,
            softmax_scale=self.softmax_scale,
        )  # [batch, query_length, num_heads, head_dim]

        # 转回 [batch, num_heads, query_length, head_dim]
        out = out.transpose(1, 2)

        # ========== O 投影（分组低秩，V4.1 标准）==========
        # out: [batch, num_heads, query_length, head_dim] → [batch, query_length, num_heads * head_dim]
        out = out.transpose(1, 2).contiguous().view(batch_size, query_length, self.num_heads * self.head_dim)

        # 分组低秩投影（V4.1: block-diagonal，使用 einsum）
        # 1. 将输出按 o_groups 分组：[batch, seq, num_heads * head_dim] → [batch, seq, o_groups, head_dim_per_group]
        head_dim_per_group = self.num_heads * self.head_dim // self.o_groups
        out_grouped = out.view(batch_size, query_length, self.o_groups, head_dim_per_group)

        # 2. wo_a 对每组独立投影（block-diagonal）：
        #    out_grouped: [batch, seq, o_groups, head_dim_per_group]
        #    wo_a: [o_groups, o_lora_rank, head_dim_per_group]
        #    → out_compressed: [batch, seq, o_groups, o_lora_rank]
        out_compressed = torch.einsum('bsgd,grd->bsgr', out_grouped, self.wo_a)
        out_compressed = out_compressed.reshape(batch_size, query_length, self.o_groups * self.o_lora_rank)

        # 3. wo_b 全局投影：[batch, seq, o_groups * o_lora_rank] → [batch, seq, hidden_size]
        attention_output = self.wo_b(out_compressed)

        # ========== Context Adapter（可选）==========
        if self._retnet_enabled_for_layer() and bool(self.config.retnet_context_adapter_enabled):
            attention_output, context_metrics = self.context_adapter(
                summary_sequence,
                attention_output,
                collect_runtime_metrics=collect_runtime_state,
            )
            retnet_state = replace(retnet_state, **context_metrics)

        # ========== 构造新的 LayerState ==========
        # 修复问题1/4/5：保存 Sparse Attention 状态供跨层共享
        sparse_state = None
        if self.sparse_enabled and use_kv_cache:
            # 保存压缩 latent（RoPE 前后）、index K 和 compressor/indexer 缓存
            sparse_state = SparseAttentionState(
                request_id=request_id,
                layer_index=self.layer_index,
                compress_latent=compress_kv.detach() if compress_kv is not None else None,
                compress_latent_with_rope=compress_kv_with_rope.detach() if compress_kv_with_rope is not None else None,
                index_k=index_k.detach() if index_k is not None else None,
                token_count=current_token_count,
                # 修复问题5：保存 compressor 的部分组状态
                compressor_kv_state=new_compressor_kv_state.detach() if new_compressor_kv_state is not None else None,
                compressor_score_state=new_compressor_score_state.detach() if new_compressor_score_state is not None else None,
            )

        new_state = replace(
            layer_state,
            attention=attention_state,
            retnet_assist=retnet_state,
            sparse_attention=sparse_state,
        )
        return attention_output, new_state


class LocalAttentionMixerV2(nn.Module):
    """Local Attention + RetNetAssist Q/QK adapter。"""

    def __init__(
        self,
        config,
        layer_index,
        retnet_assist,
        q_adapter,
        context_adapter,
        paged_kv_cache,
        *,
        retnet_state_slot=None,
    ):
        super().__init__()
        self.config = config
        self.layer_index = int(layer_index)
        self.retnet_state_slot = self.layer_index if retnet_state_slot is None else int(retnet_state_slot)
        self.hidden_size = int(config.hidden_size)
        self.num_heads = int(config.num_heads)
        self.num_kv_heads = int(config.num_kv_heads)
        self.head_dim = int(config.head_dim)
        self.dropout_rate = float(config.dropout_rate)
        self.retnet_assist = retnet_assist
        self.paged_kv_cache = paged_kv_cache
        self.q_adapter = q_adapter
        self.context_adapter = context_adapter
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.backend_decision = resolve_attention_backend(
            config.attention_backend_policy,
            priority=config.attention_backend_priority,
            required_capabilities=("training", "prefill", "sliding_window", "longrope2"),
            dtype=torch.get_default_dtype(),
        )

    def _retnet_enabled_for_layer(self):
        """本层是否参与 RetNetAssist 参数和状态更新。"""
        return is_retnet_assist_enabled_for_layer(self.config, self.layer_index)

    def _read_past_kv(self, attention_state):
        """读取上一轮 decode/prefill 保存的 K/V，兼容 paged 与 dense fallback。"""
        if attention_state is None:
            return None, None
        if attention_state.paged_kv_ref is not None:
            return self.paged_kv_cache.read(attention_state.paged_kv_ref)
        if attention_state.dense_kv_state:
            return attention_state.dense_kv_state
        return None, None

    def forward(
        self,
        x_norm,
        position_ids,
        rope_cache,
        rope_sequence_length=None,
        attention_mask=None,
        segment_ids=None,
        layer_state=None,
        request_id=DEFAULT_REQUEST_ID,
        use_kv_cache=True,
        collect_runtime_state=True,
        shared_sparse_state=None,
        defer_page_write=False,
    ):
        """执行单层局部注意力，并返回新的 Attention/RetNet 状态。"""
        layer_state = layer_state or LayerStateV2()
        batch_size, query_length, _ = x_norm.shape

        # Q/K/V 先由当前 token 的归一化特征生成，RetNetAssist 只在后续调制 Q/K；
        # 这样已写入 cache 的历史 K/V 不会被后验修改。
        q = self.q_proj(x_norm).view(batch_size, query_length, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x_norm).view(batch_size, query_length, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x_norm).view(batch_size, query_length, self.num_kv_heads, self.head_dim).transpose(1, 2)

        summary_sequence = None
        if self._retnet_enabled_for_layer():
            summary_sequence, retnet_state = self.retnet_assist(
                x_norm,
                attention_mask=attention_mask,
                segment_ids=segment_ids,
                previous_state=layer_state.retnet_assist,
                request_id=request_id,
                layer_index=self.layer_index,
                state_slot=self.retnet_state_slot,
                collect_runtime_state=collect_runtime_state,
            )
            # adapter metrics 会写入 RetNetAssistState，资源/实验报告可直接观察
            # delta_norm 与 alpha，便于区分机制是否真正参与前向。
            q, k, adapter_metrics = self.q_adapter.apply_to_qk(
                summary_sequence,
                q,
                k,
                collect_runtime_metrics=collect_runtime_state,
            )
            retnet_state = replace(retnet_state, **adapter_metrics)
        else:
            # 禁用 RetNetAssist 的层必须清空传入状态，避免 state pool 绑定时把共享 slot 的状态串到未启用层。
            retnet_state = None

        q, k = rope_cache(
            q,
            k,
            position_ids,
            sequence_length=rope_sequence_length,
        )
        use_kv_cache = bool(use_kv_cache)
        past_k, past_v = self._read_past_kv(layer_state.attention) if use_kv_cache else (None, None)

        if past_k is not None:
            k = torch.cat((past_k.to(k.device), k), dim=2)
            v = torch.cat((past_v.to(v.device), v), dim=2)
        # 块内第一个查询仍需要自己的完整窗口。只裁剪供下次调用的缓存，
        # 当前块的每个查询由因果滑窗 mask 选择对应的 KV。
        attention_state = None
        if use_kv_cache and self.config.cache_backend == PAGED_KV_CACHE_BACKEND:
            attention_state = self.paged_kv_cache.attention_window_state(
                request_id, self.layer_index, k, v, layer_state.attention, query_length, defer_page_write,
            )
        elif use_kv_cache:
            window_size = int(self.config.attention_window_size)
            attention_state = AttentionLayerState(
                request_id=request_id,
                layer_index=self.layer_index,
                dense_kv_state=(k[:, :, -window_size:].detach(), v[:, :, -window_size:].detach()),
                dense_token_count=(layer_state.attention.dense_token_count if layer_state.attention else 0) + query_length,
            )

        sdpa_mask = _build_local_attention_mask(
            attention_mask,
            query_length,
            k.size(2),
            x_norm.device,
            window_size=self.config.attention_window_size,
            segment_ids=segment_ids,
            allow_mask_elision=collect_runtime_state,
        )
        # 后端决策进入实际执行路径。当前 sdpa 是 CPU/Windows 可用的统一实现。
        # FlashAttention 只有在能力探测确认可用时才会被选择，避免记录与实际执行不一致。
        if self.backend_decision.selected_backend == "sdpa":
            out = optimized_scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=sdpa_mask,
                dropout_p=self.dropout_rate if self.training else 0.0,
                is_causal=False,
                enable_gqa=self.num_heads != self.num_kv_heads,
            )
        else:
            raise RuntimeError(
                f"Attention 后端 {self.backend_decision.selected_backend!r} 尚未注册执行实现。"
            )
        out = out.transpose(1, 2).contiguous().view(batch_size, query_length, self.hidden_size)
        attention_output = self.o_proj(out)
        if self._retnet_enabled_for_layer() and bool(self.config.retnet_context_adapter_enabled):
            attention_output, context_metrics = self.context_adapter(
                summary_sequence,
                attention_output,
                collect_runtime_metrics=collect_runtime_state,
            )
            retnet_state = replace(retnet_state, **context_metrics)

        new_state = replace(
            layer_state,
            attention=attention_state,
            retnet_assist=retnet_state,
        )
        return attention_output, new_state


class SwiGLUMoE(nn.Module):
    """使用打包权重和 grouped GEMM 的同质 SwiGLU-MoE FFN。

    专家权重沿用 ``nn.Linear`` 的参数方向，直接注册为三块大张量：
    ``expert_w1/expert_w3=[E,I,H]``、``expert_w2=[E,H,I]``。这样路由后
    可以按 expert 连续排列 token，并把同一投影的全部专家交给一次
    ``F.grouped_mm``；CPU 则使用 ``lpt_runtime.grouped_moe`` 的参考后端。
    """

    def __init__(self, config, layer_index):
        super().__init__()
        self.config = config
        self.layer_index = int(layer_index)
        self.hidden_size = int(config.hidden_size)
        self.num_experts = int(config.moe_num_experts)
        self.top_k = int(config.moe_top_k)
        self.router = nn.Linear(self.hidden_size, self.num_experts, bias=False)

        # V4.1 路由配置
        self.score_func = str(config.moe_score_func)
        self.gate_temp = float(config.moe_gate_temp)
        self.route_scale = float(config.moe_route_scale)

        # Per-expert bias（用于负载均衡，不影响最终权重）
        if config.moe_gate_bias_enabled:
            self.gate_bias = nn.Parameter(torch.zeros(self.num_experts, dtype=torch.float32))
        else:
            self.register_buffer("gate_bias", torch.zeros(self.num_experts, dtype=torch.float32))

        self.intermediate_size = ((int(8 * self.hidden_size / 3) + 255) // 256) * 256
        self.expert_w1 = nn.Parameter(
            torch.empty(self.num_experts, self.intermediate_size, self.hidden_size)
        )
        self.expert_w2 = nn.Parameter(
            torch.empty(self.num_experts, self.hidden_size, self.intermediate_size)
        )
        self.expert_w3 = nn.Parameter(
            torch.empty(self.num_experts, self.intermediate_size, self.hidden_size)
        )
        self._reset_expert_parameters()

    def _reset_expert_parameters(self):
        """按对应 ``nn.Linear`` 的 fan-in 界限初始化三块专家权重。"""
        first_bound = self.hidden_size**-0.5
        second_bound = self.intermediate_size**-0.5
        nn.init.uniform_(self.expert_w1, -first_bound, first_bound)
        nn.init.uniform_(self.expert_w3, -first_bound, first_bound)
        nn.init.uniform_(self.expert_w2, -second_bound, second_bound)

    def _build_grouped_routes(self, flat_x, flat_indices):
        """把 ``token×top_k`` 路由整理为按 expert 连续排列的批次。

        返回值中的 ``assignment_order`` 用于同步重排路由权重；输出只要求
        数学上等价，不再承诺旧实现的浮点累加顺序。``offsets`` 使用每个
        expert 的累计结束位置，正是 CUDA grouped GEMM 所需的布局；空
        expert 通过重复 offset 表示，不需要逐 expert 查找 token。
        """
        flat_expert_ids = flat_indices.reshape(-1)
        assignment_order = torch.argsort(flat_expert_ids, stable=True)
        sorted_expert_ids = flat_expert_ids[assignment_order]
        token_positions = torch.arange(
            flat_x.size(0),
            device=flat_x.device,
            dtype=torch.long,
        ).repeat_interleave(self.top_k)
        sorted_token_positions = token_positions[assignment_order]
        sorted_x = flat_x[sorted_token_positions]
        counts = torch.bincount(sorted_expert_ids, minlength=self.num_experts)
        offsets = counts.cumsum(dim=0, dtype=torch.int32)
        return (
            sorted_x,
            sorted_token_positions,
            assignment_order,
            offsets,
        )

    def forward(
        self,
        x_ffn,
        request_id=DEFAULT_REQUEST_ID,
        *,
        collect_runtime_metrics=True,
    ):
        """按 router top-k 稀疏执行 SwiGLU experts。

        路由策略基于 DeepSeek V4.1：
        - bias-shifted TopK：使用 gate_bias 影响专家选择（不影响权重）
        - sqrtsoftplus/sigmoid/softmax 评分函数
        - gate_temp 温度控制
        - route_scale 最终缩放

        路由 token 先按 expert 分组，再通过 grouped GEMM 一次处理每个
        expert 的全部 token。CUDA 路径消除了原先按 route×expert 的
        ``nonzero``/Python 循环；CPU 后端仅作为独立 smoke 参考实现。
        参数布局固定为 v2 新 schema，
        旧 checkpoint 需要通过离线转换器迁移后再加载。
        """
        # Router 计算（FP32 保证稳定性）
        router_logits = self.router(x_ffn).float() / self.gate_temp

        # 应用评分函数
        if self.score_func == "softmax":
            scores = F.softmax(router_logits, dim=-1)
        elif self.score_func == "sigmoid":
            scores = torch.sigmoid(router_logits)
        else:  # sqrtsoftplus (V4.1 默认)
            scores = F.softplus(router_logits).sqrt()

        # Bias-shifted TopK：bias 影响选择，但不影响权重
        scores_for_selection = scores + self.gate_bias.unsqueeze(0)
        _, topk_indices = torch.topk(scores_for_selection, k=self.top_k, dim=-1, sorted=False)

        # 权重来自原始 scores（不含 bias）
        topk_weights = scores.gather(-1, topk_indices)

        # 应用路由缩放
        topk_weights = topk_weights * self.route_scale
        topk_weights = topk_weights.to(dtype=x_ffn.dtype)

        flat_x = x_ffn.reshape(-1, self.hidden_size)
        flat_indices = topk_indices.reshape(-1, self.top_k)
        flat_weights = topk_weights.reshape(-1, self.top_k)
        (
            sorted_x,
            sorted_token_positions,
            assignment_order,
            offsets,
        ) = self._build_grouped_routes(flat_x, flat_indices)

        if sorted_x.numel() == 0:
            sorted_output = sorted_x.new_empty((0, self.hidden_size))
        elif sorted_x.is_cuda:
            sorted_output = grouped_swiglu_cuda(
                sorted_x,
                self.expert_w1,
                self.expert_w2,
                self.expert_w3,
                offsets,
            )
        else:
            sorted_output = grouped_swiglu_cpu(
                sorted_x,
                self.expert_w1,
                self.expert_w2,
                self.expert_w3,
                offsets,
            )

        if sorted_output.dtype != flat_x.dtype:
            sorted_output = sorted_output.to(dtype=flat_x.dtype)
        sorted_weights = flat_weights.reshape(-1)[assignment_order]
        routed_output = sorted_output * sorted_weights.unsqueeze(-1)
        flat_output = torch.zeros_like(flat_x).scatter_add(
            0,
            sorted_token_positions.unsqueeze(-1).expand(-1, self.hidden_size),
            routed_output,
        )
        moe_output = flat_output.view_as(x_ffn)

        moe_state = None
        if collect_runtime_metrics:
            expert_counts = torch.bincount(
                topk_indices.reshape(-1),
                minlength=self.num_experts,
            )
            router_probs = F.softmax(router_logits, dim=-1)
            # MoE 状态只保存观测指标，不保存专家中间激活，避免 checkpoint 膨胀。
            router_entropy = -(router_probs * router_probs.clamp_min(1e-12).log()).sum(dim=-1).mean()
            load_fraction = expert_counts.to(dtype=router_logits.dtype) / max(1, topk_indices.numel())
            load_balance_loss = (load_fraction * load_fraction).sum() * self.num_experts
            router_z_loss = torch.logsumexp(router_logits, dim=-1).pow(2).mean()
            moe_state = MoELayerState(
                request_id=request_id,
                layer_index=self.layer_index,
                expert_token_counts=tuple(int(value) for value in expert_counts.detach().cpu().tolist()),
                router_entropy=float(router_entropy.detach().cpu()),
                load_balance_loss=float(load_balance_loss.detach().cpu()),
                router_z_loss=float(router_z_loss.detach().cpu()),
            )
        return moe_output, moe_state


class xLSTMMemoryAssist(nn.Module):
    """FFN 侧外挂记忆 adapter。"""

    def __init__(self, config, layer_index):
        super().__init__()
        self.config = config
        self.layer_index = int(layer_index)
        self.hidden_size = int(config.hidden_size)
        self.state_dim = int(config.xlstm_memory_state_dim)
        self.input_proj = nn.Linear(self.hidden_size, self.state_dim, bias=False)
        self.state_proj = nn.Linear(self.state_dim, self.state_dim, bias=False)
        self.down_projection = nn.Linear(self.state_dim, int(config.xlstm_memory_adapter_rank), bias=False)
        self.up_projection = nn.Linear(int(config.xlstm_memory_adapter_rank), self.hidden_size, bias=False)
        self.beta = nn.Parameter(self._init_beta_parameter(config))

    @staticmethod
    def _init_beta_parameter(config):
        """把期望 beta 初值反解到 sigmoid 参数空间。"""
        beta_min, beta_max = config.xlstm_memory_adapter_beta_range
        target_beta = min(max(float(config.xlstm_memory_adapter_beta_init), float(beta_min)), float(beta_max))
        ratio = (target_beta - float(beta_min)) / max(float(beta_max) - float(beta_min), 1e-12)
        ratio = min(max(ratio, 1e-6), 1.0 - 1e-6)
        return torch.logit(torch.tensor(ratio, dtype=torch.float32))

    def _apply(self, fn):
        """保持 xLSTM beta 为 FP32，避免低秩记忆注入 scale 在混精中失真。"""
        super()._apply(fn)
        self.beta.data = self.beta.data.float()
        if self.beta.grad is not None:
            self.beta.grad.data = self.beta.grad.data.float()
        return self

    def effective_beta(self):
        """返回 clamp 到配置范围内的实际 memory adapter scale。"""
        beta_min, beta_max = self.config.xlstm_memory_adapter_beta_range
        return torch.sigmoid(self.beta.float()) * (float(beta_max) - float(beta_min)) + float(beta_min)

    def _enabled_for_layer(self):
        """当前层是否启用 xLSTMMemory。"""
        return is_xlstm_memory_enabled_for_layer(self.config, self.layer_index)

    def _boundary_metadata_triggers_reset(self, boundary_metadata):
        """根据外部边界元数据判断是否清零记忆。"""
        if boundary_metadata is None or "boundary_metadata" not in self.config.xlstm_memory_reset_trigger_mode:
            return False, None
        if isinstance(boundary_metadata, dict):
            if boundary_metadata.get("reset"):
                return True, str(boundary_metadata.get("reason") or "boundary_metadata")
            boundary_type = boundary_metadata.get("boundary_type") or boundary_metadata.get("type")
            if boundary_type in self.config.xlstm_memory_reset_boundary_policy:
                return True, f"boundary:{boundary_type}"
        elif isinstance(boundary_metadata, str):
            if boundary_metadata in self.config.xlstm_memory_reset_boundary_policy:
                return True, f"boundary:{boundary_metadata}"
        return False, None

    def _session_event_triggers_reset(self, session_event):
        """根据会话事件判断是否清零记忆。"""
        if session_event is None or "session_event" not in self.config.xlstm_memory_reset_trigger_mode:
            return False, None
        event_text = str(session_event)
        if event_text in {"reset", "session_reset"}:
            return True, f"session_event:{event_text}"
        return False, None

    def forward(
        self,
        h_ffn,
        layer_state=None,
        attention_mask=None,
        input_ids=None,
        boundary_metadata=None,
        session_event=None,
        request_id=DEFAULT_REQUEST_ID,
        collect_runtime_state=True,
        segment_ids=None,
    ):
        """更新 FFN 侧外挂记忆，并生成 memory-augmented FFN 输入。"""
        if not self._enabled_for_layer():
            return h_ffn, None
        previous_state = None if layer_state is None else layer_state.xlstm_memory
        memory_input = torch.tanh(self.input_proj(h_ffn))
        valid, last_segments, resets = _memory_visibility(memory_input, attention_mask, segment_ids, previous_state)
        row_counts = _row_counter(previous_state, "row_token_counts", h_ffn, getattr(previous_state, "token_count", 0))
        history = _row_counter(previous_state, "row_history_counts", h_ffn, getattr(previous_state, "token_count", 0))
        last_decay = _row_counter(previous_state, "row_last_decay", h_ffn,
                                  getattr(previous_state, "last_decay_token_count", 0))
        reset_counts = _row_counter(previous_state, "row_reset_counts", h_ffn, getattr(previous_state, "reset_count", 0))
        decay_counts = _row_counter(previous_state, "row_decay_counts", h_ffn, getattr(previous_state, "decay_count", 0))
        previous_memory = (h_ffn.new_zeros(h_ffn.size(0), self.state_dim)
                           if previous_state is None or previous_state.memory is None else previous_state.memory.to(h_ffn))

        boundary_ids = self.config.xlstm_memory_boundary_token_ids
        special = None
        if input_ids is not None and boundary_ids and "special_token" in self.config.xlstm_memory_reset_trigger_mode:
            special = valid & torch.isin(input_ids, input_ids.new_tensor(boundary_ids))
            resets = special if resets is None else resets | special
        _, reason = self._session_event_triggers_reset(session_event)
        if reason is None:
            _, reason = self._boundary_metadata_triggers_reset(boundary_metadata)
        if reason is not None:
            # 显式会话边界立即生效；终止行和 padding 不会由特殊 token 触发重置。
            external = torch.zeros_like(valid)
            external[:, 0] = True
            resets = external if resets is None else resets | external
        window = self.config.xlstm_memory_state_window_size
        effective_history = history if window is None else history.clamp_max(window)
        raw_memory_sequence, final_history = _memory_prefix(memory_input, valid, previous_memory, effective_history, resets)
        memory_sequence = self.state_proj(raw_memory_sequence)

        effective_beta_fp32 = self.effective_beta()
        adapter_delta = self.up_projection(self.down_projection(memory_sequence))
        adapter_delta = adapter_delta * valid.unsqueeze(-1).to(adapter_delta.dtype)
        effective_beta = effective_beta_fp32.to(dtype=h_ffn.dtype)
        if self.config.moe_router_input_mode == "memory_augmented_input":
            x_ffn = h_ffn + effective_beta * adapter_delta
        else:
            # ffn_norm_only_eval 用于消融：状态继续更新，但 Router/experts 不读取 adapter 输出。
            x_ffn = h_ffn

        final_counts = row_counts + valid.sum(dim=1)
        last_reason = getattr(previous_state, "last_reset_reason", None)
        if resets is not None:
            has_reset = resets.any(dim=1)
            # 最新边界重启该行的衰减时钟，与之前文档的长度无关。
            last_decay = torch.where(has_reset, final_counts - final_history, last_decay)
            reset_counts = reset_counts + resets.sum(dim=1)
            if collect_runtime_state and bool(has_reset.any()):
                last_reason = reason or ("special_token" if special is not None and bool(special.any()) else "segment")
        interval = self.config.xlstm_memory_state_decay_interval
        decay_steps = (final_counts - last_decay) // interval
        last_decay = last_decay + decay_steps * interval
        decay_counts = decay_counts + decay_steps
        decay_scale = self.config.xlstm_memory_state_decay_factor ** decay_steps.float()
        final_memory = raw_memory_sequence[:, -1] * decay_scale.to(h_ffn.dtype)[:, None]

        memory_norm = None
        adapter_delta_norm = None
        effective_beta_value = None
        if collect_runtime_state:
            memory_norm = float(final_memory.float().norm(dim=-1).mean().detach().cpu())
            adapter_delta_norm = float(adapter_delta.float().norm(dim=-1).mean().detach().cpu())
            effective_beta_value = float(effective_beta_fp32.detach().cpu())
        new_state = xLSTMMemoryState(
            request_id=request_id,
            layer_index=self.layer_index,
            memory=final_memory.detach(),
            token_count=int(final_counts.max()) if collect_runtime_state else 0,
            last_decay_token_count=int(last_decay.max()) if collect_runtime_state else 0,
            decay_count=int(decay_counts.max()) if collect_runtime_state else 0,
            reset_count=int(reset_counts.max()) if collect_runtime_state else 0,
            last_reset_reason=last_reason,
            row_token_counts=final_counts,
            row_history_counts=final_history,
            last_segment_ids=last_segments,
            row_last_decay=last_decay,
            row_decay_counts=decay_counts,
            row_reset_counts=reset_counts,
            effective_beta=effective_beta_value,
            memory_norm=memory_norm,
            adapter_delta_norm=adapter_delta_norm,
        )
        return x_ffn, new_state


class LPTBlockV2(nn.Module, HyperConnectionsMixin):
    """LPT v2 Decoder block。"""

    def __init__(
        self,
        config,
        layer_index,
        retnet_assist,
        q_adapter,
        context_adapter,
        paged_kv_cache,
        *,
        retnet_state_slot=None,
    ):
        super().__init__()
        self.layer_index = int(layer_index)
        self.mhc_enabled = bool(config.mhc_enabled)
        if self.mhc_enabled:
            # mHC 副本流在 block 之间传递，但只在进入 Attention/FFN 前
            # 合成为单流。这样保留现有 KV、RetNet 和 xLSTM 的状态协议，
            # 同时让 mHC 的 residual stream 真正跨层工作。
            self.init_hc_params(
                config.hidden_size,
                hc_mult=config.mhc_mult,
                hc_sinkhorn_iters=config.mhc_sinkhorn_iters,
                hc_eps=config.mhc_eps,
            )
        self.sequence_norm = RMSNorm(config.hidden_size)
        self.ffn_norm = RMSNorm(config.hidden_size)

        # 根据配置选择 MLA 或标准 Attention
        if config.use_mla:
            self.attention_mixer = MLALocalAttentionMixer(
                config,
                layer_index,
                retnet_assist,
                q_adapter,
                context_adapter,
                paged_kv_cache,
                retnet_state_slot=retnet_state_slot,
            )
        else:
            self.attention_mixer = LocalAttentionMixerV2(
                config,
                layer_index,
                retnet_assist,
                q_adapter,
                context_adapter,
                paged_kv_cache,
                retnet_state_slot=retnet_state_slot,
            )

        self.xlstm_memory = xLSTMMemoryAssist(config, layer_index)
        self.feed_forward = SwiGLUMoE(config, layer_index)

    def _apply(self, fn):
        """保留 mHC 路由参数为 FP32，主干可按配置转换为 BF16/FP16。"""
        super()._apply(fn)
        if self.mhc_enabled:
            for name in (
                "hc_attn_fn", "hc_attn_base", "hc_attn_scale",
                "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale",
            ):
                parameter = getattr(self, name)
                parameter.data = parameter.data.float()
                if parameter.grad is not None:
                    parameter.grad.data = parameter.grad.data.float()
        return self

    def forward(
        self,
        x,
        position_ids,
        rope_cache,
        rope_sequence_length=None,
        input_ids=None,
        attention_mask=None,
        segment_ids=None,
        memory_boundary_metadata=None,
        session_event=None,
        layer_state=None,
        request_id=DEFAULT_REQUEST_ID,
        use_kv_cache=True,
        collect_runtime_state=True,
        shared_sparse_state=None,
    ):
        """执行一个 LPT v2 block：Attention-First，再进入记忆增强 MoE FFN。"""
        layer_state = layer_state or LayerStateV2()
        if self.mhc_enabled:
            # 首个 block 接收普通单流，后续 block 复用上一层的多副本流。
            # expand 不复制底层存储，副本只在 mHC 运算产生新张量时物化。
            if x.dim() == 3:
                residual_stream = x.unsqueeze(2).expand(-1, -1, self.hc_mult, -1)
            else:
                residual_stream = x
            attn_pre, attn_post, attn_comb = self.hc_mixes(
                residual_stream,
                self.hc_attn_fn,
                self.hc_attn_scale,
                self.hc_attn_base,
            )
            attn_input = self.hc_pre(residual_stream, attn_pre)
            attn_out, layer_state = self.attention_mixer(
                self.sequence_norm(attn_input),
                position_ids=position_ids,
                rope_cache=rope_cache,
                rope_sequence_length=rope_sequence_length,
                attention_mask=attention_mask,
                segment_ids=segment_ids,
                layer_state=layer_state,
                request_id=request_id,
                use_kv_cache=use_kv_cache,
                collect_runtime_state=collect_runtime_state,
                shared_sparse_state=shared_sparse_state,
            )
            attn_stream = self.hc_post(attn_out, residual_stream, attn_post, attn_comb)

            ffn_pre, ffn_post, ffn_comb = self.hc_mixes(
                attn_stream,
                self.hc_ffn_fn,
                self.hc_ffn_scale,
                self.hc_ffn_base,
            )
            ffn_input = self.hc_pre(attn_stream, ffn_pre)
            h_ffn = self.ffn_norm(ffn_input)
            # xLSTMMemory 读取 FFN 前归一化特征，只影响 FFN 输入。
            x_ffn, xlstm_state = self.xlstm_memory(
                h_ffn,
                layer_state=layer_state,
                attention_mask=attention_mask,
                input_ids=input_ids,
                segment_ids=segment_ids,
                boundary_metadata=memory_boundary_metadata,
                session_event=session_event,
                request_id=request_id,
                collect_runtime_state=collect_runtime_state,
            )
            ffn_out, moe_state = self.feed_forward(
                x_ffn,
                request_id=request_id,
                collect_runtime_metrics=collect_runtime_state,
            )
            ffn_stream = self.hc_post(ffn_out, attn_stream, ffn_post, ffn_comb)
            x = ffn_stream
        else:
            attn_out, layer_state = self.attention_mixer(
                self.sequence_norm(x),
                position_ids=position_ids,
                rope_cache=rope_cache,
                rope_sequence_length=rope_sequence_length,
                attention_mask=attention_mask,
                segment_ids=segment_ids,
                layer_state=layer_state,
                request_id=request_id,
                use_kv_cache=use_kv_cache,
                collect_runtime_state=collect_runtime_state,
                shared_sparse_state=shared_sparse_state,
            )
            x = x + attn_out
            h_ffn = self.ffn_norm(x)
            # xLSTMMemory 读取 FFN 前归一化特征，只影响 FFN 输入。
            x_ffn, xlstm_state = self.xlstm_memory(
                h_ffn,
                layer_state=layer_state,
                attention_mask=attention_mask,
                input_ids=input_ids,
                segment_ids=segment_ids,
                boundary_metadata=memory_boundary_metadata,
                session_event=session_event,
                request_id=request_id,
                collect_runtime_state=collect_runtime_state,
            )
            ffn_out, moe_state = self.feed_forward(
                x_ffn,
                request_id=request_id,
                collect_runtime_metrics=collect_runtime_state,
            )
            x = x + ffn_out
        layer_state = replace(layer_state, moe=moe_state, xlstm_memory=xlstm_state)
        return x, layer_state


class LPTV2(nn.Module):
    """LPT v2 完整模型。"""

    def __init__(self, vocabulary_size, config=None, *, parameter_dtype=None):
        super().__init__()
        self.config = ModelConfig() if config is None else config
        self.vocabulary_size = int(vocabulary_size)
        # 梯度检查点开关，由训练循环控制；默认关闭，推理永远不启用。
        self.gradient_checkpointing = False
        self.token_embedding = nn.Embedding(self.vocabulary_size, self.config.hidden_size)
        self.thinking_mode_embedding = nn.Embedding(
            int(self.config.thinking_mode_count),
            self.config.hidden_size,
        )
        self.thinking_channel_embedding = nn.Embedding(
            int(self.config.thinking_channel_count),
            self.config.hidden_size,
        )
        # 原生 thinking 控制从零扰动开始，避免新控制张量在未训练前随机改变基座行为。
        nn.init.zeros_(self.thinking_mode_embedding.weight)
        nn.init.zeros_(self.thinking_channel_embedding.weight)
        self.paged_kv_cache = PagedKVCache(
            page_block_size=self.config.page_block_size,
            attention_window_size=self.config.attention_window_size,
        )
        self.retnet_layer_to_state_slot = _retnet_layer_to_state_slots(self.config)
        self.retnet_state_pool = RetNetAssistStatePool(
            self.config.num_layers,
            layer_to_state_slot=self.retnet_layer_to_state_slot,
            state_slot_count=_retnet_state_slot_count(self.config),
        )
        self.xlstm_memory_state_pool = xLSTMMemoryStatePool(self.config.num_layers)
        enabled_parameter_slots = {
            int(slot)
            for layer_index in range(int(self.config.num_layers))
            for slot in (_retnet_parameter_slot_for_layer(self.config, layer_index),)
            if slot is not None
        }
        # RetNet 参数共享与状态共享是两个独立维度：parameter_slot 决定模块复用，
        # state_slot 决定 request-bound 摘要复用。这里先按参数槽位构造共享模块。
        self.shared_retnet_assist = (
            SharedRetNetAssist(self.config)
            if 0 in enabled_parameter_slots
            else None
        )
        retnet_assist_by_slot = (
            {0: self.shared_retnet_assist}
            if self.shared_retnet_assist is not None
            else {}
        )
        q_adapter_by_slot = {}
        context_adapter_by_slot = {}

        def retnet_assist_for(parameter_slot):
            if parameter_slot not in retnet_assist_by_slot:
                retnet_assist_by_slot[parameter_slot] = SharedRetNetAssist(self.config)
            return retnet_assist_by_slot[parameter_slot]

        def q_adapter_for(parameter_slot):
            if parameter_slot not in q_adapter_by_slot:
                q_adapter_by_slot[parameter_slot] = QOnlyRetNetAdapter(self.config)
            return q_adapter_by_slot[parameter_slot]

        def context_adapter_for(parameter_slot):
            if parameter_slot not in context_adapter_by_slot:
                context_adapter_by_slot[parameter_slot] = RetNetContextAdapter(self.config)
            return context_adapter_by_slot[parameter_slot]

        def retnet_modules_for(layer_index):
            slot = _retnet_parameter_slot_for_layer(self.config, layer_index)
            if slot is None:
                return None, None, None
            context_adapter = (
                context_adapter_for(int(slot))
                if bool(self.config.retnet_context_adapter_enabled)
                else None
            )
            return retnet_assist_for(int(slot)), q_adapter_for(int(slot)), context_adapter

        self.layers = nn.ModuleList([
            LPTBlockV2(
                self.config,
                layer_index,
                *retnet_modules_for(layer_index),
                self.paged_kv_cache,
                retnet_state_slot=self.retnet_layer_to_state_slot[layer_index],
            )
            for layer_index in range(self.config.num_layers)
        ])
        self.final_norm = RMSNorm(self.config.hidden_size)
        self.lm_head = nn.Linear(self.config.hidden_size, self.vocabulary_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight

        # DSpark MTP heads（条件创建）
        if self.config.dspark_mtp_enabled:
            from .dspark_mtp import DSparkMarkovHead, DSparkConfidenceHead
            self.markov_head = DSparkMarkovHead(self.config, self.vocabulary_size)
            self.confidence_head = DSparkConfidenceHead(self.config)
        else:
            self.markov_head = None
            self.confidence_head = None

        self._rope_caches = nn.ModuleDict()
        # 精度和缓存上限属于实例，推理加载不改写训练全局配置。
        self.training_rope_cache_max_sequence_length = int(TrainingGlobalConfig.train_rope_cache_max_sequence_length)
        self.inference_rope_cache_max_sequence_length = int(InferenceGlobalConfig.inference_rope_cache_max_sequence_length)
        self.to(dtype=parameter_dtype or torch.get_default_dtype())

    @property
    def num_state_slots(self):
        """对外暴露每层 LayerStateV2 槽位数量。"""
        return self.config.num_layers

    @property
    def retnet_enabled_layer_count(self):
        """返回实际启用 RetNetAssist 的层数，供参数统计和报告使用。"""
        return count_retnet_assist_enabled_layers(self.config)

    def _build_rope_cache(self, max_seq_len, embedding_mode):
        """按训练/推理 scope 创建 LongRoPE2 rotary cache。"""
        return build_rotary_position_encoding(
            config=self.config,
            max_seq_len=max_seq_len,
            embedding_mode=embedding_mode,
        )

    def get_rope_cache(self, scope="inference"):
        """按 scope 缓存 RoPE 表，避免每个 forward 重建位置编码。"""
        max_seq_len, embedding_mode = {
            "train": (self.training_rope_cache_max_sequence_length, self.config.longrope2_train_embedding_mode),
            "inference": (self.inference_rope_cache_max_sequence_length, self.config.longrope2_inference_embedding_mode),
        }[scope]
        cache_key = f"{scope}_{embedding_mode}_{max_seq_len}"
        if cache_key not in self._rope_caches:
            rope_cache = self._build_rope_cache(max_seq_len, embedding_mode)
            rope_cache.to(device=self.token_embedding.weight.device, dtype=self.token_embedding.weight.dtype)
            self._rope_caches[cache_key] = rope_cache
        return self._rope_caches[cache_key]

    def reset_request_state(self, request_id=DEFAULT_REQUEST_ID):
        """释放指定 request 的 Paged KV；Assist 状态由专用 release 方法管理。"""
        self.paged_kv_cache.reset(request_id=request_id)

    def release_retnet_assist_state(self, request_id=DEFAULT_REQUEST_ID, reason="request_finished"):
        """显式释放 request-bound RetNetAssist 状态池条目。"""
        return self.retnet_state_pool.release(request_id, reason=reason)

    def release_xlstm_memory_state(self, request_id=DEFAULT_REQUEST_ID, reason="request_finished"):
        """显式释放 request-bound xLSTMMemory 状态池条目。"""
        return self.xlstm_memory_state_pool.release(request_id, reason=reason)

    def _collect_retnet_previous_states(self, layer_states):
        """按 state_slot 收集上一轮 RetNet 状态，支持 group/per-layer 状态共享。"""
        states_by_slot = {}
        for layer_index, layer_state in enumerate(layer_states):
            if not is_retnet_assist_enabled_for_layer(self.config, layer_index):
                continue
            if layer_state is None or layer_state.retnet_assist is None:
                continue
            state_slot = self.retnet_layer_to_state_slot[layer_index]
            states_by_slot[state_slot] = layer_state.retnet_assist
        return states_by_slot

    @staticmethod
    def _prepare_control_ids(ids, reference):
        """省略控制通道时使用默认的零号嵌入。"""
        if ids is None:
            return torch.zeros_like(reference, dtype=torch.long)
        return ids.to(device=reference.device, dtype=torch.long)

    def _needs_rowwise_sparse(self, input_ids, attention_mask, segment_ids, position_ids, layer_states):
        """不等长 MLA Sparse 批次逐行执行，避免 padding 进入状态。"""
        if not (self.config.use_mla and self.config.sparse_attention_enabled and input_ids.size(0) > 1):
            return False
        # MTP 收缩活动行后，历史页表以 row_paged_kv_refs 保存，即使活动行
        # 的长度恰好相同也不能走普通批量前向。普通路径只读取单个
        # paged_kv_ref，会静默丢弃这些行对应的历史 KV。
        if layer_states is not None:
            states = layer_states.values() if isinstance(layer_states, dict) else layer_states
            for state in states:
                attention = None if state is None else state.attention
                if attention is not None and attention.row_paged_kv_refs is not None:
                    return True
        for value in (attention_mask, segment_ids, position_ids):
            if value is not None and value.ndim == 2 and not bool((value == value[:1]).all()):
                return True
        rows = _attention_row_history(layer_states, input_ids.size(0), input_ids.device)
        return bool((rows != rows[0]).any())

    def _split_row_state(self, state, row):
        """从带行元数据的批状态提取紧凑单行状态。"""
        if state is None:
            return None
        attention = state.attention
        if attention is not None:
            row_refs = attention.row_paged_kv_refs
            ref = row_refs[row] if row_refs is not None else attention.paged_kv_ref
            source_row = 0 if row_refs is not None else row
            token_counts = attention.row_token_counts
            window_counts = attention.row_window_token_counts
            if ref is not None:
                token_counts = token_counts if token_counts is not None else ref.row_token_counts
                window_counts = window_counts if window_counts is not None else ref.row_window_token_counts
            token_count = int(token_counts[row].item()) if token_counts is not None else attention.dense_token_count
            if row_refs is not None:
                if ref is None:
                    # 空行没有自己的历史 KV，返回真正的空状态。保留原批量
                    # row_* 字段会让后续合并误走 dense fallback，丢弃其它行页表。
                    attention = None
                else:
                    attention = replace(attention, paged_kv_ref=ref, row_paged_kv_refs=None,
                                        dense_kv_state=(), dense_token_count=token_count,
                                        row_token_counts=None, row_window_token_counts=None)
            elif ref is not None:
                key, value = self.paged_kv_cache.read(ref)
                width = int(window_counts[row].item()) if window_counts is not None else key.size(2)
                attention = replace(attention, paged_kv_ref=None, row_paged_kv_refs=None,
                                    dense_kv_state=(key[source_row:source_row + 1, :, -width:], value[source_row:source_row + 1, :, -width:]),
                                    dense_token_count=token_count, row_token_counts=None,
                                    row_window_token_counts=None)
            elif attention is not None and attention.dense_kv_state:
                key, value = attention.dense_kv_state
                width = int(window_counts[row].item()) if window_counts is not None else key.size(2)
                if token_count <= 0 or width <= 0:
                    attention = None
                else:
                    attention = replace(attention, dense_kv_state=(key[row:row + 1, :, -width:], value[row:row + 1, :, -width:]),
                                        dense_token_count=token_count, row_token_counts=None,
                                        row_window_token_counts=None)
        sparse = state.sparse_attention
        if sparse is not None:
            group_count = int(sparse.row_group_counts[row].item()) if sparse.row_group_counts is not None else None
            values = {}
            for name in ("compress_latent", "compress_latent_with_rope", "index_k"):
                value = getattr(sparse, name)
                if value is not None:
                    value = value[row:row + 1]
                    if group_count is not None:
                        value = value[:, :group_count]
                    values[name] = value
            for name in ("compressor_kv_state", "compressor_score_state"):
                value = getattr(sparse, name)
                values[name] = None if value is None else value[row:row + 1]
            sparse = replace(sparse, **values,
                             token_count=int(sparse.row_token_counts[row].item()) if sparse.row_token_counts is not None else sparse.token_count,
                             row_token_counts=None, row_group_counts=None)
        retnet = state.retnet_assist
        if retnet is not None:
            history_count = (retnet.row_history_counts[row:row + 1]
                             if retnet.row_history_counts is not None else None)
            retnet = replace(retnet, request_id=retnet.request_id,
                             summary=None if retnet.summary is None else retnet.summary[row:row + 1],
                             token_count=int(retnet.row_token_counts[row].item()) if retnet.row_token_counts is not None else retnet.token_count,
                             row_token_counts=None, row_history_counts=history_count,
                             last_segment_ids=None if retnet.last_segment_ids is None else retnet.last_segment_ids[row:row + 1])
        memory = state.xlstm_memory
        if memory is not None:
            def _row_value(name):
                value = getattr(memory, name)
                return None if value is None else value[row:row + 1]
            memory = replace(memory, memory=None if memory.memory is None else memory.memory[row:row + 1],
                             token_count=int(memory.row_token_counts[row].item()) if memory.row_token_counts is not None else memory.token_count,
                             row_token_counts=None, row_history_counts=_row_value("row_history_counts"),
                             row_last_decay=_row_value("row_last_decay"),
                             row_decay_counts=_row_value("row_decay_counts"),
                             row_reset_counts=_row_value("row_reset_counts"),
                             last_segment_ids=None if memory.last_segment_ids is None else memory.last_segment_ids[row:row + 1])
        return LayerStateV2(attention=attention, sparse_attention=sparse,
                            retnet_assist=retnet, xlstm_memory=memory, moe=state.moe)

    def _merge_row_states(self, states, request_id):
        """合并逐行状态并记录每行有效长度。"""
        merged = []
        for layer_index in range(len(states[0])):
            rows = [value[layer_index] for value in states]
            attention = None
            if any(value.attention is not None for value in rows):
                row_refs = tuple(None if value.attention is None else value.attention.paged_kv_ref for value in rows)
                if all(
                    value.attention is None
                    or value.attention.paged_kv_ref is not None
                    or (not value.attention.dense_kv_state and value.attention.dense_token_count == 0)
                    for value in rows
                ):
                    page_ids = []
                    old_key = (request_id, layer_index)
                    old_ids = self.paged_kv_cache._request_layer_pages.get(old_key, ())
                    for row, ref in enumerate(row_refs):
                        if ref is None:
                            continue
                        ref = replace(ref, request_id=request_id)
                        row_refs = row_refs[:row] + (ref,) + row_refs[row + 1:]
                        page_ids.extend(ref.page_ids)
                        temp_key = (f"{request_id}::row{row}", layer_index)
                        temp_pages = self.paged_kv_cache._request_layer_pages.pop(temp_key, ())
                        self.paged_kv_cache._request_layer_pages[(request_id, layer_index)] = tuple(
                            self.paged_kv_cache._request_layer_pages.get((request_id, layer_index), ()) + tuple(temp_pages)
                        )
                    for page_id in old_ids:
                        if page_id not in page_ids:
                            self.paged_kv_cache._pages.pop(page_id, None)
                    self.paged_kv_cache._request_layer_pages[old_key] = tuple(page_ids)
                    counts = torch.tensor([
                        0 if value.attention is None else (
                            value.attention.dense_token_count
                            if value.attention.dense_token_count
                            else (value.attention.paged_kv_ref.token_count
                                  if value.attention.paged_kv_ref is not None else 0)
                        )
                        for value in rows
                    ])
                    widths = torch.tensor([0 if ref is None else self.paged_kv_cache.read(ref)[0].size(2) for ref in row_refs])
                    attention = AttentionLayerState(request_id, layer_index, row_token_counts=counts,
                                                    row_window_token_counts=widths,
                                                    row_paged_kv_refs=row_refs)
                else:
                    keys, vals, counts, widths = [], [], [], []
                    template_key = next((value.attention.dense_kv_state[0] for value in rows
                                         if value.attention is not None and value.attention.dense_kv_state), None)
                    if template_key is None:
                        template_key = torch.zeros(1, 1, 0, self.config.head_dim,
                                                   device=self.token_embedding.weight.device,
                                                   dtype=self.token_embedding.weight.dtype)
                    for value in rows:
                        att = value.attention
                        if att is None or not att.dense_kv_state:
                            key = template_key.new_zeros((1, template_key.size(1), 0, template_key.size(-1)))
                            val = key.clone()
                        else:
                            key, val = att.dense_kv_state
                        keys.append(key); vals.append(val); counts.append(0 if att is None else att.dense_token_count); widths.append(key.size(2))
                    width = max(widths)
                    keys = torch.cat([F.pad(key, (0, 0, width - key.size(2), 0)) for key in keys])
                    vals = torch.cat([F.pad(val, (0, 0, width - val.size(2), 0)) for val in vals])
                    row_counts = torch.tensor(counts, device=keys.device)
                    row_widths = torch.tensor(widths, device=keys.device)
                    attention = AttentionLayerState(request_id, layer_index,
                                                    dense_kv_state=(keys, vals), dense_token_count=max(counts),
                                                    row_token_counts=row_counts, row_window_token_counts=row_widths)
            sparse_rows = [value.sparse_attention for value in rows]
            sparse = None
            if any(value is not None for value in sparse_rows):
                def pad(name):
                    values = [None if value is None else getattr(value, name) for value in sparse_rows]
                    if all(value is None for value in values):
                        return None
                    template = next(value for value in values if value is not None)
                    width = max(value.size(1) for value in values if value is not None)
                    result = template.new_zeros((len(values), width, template.size(-1)))
                    for row, value in enumerate(values):
                        if value is not None:
                            result[row, :value.size(1)] = value[0]
                    return result
                def pad_state(name):
                    values = [None if value is None else getattr(value, name) for value in sparse_rows]
                    if all(value is None for value in values):
                        return None
                    template = next(value for value in values if value is not None)
                    return torch.cat([
                        template.new_zeros((1,) + template.shape[1:]) if value is None else value
                        for value in values
                    ], dim=0)
                sparse = SparseAttentionState(
                    request_id=request_id, layer_index=layer_index,
                    compress_latent=pad("compress_latent"), compress_latent_with_rope=pad("compress_latent_with_rope"),
                    index_k=pad("index_k"), token_count=max(0 if value is None else value.token_count for value in sparse_rows),
                    compressor_kv_state=pad_state("compressor_kv_state"),
                    compressor_score_state=pad_state("compressor_score_state"),
                    row_token_counts=torch.tensor([0 if value is None else value.token_count for value in sparse_rows], device=next(value for value in sparse_rows if value is not None).compress_latent.device),
                    row_group_counts=torch.tensor([0 if value is None or value.compress_latent is None else value.compress_latent.size(1) for value in sparse_rows], device=next(value for value in sparse_rows if value is not None).compress_latent.device),
                )
            ret_values = [value.retnet_assist for value in rows]
            retnet = None
            if any(value is not None for value in ret_values):
                first = next(value for value in ret_values if value is not None)
                ret_values = [
                    value if value is not None else replace(
                        first, summary=torch.zeros_like(first.summary[:1]), token_count=0,
                        row_token_counts=torch.zeros(1, dtype=torch.long, device=first.summary.device),
                        row_history_counts=torch.zeros(1, dtype=torch.long, device=first.summary.device),
                        last_segment_ids=None if first.last_segment_ids is None else torch.zeros_like(first.last_segment_ids[:1]),
                    )
                    for value in ret_values
                ]
                retnet = replace(first, request_id=request_id,
                                 summary=torch.cat([value.summary for value in ret_values], dim=0),
                                 token_count=max(value.token_count for value in ret_values),
                                 row_token_counts=torch.tensor([value.token_count for value in ret_values], device=first.summary.device),
                                 row_history_counts=torch.cat([
                                     value.row_history_counts if value.row_history_counts is not None
                                     else torch.tensor([value.token_count], device=first.summary.device)
                                     for value in ret_values
                                 ], dim=0),
                                 last_segment_ids=(None if any(value.last_segment_ids is None for value in ret_values)
                                                   else torch.cat([value.last_segment_ids for value in ret_values], dim=0)))
            mem_values = [value.xlstm_memory for value in rows]
            memory = None
            if any(value is not None for value in mem_values):
                first = next(value for value in mem_values if value is not None)
                mem_values = [
                    value if value is not None else replace(
                        first, memory=torch.zeros_like(first.memory[:1]), token_count=0,
                        last_decay_token_count=0, decay_count=0, reset_count=0,
                        row_token_counts=torch.zeros(1, dtype=torch.long, device=first.memory.device),
                        row_history_counts=torch.zeros(1, dtype=torch.long, device=first.memory.device),
                        row_last_decay=torch.zeros(1, dtype=torch.long, device=first.memory.device),
                        row_decay_counts=torch.zeros(1, dtype=torch.long, device=first.memory.device),
                        row_reset_counts=torch.zeros(1, dtype=torch.long, device=first.memory.device),
                        last_segment_ids=None if first.last_segment_ids is None else torch.zeros_like(first.last_segment_ids[:1]),
                    )
                    for value in mem_values
                ]
                memory = replace(first, request_id=request_id,
                                 memory=torch.cat([value.memory for value in mem_values], dim=0),
                                 token_count=max(value.token_count for value in mem_values),
                                 last_decay_token_count=max(value.last_decay_token_count for value in mem_values),
                                 decay_count=max(value.decay_count for value in mem_values),
                                 reset_count=max(value.reset_count for value in mem_values),
                                 row_token_counts=torch.tensor([value.token_count for value in mem_values], device=first.memory.device),
                                 row_history_counts=torch.cat([
                                     value.row_history_counts if value.row_history_counts is not None
                                     else torch.tensor([value.token_count], device=first.memory.device)
                                     for value in mem_values
                                 ], dim=0),
                                 row_last_decay=torch.cat([
                                     value.row_last_decay if value.row_last_decay is not None
                                     else torch.tensor([value.last_decay_token_count], device=first.memory.device)
                                     for value in mem_values
                                 ], dim=0),
                                 row_decay_counts=torch.cat([
                                     value.row_decay_counts if value.row_decay_counts is not None
                                     else torch.tensor([value.decay_count], device=first.memory.device)
                                     for value in mem_values
                                 ], dim=0),
                                 row_reset_counts=torch.cat([
                                     value.row_reset_counts if value.row_reset_counts is not None
                                     else torch.tensor([value.reset_count], device=first.memory.device)
                                     for value in mem_values
                                 ], dim=0),
                                 last_segment_ids=(None if any(value.last_segment_ids is None for value in mem_values)
                                                   else torch.cat([value.last_segment_ids for value in mem_values], dim=0)))
            moe_values = [value.moe for value in rows]
            moe = None
            if any(value is not None for value in moe_values):
                first = next(value for value in moe_values if value is not None)
                moe_values = [value if value is not None else replace(first, expert_token_counts=tuple(0 for _ in first.expert_token_counts)) for value in moe_values]
                moe = replace(first, request_id=request_id,
                              expert_token_counts=tuple(sum(value.expert_token_counts[i] for value in moe_values) for i in range(len(first.expert_token_counts))))
            merged.append(LayerStateV2(attention=attention, sparse_attention=sparse,
                                       retnet_assist=retnet, xlstm_memory=memory, moe=moe))
        return tuple(merged)

    def _forward_sparse_rows(self, input_ids, *, layer_states, attention_mask, segment_ids,
                             position_ids, thinking_mode_ids, target_channel_ids, request_id,
                             rope_cache_scope, output_hidden_states, use_kv_cache,
                             collect_runtime_state, rope_sequence_length,
                             memory_boundary_metadata, session_event, labels,
                             loss_chunk_tokens, compute_draft, compute_confidence):
        """逐行运行 Sparse MLA 批次。"""
        device = self.token_embedding.weight.device
        input_ids = input_ids.to(device=device)
        attention_mask = None if attention_mask is None else attention_mask.to(device=device)
        segment_ids = None if segment_ids is None else segment_ids.to(device=device)
        position_ids = None if position_ids is None else position_ids.to(device=device)
        thinking_mode_ids = None if thinking_mode_ids is None else thinking_mode_ids.to(device=device)
        target_channel_ids = None if target_channel_ids is None else target_channel_ids.to(device=device)
        labels = None if labels is None else labels.to(device=device)
        batch, length = input_ids.shape
        logits = torch.zeros(batch, length, self.config.vocab_size, device=device,
                             dtype=self.lm_head.weight.dtype)
        states = []
        hidden_rows = []
        loss_rows = []
        for row in range(batch):
            query_valid = torch.ones(length, dtype=torch.bool, device=device)
            if attention_mask is not None:
                query_valid = attention_mask[row, -length:].bool()
            positions = query_valid.nonzero(as_tuple=False).flatten()
            if layer_states is None:
                full_valid = torch.arange(length, device=device) if attention_mask is None else attention_mask[row].bool().nonzero(as_tuple=False).flatten()
                row_input = input_ids[row:row + 1].index_select(1, full_valid)
                row_mask = torch.ones((1, row_input.size(1)), device=device, dtype=torch.long)
                row_segments = None if segment_ids is None else segment_ids[row:row + 1].index_select(1, full_valid)
                row_position = None if position_ids is None else position_ids[row:row + 1].index_select(1, full_valid)
                prior = None
            else:
                prior = tuple(self._split_row_state(value, row) for value in layer_states)
                history = int(_attention_row_history(prior, 1, device)[0].item())
                row_input = input_ids[row:row + 1].index_select(1, positions)
                row_mask = torch.ones((1, history + row_input.size(1)), device=device, dtype=torch.long)
                if segment_ids is None:
                    row_segments = None
                else:
                    history_segments = segment_ids[row, :-length]
                    if attention_mask is not None:
                        history_segments = history_segments[attention_mask[row, :-length].bool()]
                    query_segments = segment_ids[row, -length:].index_select(0, positions)
                    row_segments = torch.cat((history_segments, query_segments)).unsqueeze(0)
                row_position = None if position_ids is None else position_ids[row:row + 1].index_select(1, positions)
            if row_input.size(1) == 0:
                states.append(prior if prior is not None else (None if not use_kv_cache else tuple(LayerStateV2() for _ in self.layers)))
                hidden_rows.append(None)
                continue
            row_indices = full_valid if layer_states is None else positions
            row_labels = None if labels is None else labels[row:row + 1].index_select(1, row_indices)
            result = self.forward(row_input, position_ids=row_position, attention_mask=row_mask,
                                  segment_ids=row_segments,
                                  thinking_mode_ids=None if thinking_mode_ids is None else thinking_mode_ids[row:row + 1].index_select(1, row_indices),
                                  target_channel_ids=None if target_channel_ids is None else target_channel_ids[row:row + 1].index_select(1, row_indices),
                                  layer_states=prior, rope_cache_scope=rope_cache_scope,
                                  request_id=f"{request_id}::row{row}", output_hidden_states=output_hidden_states,
                                  use_kv_cache=use_kv_cache, collect_runtime_state=collect_runtime_state,
                                  rope_sequence_length=rope_sequence_length,
                                  memory_boundary_metadata=memory_boundary_metadata,
                                  session_event=session_event, labels=row_labels,
                                  loss_chunk_tokens=loss_chunk_tokens,
                                  compute_draft=compute_draft, compute_confidence=compute_confidence,
                                  _rowwise_dispatch=True)
            if "logits" in result:
                logits[row, positions] = result["logits"][0]
            if "loss_dict" in result:
                if row_labels is None:
                    weight = torch.ones((), device=device)
                else:
                    weight = row_labels[:, 1:].ne(-100).sum().to(dtype=torch.float32).clamp_min(1)
                loss_rows.append((result["loss_dict"], weight))
            hidden_rows.append(result.get("hidden_states"))
            states.append(result["layer_states"])
        merged = None if not use_kv_cache or all(state is None for state in states) else self._merge_row_states(states, request_id)
        output = {"logits": logits, "layer_states": merged}
        if output_hidden_states and any(value is not None for value in hidden_rows):
            hidden_count = len(next(value for value in hidden_rows if value is not None))
            hidden = []
            for layer_index in range(hidden_count):
                width = next(value[layer_index].size(-1) for value in hidden_rows if value is not None)
                full = torch.zeros(batch, length, width, device=device,
                                   dtype=next(value[layer_index].dtype for value in hidden_rows if value is not None))
                for row, value in enumerate(hidden_rows):
                    if value is not None:
                        query = torch.ones(length, dtype=torch.bool, device=device) if attention_mask is None else attention_mask[row, -length:].bool()
                        full[row, query] = value[layer_index][0]
                hidden.append(full)
            output["hidden_states"] = tuple(hidden)
        elif output_hidden_states:
            output["hidden_states"] = tuple(
                torch.zeros(batch, length, self.config.hidden_size, device=device,
                            dtype=self.token_embedding.weight.dtype)
                for _ in self.layers
            )
        if loss_rows:
            output["loss_dict"] = {
                name: sum(losses[name] * weight for losses, weight in loss_rows if name in losses)
                / sum(weight for losses, weight in loss_rows if name in losses)
                for name in {name for losses, _ in loss_rows for name in losses}
            }
        return output

    def forward(
        self,
        input_ids,
        position_ids=None,
        attention_mask=None,
        segment_ids=None,
        thinking_mode_ids=None,
        target_channel_ids=None,
        memory_boundary_metadata=None,
        session_event=None,
        layer_states=None,
        rope_cache_scope="inference",
        request_id=DEFAULT_REQUEST_ID,
        use_kv_cache=True,
        collect_runtime_state=None,
        rope_sequence_length=None,
        output_hidden_states=False,
        labels=None,
        loss_chunk_tokens=None,
        compute_draft=True,
        compute_confidence=True,
        _rowwise_dispatch=False,
    ):
        """计算已校验批次的 logits 和层状态，指定 loss_chunk_tokens 时直接计算监督损失。"""
        if not _rowwise_dispatch and self._needs_rowwise_sparse(
            input_ids, attention_mask, segment_ids, position_ids, layer_states
        ):
            return self._forward_sparse_rows(
                input_ids, layer_states=layer_states, attention_mask=attention_mask,
                segment_ids=segment_ids, position_ids=position_ids,
                thinking_mode_ids=thinking_mode_ids, target_channel_ids=target_channel_ids,
                request_id=request_id, rope_cache_scope=rope_cache_scope,
                output_hidden_states=output_hidden_states,
                use_kv_cache=use_kv_cache,
                collect_runtime_state=collect_runtime_state,
                rope_sequence_length=rope_sequence_length,
                memory_boundary_metadata=memory_boundary_metadata,
                session_event=session_event,
                labels=labels,
                loss_chunk_tokens=loss_chunk_tokens,
                compute_draft=compute_draft,
                compute_confidence=compute_confidence,
            )
        embedding_device = self.token_embedding.weight.device
        input_ids = input_ids.to(device=embedding_device)
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=embedding_device)
        else:
            attention_mask = attention_mask.to(device=embedding_device, dtype=torch.long)
        if position_ids is None:
            # 续接已有请求时，decode 输入只包含新增 token，位置必须从历史长度继续。
            # 没有历史状态的前向仍沿用 attention_mask 计算位置。
            previous_token_count = _attention_history_length(layer_states)
            if previous_token_count:
                position_ids = torch.arange(
                    previous_token_count,
                    previous_token_count + input_ids.size(1),
                    device=embedding_device,
                    dtype=torch.long,
                ).unsqueeze(0).expand(input_ids.size(0), -1)
            else:
                position_ids = build_position_ids(attention_mask)[:, -input_ids.size(1):]
        else:
            position_ids = position_ids.to(device=embedding_device, dtype=torch.long)
        if rope_sequence_length is None:
            # 调用方可提供已有的逻辑长度，避免从设备回读位置。
            rope_sequence_length = int(position_ids.max().item()) + 1
        else:
            rope_sequence_length = int(rope_sequence_length)
        if segment_ids is not None:
            segment_ids = segment_ids.to(device=embedding_device, dtype=torch.long)
        thinking_mode_ids = self._prepare_control_ids(thinking_mode_ids, input_ids)
        target_channel_ids = self._prepare_control_ids(target_channel_ids, input_ids)

        rope_cache = self.get_rope_cache(rope_cache_scope)
        hidden_states = (
            self.token_embedding(input_ids)
            + self.thinking_mode_embedding(thinking_mode_ids)
        )
        if self.config.mhc_enabled:
            # mHC 在模型入口创建副本流，并在最终归一化前聚合。中间层
            # 仍只把合成后的单流送入 Attention、KV、RetNet 和 xLSTM。
            hidden_states = hidden_states.unsqueeze(2).expand(
                -1, -1, int(self.config.mhc_mult), -1
            )
        # 训练 workflow 不传历史状态且明确关闭 KV cache；这条路径的返回状态只会被丢弃，
        # 因此不需要为运行态观测指标同步 CUDA。显式传入历史状态时仍保持完整状态语义。
        if collect_runtime_state is None:
            collect_runtime_state = not (
                self.training
                and not bool(use_kv_cache)
                and layer_states is None
                and memory_boundary_metadata is None
                and session_event is None
            )
        else:
            collect_runtime_state = bool(collect_runtime_state)
        previous_states = (None,) * len(self.layers) if layer_states is None else layer_states
        previous_retnet_states = self._collect_retnet_previous_states(previous_states)
        # 训练时不收集状态，避免显存浪费
        new_states = [] if collect_runtime_state else None

        # MTP: 记录中间层隐藏状态
        all_hidden_states = [] if output_hidden_states else None
        use_auxiliary_heads = (
            self.training and self.config.dspark_mtp_enabled and labels is not None
            and (compute_draft or compute_confidence)
        )
        target_layer_hidden_states = [] if use_auxiliary_heads else None
        # 本轮层间共享的 Sparse 数据。源层完成后立即写入，后续索引源层消费。
        shared_sparse_state = {}

        for layer_index, layer in enumerate(self.layers):
            layer_state = previous_states[layer_index] or LayerStateV2()
            if is_retnet_assist_enabled_for_layer(self.config, layer_index):
                state_slot = self.retnet_layer_to_state_slot[layer_index]
                if state_slot in previous_retnet_states:
                    # 同一个 RetNet state_slot 可能被多个层共享；传入 block 前只改 layer_index，
                    # 状态张量本身不复制，避免 group/per-layer 策略分叉时语义漂移。
                    layer_state = replace(
                        layer_state,
                        retnet_assist=replace(previous_retnet_states[state_slot], layer_index=layer_index),
                    )
            layer_device = next(layer.parameters()).device
            if hidden_states.device != layer_device:
                # execution plan 可能把不同 block 放到不同设备；forward 在层边界显式迁移。
                hidden_states = hidden_states.to(device=layer_device)
            layer_input_ids = input_ids.to(device=layer_device)
            layer_position_ids = position_ids.to(device=layer_device)
            layer_attention_mask = attention_mask.to(device=layer_device, dtype=torch.long)
            layer_segment_ids = segment_ids.to(device=layer_device, dtype=torch.long) if segment_ids is not None else None
            if rope_cache.original_embedding.rescale_factors.device != layer_device:
                rope_cache.to(device=layer_device, dtype=hidden_states.dtype)

            # 如果启用梯度检查点且处于训练模式，使用 checkpoint 包装层前向
            if self.gradient_checkpointing and self.training:
                # 梯度检查点：不保存中间激活值，反向时重新计算，节省显存但增加计算时间
                # 使用关键字参数来传递，避免非 Tensor 对象（如 rope_cache）被序列化问题
                hidden_states, new_layer_state = torch.utils.checkpoint.checkpoint(
                    layer,
                    hidden_states,
                    use_reentrant=False,
                    input_ids=layer_input_ids,
                    position_ids=layer_position_ids,
                    rope_cache=rope_cache,
                    rope_sequence_length=rope_sequence_length,
                    attention_mask=layer_attention_mask,
                    segment_ids=layer_segment_ids,
                    memory_boundary_metadata=memory_boundary_metadata,
                    session_event=session_event,
                    layer_state=layer_state,
                    request_id=request_id,
                    use_kv_cache=use_kv_cache,
                    collect_runtime_state=collect_runtime_state,
                    shared_sparse_state=shared_sparse_state,
                )
            else:
                # 正常前向传播
                hidden_states, new_layer_state = layer(
                    hidden_states,
                    input_ids=layer_input_ids,
                    position_ids=layer_position_ids,
                    rope_cache=rope_cache,
                    rope_sequence_length=rope_sequence_length,
                    attention_mask=layer_attention_mask,
                    segment_ids=layer_segment_ids,
                    memory_boundary_metadata=memory_boundary_metadata,
                    session_event=session_event,
                    layer_state=layer_state,
                    request_id=request_id,
                    use_kv_cache=use_kv_cache,
                    collect_runtime_state=collect_runtime_state,
                    shared_sparse_state=shared_sparse_state,
                )
            # 只在需要时收集状态
            if collect_runtime_state:
                new_states.append(new_layer_state)

            # MTP: 采样目标层的隐藏状态
            if target_layer_hidden_states is not None and layer_index in self.config.dspark_target_layer_ids:
                target_hidden_states = (
                    hidden_states.mean(dim=2)
                    if self.config.mhc_enabled
                    else hidden_states
                )
                target_layer_hidden_states.append(target_hidden_states.detach())

            # 输出所有隐藏状态（如果需要）
            if all_hidden_states is not None:
                all_hidden_states.append(
                    hidden_states.mean(dim=2)
                    if self.config.mhc_enabled
                    else hidden_states
                )

        final_norm_device = next(self.final_norm.parameters()).device
        if hidden_states.device != final_norm_device:
            hidden_states = hidden_states.to(device=final_norm_device)
        if self.config.mhc_enabled:
            hidden_states = hidden_states.mean(dim=2)
        normalized_states = self.final_norm(hidden_states)
        lm_head_device = self.lm_head.weight.device
        if normalized_states.device != lm_head_device:
            normalized_states = normalized_states.to(device=lm_head_device)
        target_channel_ids = target_channel_ids.to(device=lm_head_device, dtype=torch.long)
        normalized_states = normalized_states + self.thinking_channel_embedding(target_channel_ids)
        result = {'layer_states': tuple(new_states) if new_states is not None else None}
        if all_hidden_states is not None:
            result['hidden_states'] = tuple(all_hidden_states)
        if loss_chunk_tokens is not None:
            from lpt_training.losses import compute_training_losses

            result['loss_dict'] = compute_training_losses(
                self.lm_head, normalized_states, labels, chunk_tokens=loss_chunk_tokens,
                markov_head=self.markov_head,
                confidence_head=self.confidence_head,
                target_layer_hidden_states=target_layer_hidden_states or (),
                n_mtp_layers=self.config.dspark_n_mtp_layers,
                compute_draft=use_auxiliary_heads and compute_draft,
                compute_confidence=use_auxiliary_heads and compute_confidence,
            )
            return result

        logits = self.lm_head(normalized_states)

        # MTP: 计算 draft loss 和 confidence loss（训练时）
        loss_dict = {}
        if target_layer_hidden_states:
            from lpt_training.mtp_loss import compute_draft_loss, compute_confidence_loss

            # 1. Draft loss
            draft_logits_list = self.markov_head(target_layer_hidden_states)
            draft_loss = compute_draft_loss(
                draft_logits_list,
                labels,
                loss_mask=labels.ne(-100),
                n_mtp_layers=self.config.dspark_n_mtp_layers,
            )
            loss_dict['draft_loss'] = draft_loss

            # 2. Confidence loss（使用最后一层的 draft）
            confidence = self.confidence_head(normalized_states)
            confidence_loss = compute_confidence_loss(
                confidence,
                draft_logits_list[-1],
                labels,
                loss_mask=labels.ne(-100),
                future_step=1,
            )
            loss_dict['confidence_loss'] = confidence_loss

        # 构建返回结果
        result['logits'] = logits
        if loss_dict:
            result['loss_dict'] = loss_dict

        return result

    def prefill(
        self,
        input_ids,
        position_ids=None,
        attention_mask=None,
        segment_ids=None,
        thinking_mode_ids=None,
        target_channel_ids=None,
        memory_boundary_metadata=None,
        session_event=None,
        rope_cache_scope="inference",
        request_id=DEFAULT_REQUEST_ID,
        output_hidden_states=False,
    ):
        """计算已校验请求的 prefill，并保存各层状态。外部请求通过 lpt_inference.prefill 进入。"""
        request_id = str(request_id)
        result = self.forward(
            input_ids,
            output_hidden_states=output_hidden_states,
            position_ids=position_ids,
            attention_mask=attention_mask,
            segment_ids=segment_ids,
            thinking_mode_ids=thinking_mode_ids,
            target_channel_ids=target_channel_ids,
            memory_boundary_metadata=memory_boundary_metadata,
            session_event=session_event,
            layer_states=None,
            rope_cache_scope=rope_cache_scope,
            request_id=request_id,
        )
        logits = result['logits']
        layer_states = result['layer_states']
        self.retnet_state_pool._store_layer_states(
            request_id,
            layer_states,
            phase="prefill",
        )
        self.xlstm_memory_state_pool._store_layer_states(
            request_id,
            layer_states,
            phase="prefill",
        )
        if output_hidden_states:
            return logits, layer_states, result["hidden_states"]
        return logits, layer_states

    def decode(
        self,
        input_ids,
        position_ids=None,
        attention_mask=None,
        segment_ids=None,
        thinking_mode_ids=None,
        target_channel_ids=None,
        memory_boundary_metadata=None,
        session_event=None,
        layer_states=None,
        rope_cache_scope="inference",
        request_id=DEFAULT_REQUEST_ID,
        output_hidden_states=False,
    ):
        """续接已校验请求的状态。外部传入的历史状态通过 lpt_inference.decode 进入。"""
        request_id = str(request_id)
        pooled_layer_states = self.retnet_state_pool._bind_layer_states(
            request_id,
            layer_states=layer_states,
        )
        pooled_layer_states = self.xlstm_memory_state_pool._bind_layer_states(
            request_id,
            layer_states=pooled_layer_states,
        )
        length = input_ids.size(1)
        ends = self._decode_chunk_ends(
            input_ids, pooled_layer_states, position_ids, rope_cache_scope,
            attention_mask=attention_mask, segment_ids=segment_ids, memory_boundary_metadata=memory_boundary_metadata,
            session_event=session_event,
        )
        outputs = []
        hidden_chunks = []
        new_layer_states = pooled_layer_states
        start = 0
        for end in ends:
            # mask/段号覆盖可见键；输入、位置和控制信号只覆盖当前查询。
            result = self.forward(
                input_ids[:, start:end],
                output_hidden_states=output_hidden_states,
                position_ids=None if position_ids is None else position_ids[:, start:end],
                attention_mask=None if attention_mask is None else attention_mask[:, :attention_mask.size(1) - length + end],
                segment_ids=None if segment_ids is None else segment_ids[:, :segment_ids.size(1) - length + end],
                thinking_mode_ids=None if thinking_mode_ids is None else thinking_mode_ids[:, start:end],
                target_channel_ids=None if target_channel_ids is None else target_channel_ids[:, start:end],
                memory_boundary_metadata=memory_boundary_metadata if start == 0 else None,
                session_event=session_event if start == 0 else None,
                layer_states=new_layer_states,
                rope_cache_scope=rope_cache_scope,
                request_id=request_id,
            )
            outputs.append(result["logits"])
            new_layer_states = result["layer_states"]
            if output_hidden_states:
                hidden_chunks.append(result["hidden_states"])
            start = end
        logits = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1)
        self.retnet_state_pool._store_layer_states(
            request_id,
            new_layer_states,
            phase="decode",
        )
        self.xlstm_memory_state_pool._store_layer_states(
            request_id,
            new_layer_states,
            phase="decode",
        )
        if output_hidden_states:
            hidden = hidden_chunks[0] if len(hidden_chunks) == 1 else tuple(
                torch.cat(parts, dim=1) for parts in zip(*hidden_chunks, strict=True)
            )
            return logits, new_layer_states, hidden
        return logits, new_layer_states

    def _decode_chunk_ends(self, input_ids, states, position_ids, rope_cache_scope, *,
                           attention_mask=None, segment_ids=None, memory_boundary_metadata=None, session_event=None):
        """按递归状态更新、旋转频率和页编码的边界划分已有前缀的续写。"""
        length = input_ids.size(1)
        if length == 1:
            return (length,)
        history = _attention_history_length(states)
        if not history:
            return (length,)
        if self.paged_kv_cache.quant_enabled:
            # 下一个查询读取的是上一步写入并反量化的 KV，块内原始浮点 KV 不等价。
            return range(1, length + 1)

        ends = self._recurrent_chunk_ends(
            input_ids, states, attention_mask, segment_ids, memory_boundary_metadata, session_event
        )
        if len(ends) == length:
            return range(1, length + 1)
        rope = self.get_rope_cache(rope_cache_scope)
        boundary = rope.original_max_len
        if position_ids is None and rope.embedding_mode == "mixed" and rope.mixed_original_window >= boundary:
            # mixed 在阈值内的每个物理位置仍取原频率，整块切到 mixed 表也不会改变早期查询。
            return sorted(ends)
        dynamic = rope.embedding_mode == "dynamic"
        if position_ids is None:
            short = min(max(boundary - history, 0), length)
            if short:
                ends.add(short)
            if dynamic:
                ends.update(range(short + 1, length))
        else:
            # 显式位置可因行、packing 或调用方指定而不同；逐步参考使用每列最大位置。
            positions = position_ids.amax(dim=0).tolist()
            for i in range(1, length):
                before, after = positions[i - 1], positions[i]
                if (before < boundary) != (after < boundary) or (dynamic and after >= boundary and before != after):
                    ends.add(i)

        # Indexer 的新增 K 按压缩组首位置旋转，阈值可能位于组内。
        # 当索引 K 的频率跨界时单独切分，即使主 Q/K 都处于同一长窗。
        if self.config.sparse_attention_enabled:
            ratio = self.config.sparse_compress_ratio
            first_long_group = ((boundary + ratio - 1) // ratio) * ratio
            cut = first_long_group - history
            if 0 < cut < length:
                ends.add(cut)
            if dynamic and position_ids is not None:
                # 显式查询位置和压缩组的物理位置允许独立增长。
                next_group_end = max(cut + ratio, ratio - history % ratio)
                ends.update(range(next_group_end, length, ratio))
        return sorted(ends)

    def _recurrent_chunk_ends(self, input_ids, states, attention_mask, segment_ids, boundary_metadata, session_event):
        """标出下一位置必须读取刚更新的递归状态的分块边界。"""
        length = input_ids.size(1)
        ends = {length}
        slots = [s.retnet_assist.state_slot for s in states if s is not None and s.retnet_assist is not None]
        if len(set(slots)) < len(slots):
            # 共享槽以下一 token 开始前最后一层的摘要为准。
            return range(1, length + 1)

        memories = [s.xlstm_memory for s in states if s is not None and s.xlstm_memory is not None]
        if not memories:
            return ends
        window = self.config.xlstm_memory_state_window_size
        interval = self.config.xlstm_memory_state_decay_interval
        for memory in memories:
            # 最长的行也不会触发截窗或衰减时，分段扫描可直接处理整块。
            if (window is None or memory.token_count + length <= window) and memory.token_count + length < interval:
                continue
            valid, _, resets = _memory_visibility(input_ids, attention_mask, segment_ids, memory)
            boundary_ids = self.config.xlstm_memory_boundary_token_ids
            if boundary_ids and "special_token" in self.config.xlstm_memory_reset_trigger_mode:
                special = valid & torch.isin(input_ids, input_ids.new_tensor(boundary_ids))
                resets = special if resets is None else resets | special
            if boundary_metadata is not None or session_event is not None:
                # 显式事件只传给首个子块。
                ends.add(1)
                if length > 1:
                    return range(1, length + 1)

            count = _row_counter(memory, "row_token_counts", input_ids, memory.token_count)
            history = _row_counter(memory, "row_history_counts", input_ids, memory.token_count)
            last_decay = _row_counter(memory, "row_last_decay", input_ids, memory.last_decay_token_count)
            active = valid.long().cumsum(dim=1)
            age = active + (count - last_decay)[:, None]
            accumulated = active + history[:, None]
            if resets is not None:
                # 边界 token 是新段的第一个有效 token。
                offset = torch.where(resets, active - 1, -1).cummax(dim=1).values
                age = torch.where(offset >= 0, active - offset, age)
                accumulated = torch.where(offset >= 0, active - offset, accumulated)
            split = valid & age.remainder(interval).eq(0)
            if window is not None:
                split |= accumulated.gt(window)
            ends.update((split.any(dim=0).nonzero().flatten() + 1).tolist())
        return ends
