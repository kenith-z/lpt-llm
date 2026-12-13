"""LPT v2 Dense SwiGLU 参数统计。"""

from __future__ import annotations

from dataclasses import dataclass

from lpt_config import (
    ModelConfig,
    PARAMETER_COUNT_POLICY_DENSE,
    is_retnet_assist_enabled_for_layer,
    count_xlstm_memory_enabled_layers,
)


FP32_BYTES = 4


@dataclass(frozen=True)
class DenseParameterReport:
    """按物理参数和启用模块分别汇总稠密模型。"""

    total_physical_params: int
    active_params_per_token: int
    shared_params: int
    ffn_params: int
    adapter_params: int
    state_runtime_bytes: int
    module_breakdown: dict[str, int]
    active_module_breakdown: dict[str, int]
    model_size_preset: str
    parameter_count_policy: str = PARAMETER_COUNT_POLICY_DENSE

    def to_dict(self):
        """导出可写入 JSON/Markdown 报告的参数统计。"""
        return {
            "parameter_count_policy": self.parameter_count_policy,
            "model_size_preset": self.model_size_preset,
            "total_physical_params": self.total_physical_params,
            "active_params_per_token": self.active_params_per_token,
            "shared_params": self.shared_params,
            "ffn_params": self.ffn_params,
            "adapter_params": self.adapter_params,
            "state_runtime_bytes": self.state_runtime_bytes,
            "module_breakdown": dict(self.module_breakdown),
            "active_module_breakdown": dict(self.active_module_breakdown),
        }


def _enabled_retnet_layer_indices(config):
    """返回实际启用 RetNetAssist 的层号。"""
    return tuple(
        layer_index
        for layer_index in range(int(config.num_layers))
        if is_retnet_assist_enabled_for_layer(config, layer_index)
    )


def _retnet_group_ids(config, layer_indices):
    """把启用层号映射成 RetNet group id 集合。"""
    group_size = int(config.retnet_sharing_group_size)
    return tuple(sorted({int(layer_index) // group_size for layer_index in layer_indices}))


def _count_retnet_parameter_groups(config):
    """同时统计 RetNet 参数组数量和状态槽数量。"""
    enabled_layers = _enabled_retnet_layer_indices(config)
    enabled_layer_count = len(enabled_layers)
    if enabled_layer_count == 0:
        return 0, 0
    if config.retnet_parameter_sharing == "global":
        parameter_groups = 1
    elif config.retnet_parameter_sharing == "group":
        parameter_groups = len(_retnet_group_ids(config, enabled_layers))
    else:
        parameter_groups = enabled_layer_count
    if config.retnet_state_sharing == "group":
        state_slots = len(_retnet_group_ids(config, enabled_layers))
    else:
        state_slots = enabled_layer_count
    return parameter_groups, state_slots


def _count_mla_parameters(config):
    """统计 MLA 主干和各源层独有的压缩、索引参数。"""
    hidden_size = config.hidden_size
    head_dim = config.head_dim
    # Q 有两级投影，KV 只投影一个共享头。两个 LayerNorm 都含权重和偏置。
    query = 2 * hidden_size * config.q_lora_rank + 2 * config.q_lora_rank
    shared_kv = hidden_size * head_dim + 2 * head_dim
    # wo_a 按组切分输入，wo_b 再合并所有组的低秩输出。
    output = hidden_size * config.o_lora_rank * (1 + config.o_groups)
    sink = config.num_heads
    attention = config.num_layers * (query + shared_kv + output + sink)
    if not config.sparse_attention_enabled:
        return attention

    # 压缩比为 1 时只投影 KV，无需池化门控。压缩器和索引器分别持有 RMSNorm。
    projections = 1 if config.sparse_compress_ratio == 1 else 2
    compressor = projections * hidden_size * head_dim + head_dim
    indexer = (
        config.q_lora_rank * config.sparse_index_n_heads * config.sparse_index_head_dim
        + hidden_size * config.sparse_index_n_heads
        + head_dim * config.sparse_index_head_dim
        + config.sparse_index_head_dim
    )
    return (
        attention
        + len(set(config.sparse_kv_source_layers)) * compressor
        + len(set(config.sparse_index_source_layers)) * indexer
    )


def estimate_parameter_counts(
    config,
    *,
    vocabulary_size=None,
    state_dtype_bytes=FP32_BYTES,
):
    """统计绑定词嵌入、所有前馈层、辅助模块和预测头，默认使用配置中的完整词表。"""
    model_config = config if isinstance(config, ModelConfig) else ModelConfig.from_dict(config)
    hidden_size = int(model_config.hidden_size)
    num_layers = int(model_config.num_layers)
    vocabulary_size = model_config.vocab_size if vocabulary_size is None else int(vocabulary_size)
    state_dtype_bytes = int(state_dtype_bytes)

    embedding_params = vocabulary_size * hidden_size
    thinking_params = (model_config.thinking_mode_count + model_config.thinking_channel_count) * hidden_size
    mtp_params = 0
    if model_config.dspark_mtp_enabled:
        # 每个目标层有一个独立的低秩词表投影，置信度头只有一份。
        draft = model_config.dspark_markov_rank * (hidden_size + vocabulary_size)
        mtp_params = len(model_config.dspark_target_layer_ids) * draft + hidden_size
    attention_params = _count_mla_parameters(model_config)
    dense_norm_params = (2 * num_layers + 1) * hidden_size

    retnet_parameter_groups, retnet_state_slots = _count_retnet_parameter_groups(model_config)
    # RetNet 的参数共享和状态共享可能不同：参数组决定物理参数，state_slots 决定运行态字节。
    retnet_core_params_per_group = (
        hidden_size * int(model_config.retnet_state_dim)
        + int(model_config.retnet_state_dim) * int(model_config.retnet_state_dim)
    )
    retnet_adapter_params_per_group = (
        int(model_config.retnet_state_dim) * int(model_config.retnet_adapter_rank)
        + model_config.retnet_adapter_rank * model_config.num_heads * model_config.qk_rope_head_dim
        + 1  # 冻结的 alpha 也占用一个物理参数。
    )
    retnet_context_adapter_params_per_group = 0
    if model_config.retnet_context_adapter_enabled:
        retnet_context_adapter_params_per_group = (
            int(model_config.retnet_state_dim) * int(model_config.retnet_adapter_rank)
            + int(model_config.retnet_adapter_rank) * hidden_size
            + 1
        )
    retnet_core_params = retnet_parameter_groups * retnet_core_params_per_group
    retnet_adapter_params = retnet_parameter_groups * retnet_adapter_params_per_group
    retnet_context_adapter_params = retnet_parameter_groups * retnet_context_adapter_params_per_group

    # gate、up、down 三个无偏线性投影在所有 token 上共享。
    ffn_params = 3 * num_layers * hidden_size * model_config.intermediate_size
    xlstm_enabled_layers = count_xlstm_memory_enabled_layers(model_config)
    xlstm_core_params_per_layer = (
        hidden_size * int(model_config.xlstm_memory_state_dim)
        + int(model_config.xlstm_memory_state_dim) * int(model_config.xlstm_memory_state_dim)
    )
    xlstm_adapter_params_per_layer = (
        int(model_config.xlstm_memory_state_dim) * int(model_config.xlstm_memory_adapter_rank)
        + int(model_config.xlstm_memory_adapter_rank) * hidden_size
        + 1
    )
    # 每层都会实例化记忆模块，开关和层策略只影响实际执行及运行态。
    xlstm_core_params = num_layers * xlstm_core_params_per_layer
    xlstm_adapter_params = num_layers * xlstm_adapter_params_per_layer

    # mHC 路由参数按每个物理 block 独立持有，属于模型本体的共享参数。
    # 每个 Attention/FFN 各有一组投影、偏置和三个 scale 参数。
    mhc_params_per_layer = 0
    if model_config.mhc_enabled:
        mhc_mult = int(model_config.mhc_mult)
        mhc_mix_size = (2 + mhc_mult) * mhc_mult
        mhc_projection_params = mhc_mix_size * (mhc_mult * hidden_size)
        mhc_scalar_params = mhc_mix_size + 3
        mhc_params_per_layer = 2 * (mhc_projection_params + mhc_scalar_params)
    mhc_params = num_layers * mhc_params_per_layer

    state_runtime_bytes = (
        retnet_state_slots * int(model_config.retnet_state_dim) * state_dtype_bytes
        + xlstm_enabled_layers * int(model_config.xlstm_memory_state_dim) * state_dtype_bytes
    )

    module_breakdown = {
        "token_embedding_tied_lm_head": embedding_params,
        "thinking_embeddings": thinking_params,
        "dspark_mtp": mtp_params,
        "attention": attention_params,
        "dense_norms": dense_norm_params,
        "retnet_assist_core": retnet_core_params,
        "retnet_q_adapter": retnet_adapter_params,
        "retnet_context_adapter": retnet_context_adapter_params,
        "dense_swiglu": ffn_params,
        "xlstm_memory_core": xlstm_core_params,
        "xlstm_memory_adapter": xlstm_adapter_params,
        "mhc_hyperconnections": mhc_params,
    }
    active_module_breakdown = {
        **module_breakdown,
        "xlstm_memory_core": xlstm_enabled_layers * xlstm_core_params_per_layer,
        "xlstm_memory_adapter": xlstm_enabled_layers * xlstm_adapter_params_per_layer,
    }
    total = sum(module_breakdown.values())
    adapters = retnet_adapter_params + retnet_context_adapter_params + xlstm_adapter_params
    return DenseParameterReport(
        total_physical_params=total,
        active_params_per_token=sum(active_module_breakdown.values()),
        shared_params=total - ffn_params - adapters,
        ffn_params=ffn_params,
        adapter_params=adapters,
        state_runtime_bytes=state_runtime_bytes,
        module_breakdown=module_breakdown,
        active_module_breakdown=active_module_breakdown,
        model_size_preset=model_config.model_size_preset,
    )
