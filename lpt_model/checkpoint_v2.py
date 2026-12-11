"""LPT v2 checkpoint schema 与严格加载器。

模型结构取自 model_config，权重取自 model_state_dict。运行时摘要仅用于观察，
量化线性层依据实际保存的权重和缩放张量恢复。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from lpt_config import (
    LPT_V2_ARCHITECTURE_VERSION,
    MODEL_CONFIG_SCHEMA_VERSION,
    build_model_config_from_checkpoint,
    count_retnet_assist_enabled_layers,
    count_xlstm_memory_enabled_layers,
)
from lpt_runtime.files import atomic_torch_save
from lpt_runtime.sspu import SSPUAttention

from .model_v2 import LPTV2


LPT_V2_CHECKPOINT_FORMAT = "lpt_v2_checkpoint"
LPT_V2_CHECKPOINT_SCHEMA_VERSION = 2


@dataclass(frozen=True)
class LoadedLPTV2Checkpoint:
    """严格加载后的 LPT v2 checkpoint。"""

    model: LPTV2
    checkpoint: dict[str, Any]
    missing_keys: tuple[str, ...]
    unexpected_keys: tuple[str, ...]


def _layer_backend_decisions(model):
    """收集每层 Attention 后端选择结果，便于报告和 checkpoint 审计。"""
    decisions = []
    for layer_index, layer in enumerate(model.layers):
        mixer = layer.attention_mixer
        if isinstance(mixer, SSPUAttention):
            mixer = mixer.attention
        decision = mixer.backend_decision.to_log_dict()
        decision["layer_index"] = layer_index
        decisions.append(decision)
    return decisions


def _state_schema_metadata(config):
    """生成 LayerStateV2 相关 schema 元数据。"""
    return {
        "layer_state_schema": "LayerStateV2",
        "attention_state": {
            "state_type": "attention_layer_state_v2",
            "cache_backend": config.cache_backend,
            "kv_cache_scope": config.kv_cache_scope,
            "page_block_size": config.page_block_size,
        },
        "thinking_control": {
            "schema_version": int(config.thinking_control_schema_version),
            "enabled": bool(config.thinking_control_enabled),
            "mode_count": int(config.thinking_mode_count),
            "channel_count": int(config.thinking_channel_count),
            "control_source": "structured_tensor",
        },
        "retnet_assist_state": {
            "state_type": "retnet_assist_state",
            "state_dim": config.retnet_state_dim,
            "enabled_layer_count": count_retnet_assist_enabled_layers(config),
            "layers": config.retnet_assist_layers,
            "selected_layers": list(config.retnet_assist_selected_layers),
            "parameter_sharing": config.retnet_parameter_sharing,
            "state_sharing": config.retnet_state_sharing,
            "sharing_group_size": int(config.retnet_sharing_group_size),
            "lifecycle": config.retnet_state_lifecycle,
            "assist_mode": config.retnet_assist_mode,
            "adapter_rank": int(config.retnet_adapter_rank),
            "context_adapter_enabled": bool(config.retnet_context_adapter_enabled),
            "context_adapter_alpha": float(config.retnet_context_adapter_alpha),
        },
        "moe_state": {
            "state_type": "moe_layer_state",
            "num_experts": config.moe_num_experts,
            "top_k": config.moe_top_k,
            "router_dtype": config.moe_router_dtype,
            "expert_weight_layout": config.moe_expert_weight_layout,
        },
        "xlstm_memory_state": {
            "state_type": "xlstm_memory_state",
            "enabled": config.xlstm_memory_enabled,
            "layers": config.xlstm_memory_layers,
            "selected_layers": list(config.xlstm_memory_selected_layers),
            "enabled_layer_count": count_xlstm_memory_enabled_layers(config),
            "granularity": config.xlstm_memory_granularity,
            "state_dim": config.xlstm_memory_state_dim,
            "lifecycle": config.xlstm_memory_state_lifecycle,
            "state_policy": config.xlstm_memory_state_policy,
            "decay_interval": config.xlstm_memory_state_decay_interval,
            "decay_factor": config.xlstm_memory_state_decay_factor,
            "reset_trigger_mode": list(config.xlstm_memory_reset_trigger_mode),
            "reset_boundary_policy": list(config.xlstm_memory_reset_boundary_policy),
        },
    }


def build_lpt_v2_checkpoint_payload(model, *, extra_metadata=None):
    """构造 LPT v2 checkpoint 载荷。"""
    config = model.config

    runtime_metadata = {
        "attention_backend": {
            "policy": config.attention_backend_policy,
            "priority": list(config.attention_backend_priority),
            "decisions": _layer_backend_decisions(model),
        },
        "cache_backend": {
            "name": config.cache_backend,
            "kv_cache_scope": config.kv_cache_scope,
            "paged_kv": model.paged_kv_cache.runtime_metadata(),
        },
        "state_schema": _state_schema_metadata(config),
        "retnet_state_pool": model.retnet_state_pool.to_runtime_metadata(),
        "xlstm_memory_state_pool": model.xlstm_memory_state_pool.to_runtime_metadata(),
    }
    # SSPU 是推理时包装器；checkpoint 始终使用裸模型的模块路径。
    wrapped_prefixes = tuple(
        name + ".attention." for name, module in model.named_modules(remove_duplicate=False)
        if isinstance(module, SSPUAttention)
    )

    def checkpoint_name(name):
        for prefix in wrapped_prefixes:
            if name.startswith(prefix):
                return prefix.removesuffix("attention.") + name[len(prefix):]
        return name

    quantized_modules = {
        checkpoint_name(name): {
            "type": module.__class__.__name__,
            "per_channel": bool(getattr(module, "per_channel", False)),
            "quant_mode": str(getattr(module, "quant_mode", "static")),
        }
        for name, module in model.named_modules()
        if module.__class__.__name__ == "QuantizedLinear"
    }
    quantized_experts = {
        checkpoint_name(name): {
            "type": module.__class__.__name__,
            "per_channel": bool(getattr(module, "per_channel", False)),
        }
        for name, module in model.named_modules()
        if module.__class__.__name__ == "QuantizedExpertWeight"
    }
    if quantized_modules:
        runtime_metadata["quantization"] = {
            "weight_quantized": True,
            "modules": quantized_modules,
        }
    if quantized_experts:
        runtime_metadata.setdefault("quantization", {"weight_quantized": True})
        runtime_metadata["quantization"]["experts"] = quantized_experts
    if extra_metadata:
        runtime_metadata["extra"] = dict(extra_metadata)

    state_dict = model.state_dict()
    if wrapped_prefixes:
        state_dict = {checkpoint_name(key): value for key, value in state_dict.items()}

    return {
        "checkpoint_format": LPT_V2_CHECKPOINT_FORMAT,
        "checkpoint_schema_version": LPT_V2_CHECKPOINT_SCHEMA_VERSION,
        "architecture_version": LPT_V2_ARCHITECTURE_VERSION,
        "model_config_schema_version": MODEL_CONFIG_SCHEMA_VERSION,
        "model_config": config.to_dict(),
        "runtime_metadata": runtime_metadata,
        "model_state_dict": state_dict,
    }


def validate_lpt_v2_checkpoint_payload(checkpoint):
    """读取恢复模型必需的配置和权重映射。"""
    if not isinstance(checkpoint.get("model_state_dict"), dict):
        raise ValueError("checkpoint 需要 model_state_dict 权重映射。")
    return build_model_config_from_checkpoint(checkpoint)


def save_lpt_v2_checkpoint(model, path, *, extra_metadata=None):
    """保存 LPT v2 checkpoint。"""
    target_path = Path(path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_lpt_v2_checkpoint_payload(model, extra_metadata=extra_metadata)
    atomic_torch_save(payload, target_path)
    return target_path


def load_lpt_v2_checkpoint(
    path,
    *,
    vocabulary_size=None,
    map_location="cpu",
    strict=True,
    parameter_dtype=None,
):
    """严格加载 LPT v2 checkpoint。"""
    checkpoint_path = Path(path)
    checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
    config = validate_lpt_v2_checkpoint_payload(checkpoint)
    state_dict = checkpoint["model_state_dict"]
    model_vocab_size = int(state_dict["token_embedding.weight"].shape[0]) if vocabulary_size is None else int(vocabulary_size)
    model = LPTV2(model_vocab_size, config, parameter_dtype=parameter_dtype)
    _restore_quantized_modules(model, state_dict, checkpoint.get("runtime_metadata", {}))
    incompatible = model.load_state_dict(state_dict, strict=bool(strict))
    missing_keys = tuple(incompatible.missing_keys)
    unexpected_keys = tuple(incompatible.unexpected_keys)
    return LoadedLPTV2Checkpoint(
        model=model,
        checkpoint=checkpoint,
        missing_keys=missing_keys,
        unexpected_keys=unexpected_keys,
    )


def _restore_quantized_modules(model, state_dict, runtime_metadata):
    """严格加载前只重建文件中实际保存为 FP8 的线性层，支持逐层不同的 scale 形状。"""
    from .quantized_linear import QuantizedExpertWeight, QuantizedLinear

    for key in state_dict:
        if not key.endswith(".weight_fp8"):
            continue
        name = key.removesuffix(".weight_fp8")
        if name.endswith((".expert_w1", ".expert_w2", ".expert_w3")):
            continue
        linear = model.get_submodule(name)
        if isinstance(linear, QuantizedLinear):
            # 同一个子模块可由多个 state_dict 路径引用。
            continue
        scale = state_dict[f"{name}.weight_scale"]
        description = runtime_metadata.get("quantization", {}).get("modules", {}).get(name, {})
        restored = QuantizedLinear(
            linear.in_features, linear.out_features, bias=linear.bias is not None,
            per_channel=scale.ndim == 1, quant_mode=description.get("quant_mode", "static"),
            device=linear.weight.device, dtype=linear.weight.dtype,
        )
        model.set_submodule(name, restored)

    # MoE 专家权重以独立三维参数保存，量化后对应一个带 buffer 的模块。
    # 先根据 state_dict 的实际布局重建，随后由严格加载恢复 FP8 和 scale。
    for key in state_dict:
        if not key.endswith(".weight_fp8"):
            continue
        name = key.removesuffix(".weight_fp8")
        if not name.endswith((".expert_w1", ".expert_w2", ".expert_w3")):
            continue
        parent_name, attribute_name = name.rsplit(".", 1)
        current = model.get_submodule(parent_name)
        if isinstance(getattr(current, attribute_name), QuantizedExpertWeight):
            continue
        scale = state_dict[f"{name}.weight_scale"]
        restored = QuantizedExpertWeight(
            state_dict[key], scale, per_channel=scale.ndim > 0,
        )
        # 原始模型字段仍登记在 _parameters 中，先解除登记才能挂载模块。
        current._parameters.pop(attribute_name, None)
        setattr(current, attribute_name, restored)
