"""独立推理加载入口，不导入训练循环或阶段 recipe。"""

from pathlib import Path

import torch

from lpt_config import InferenceGlobalConfig, InferenceOptimizationConfig, PAGED_KV_CACHE_BACKEND
from lpt_model import load_lpt_v2_checkpoint
from lpt_model.quantized_linear import QuantizedLinear, replace_linear_with_quantized
from lpt_runtime.sspu import enable_sspu


def configure_inference_model(model, inference_config=None):
    """在推理入口应用推理优化配置。"""
    config = inference_config or InferenceOptimizationConfig()
    if not isinstance(config, InferenceOptimizationConfig):
        raise TypeError("inference_config 必须是 InferenceOptimizationConfig。")

    model_config = getattr(model, "config", None)
    if config.dspark_block_size > 1 and model_config is not None:
        target_layers = tuple(getattr(model_config, "dspark_target_layer_ids", ()))
        mtp_layers = int(getattr(model_config, "dspark_n_mtp_layers", 1))
        if mtp_layers > len(target_layers):
            raise ValueError("dspark_n_mtp_layers 超过可用 draft head 数量，无法启用 block speculative decode。")

    # 这些策略由模型的运行时对象读取，必须在模型加载完成后保存快照。
    # Paged KV 量化配置在页池创建前写入，避免 decode 过程中切换数据格式。
    if config.kv_cache_quant_enabled:
        if getattr(model_config, "cache_backend", None) != PAGED_KV_CACHE_BACKEND:
            raise ValueError("FP4 KV 量化要求 cache_backend=paged_kv。")
        cache = getattr(model, "paged_kv_cache", None)
        if cache is None:
            raise ValueError("启用 KV 量化时模型必须提供 Paged KV 页池。")
        cache.configure_quantization(
            enabled=True,
            dtype=config.kv_cache_quant_dtype,
            group_size=config.kv_cache_quant_group_size,
        )

    if config.weight_quant_enabled:
        # 严格加载已恢复文件中的 FP8 模块；转换器只处理剩余浮点权重。
        replace_linear_with_quantized(
            model,
            quant_mode=config.weight_quant_mode,
            per_channel=config.weight_quant_per_channel,
        )

    # 权重可能来自转换或 checkpoint。进入推理前检查一次，避免每个线性层每步回读设备标志。
    for name, module in model.named_modules():
        if isinstance(module, QuantizedLinear) and not module._weight_initialized.item():
            raise ValueError(f"量化线性层 {name} 的权重尚未初始化。")

    # 最后包装已转换的 Attention，使各段共用同一套量化参数。
    if config.sspu_enabled:
        enable_sspu(
            model,
            segment_size=config.sspu_segment_size,
            cross_segment_comm=config.sspu_cross_segment_comm,
        )

    model.inference_optimization_config = config
    model.inference_rope_cache_max_sequence_length = config.rope_cache_max_sequence_length
    model.gradient_checkpointing = False
    model.eval()
    return model


def load_model_for_inference(checkpoint_path, *, inference_config=None, device="auto", dtype="auto"):
    """仅凭 v2 checkpoint 和推理配置加载模型，无需训练参数或训练产物目录约定。"""
    target_device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if str(device) == "auto" else torch.device(device)
    dtypes = {"fp32": torch.float32, "float32": torch.float32,
              "fp16": torch.float16, "float16": torch.float16,
              "bf16": torch.bfloat16, "bfloat16": torch.bfloat16}
    if str(dtype) == "auto":
        target_dtype = InferenceGlobalConfig.parameter_dtype if target_device.type == "cuda" else torch.float32
    elif isinstance(dtype, torch.dtype):
        target_dtype = dtype
    else:
        if str(dtype) not in dtypes:
            raise ValueError(f"不支持的推理 dtype: {dtype}")
        target_dtype = dtypes[str(dtype)]
    config = inference_config or InferenceOptimizationConfig()
    loaded = load_lpt_v2_checkpoint(
        Path(checkpoint_path),
        map_location="cpu",
        strict=True,
        parameter_dtype=target_dtype,
    )
    model = configure_inference_model(loaded.model, config)
    return model.to(device=target_device, dtype=target_dtype)
