"""LPT v2 工作流模型、设备和 checkpoint 装配。"""

from __future__ import annotations

from pathlib import Path

import torch

from lpt_config import (
    GlobalConfig,
    build_lpt_v2_profile_config,
    build_longrope2_uniform_factors,
    load_longrope2_factors_file,
)
from lpt_model import LPTV2, load_lpt_v2_checkpoint
from lpt_runtime import (
    apply_inference_execution_plan,
    describe_execution_plan,
    resolve_execution_plan,
)
from lpt_runtime.files import is_torch_save_file_readable
from .options import build_longrope2_options_from_args

def resolve_torch_device(raw_device="auto"):
    """解析训练/推理 device。"""
    device_text = str(raw_device)
    if device_text == "auto":
        device_text = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device_text)


def resolve_torch_dtype(raw_dtype="auto", *, device=None):
    """解析 dtype。"""
    dtype_text = str(raw_dtype)
    device = device or resolve_torch_device("auto")
    if dtype_text == "auto":
        return torch.bfloat16 if device.type == "cuda" else torch.float32
    if dtype_text in {"fp32", "float32"}:
        return torch.float32
    if dtype_text in {"fp16", "float16"}:
        return torch.float16
    if dtype_text in {"bf16", "bfloat16"}:
        return torch.bfloat16
    raise ValueError(f"不支持的 dtype: {raw_dtype}")


def apply_longrope2_runtime_overrides(options):
    """应用运行时 LongRoPE2 长度覆盖。"""
    if options.train_max_sequence_length is not None:
        # train_max_sequence_length 同时影响数据截断和默认训练 RoPE cache 上限。
        GlobalConfig.train_max_sequence_length = int(options.train_max_sequence_length)
        if options.train_rope_cache_max_sequence_length is None:
            GlobalConfig.train_rope_cache_max_sequence_length = int(options.train_max_sequence_length)
    if options.train_rope_cache_max_sequence_length is not None:
        GlobalConfig.train_rope_cache_max_sequence_length = int(options.train_rope_cache_max_sequence_length)


def apply_longrope2_model_config_overrides(config, options):
    """基于 CLI 覆盖派生 ModelConfig。"""
    overrides = {}
    if options.original_window is not None:
        overrides["original_max_len"] = int(options.original_window)
    if options.target_window is not None:
        overrides["longrope2_target_length"] = int(options.target_window)
    if options.long_factors_path is not None:
        overrides["longrope2_long_factors"] = load_longrope2_factors_file(options.long_factors_path)
    elif options.target_window is not None and options.target_window > config.original_max_len:
        # 未显式提供 factors 时，用 deterministic uniform factors bootstrap，避免隐式空配置。
        overrides["longrope2_long_factors"] = build_longrope2_uniform_factors(
            config,
            int(options.target_window),
        )
        overrides["longrope2_factor_max_sequence_length"] = int(options.target_window)
    if options.train_embedding_mode is not None:
        overrides["longrope2_train_embedding_mode"] = str(options.train_embedding_mode)
    if options.inference_embedding_mode is not None:
        overrides["longrope2_inference_embedding_mode"] = str(options.inference_embedding_mode)
    if options.mixed_original_window is not None:
        overrides["longrope2_mixed_original_window"] = int(options.mixed_original_window)
    return config.with_overrides(**overrides) if overrides else config


def build_workflow_model_config(args):
    """根据 profile/preset/LongRoPE2 CLI 构建 v2 ModelConfig。"""
    config = build_lpt_v2_profile_config(args.profile, preset=args.preset)
    options = build_longrope2_options_from_args(args)
    return apply_longrope2_model_config_overrides(config, options)


def instantiate_model(vocabulary_size, config, *, device="auto", dtype="auto"):
    """实例化并移动 LPTV2。"""
    torch_device = resolve_torch_device(device)
    torch_dtype = resolve_torch_dtype(dtype, device=torch_device)
    GlobalConfig.parameter_dtype = torch_dtype
    GlobalConfig.device = torch_device
    model = LPTV2(vocabulary_size, config, parameter_dtype=torch_dtype)
    model.to(device=torch_device, dtype=torch_dtype)
    return model


def load_checkpoint_model(checkpoint_path, *, device="auto", dtype="auto", strict=True):
    """加载 LPT v2 checkpoint 并放置到目标设备。"""
    torch_device = resolve_torch_device(device)
    torch_dtype = resolve_torch_dtype(dtype, device=torch_device)
    loaded = load_lpt_v2_checkpoint(checkpoint_path, map_location="cpu", strict=strict, parameter_dtype=torch_dtype)
    model = loaded.model
    model.to(device=torch_device, dtype=torch_dtype)
    GlobalConfig.device = torch_device
    GlobalConfig.parameter_dtype = torch_dtype
    return model


def resolve_checkpoint_file(checkpoint_root):
    """把目录或文件规范化为 model checkpoint 文件路径。"""
    path = Path(checkpoint_root)
    if path.is_file():
        return path
    return path / "model.pt"


def find_existing_model_checkpoint(*candidates):
    """返回第一个存在的模型 checkpoint 文件。"""
    from lpt_training import resolve_latest_training_checkpoint

    for candidate in candidates:
        if candidate is None:
            continue
        candidate_path = Path(candidate)
        if not candidate_path.suffix:
            checkpoint_root = resolve_latest_training_checkpoint(candidate_path, lora_mode=False)
            path = None if checkpoint_root is None else checkpoint_root / "model.pt"
        else:
            path = resolve_checkpoint_file(candidate_path)
        if path is not None and path.exists() and is_torch_save_file_readable(path):
            # 只返回可被 torch zip 目录轻量读取的文件，减少半写入产物被误用的概率。
            return path
    return None


def load_state_dict_weights(model, weight_path):
    """加载 plain state_dict 推理权重。"""
    state_dict = torch.load(Path(weight_path), map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)


def apply_execution_plan_for_inference(model, execution_config=None):
    """解析并应用推理执行计划。"""
    execution_plan = resolve_execution_plan(
        execution_config,
        num_layers=model.config.num_layers,
    )
    if execution_config is None or execution_config.print_device_map:
        print(describe_execution_plan(execution_plan))
    return apply_inference_execution_plan(model, execution_plan)
