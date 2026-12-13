"""LPT v2 工作流 CLI、recipe 和 LongRoPE2 选项。"""

from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from lpt_config import (
    BaseTrainingRecipeConfig,
    DEFAULT_MODEL_SIZE_PRESET,
    GenerationConfig,
    TrainingOptimizationConfig,
)
from lpt_config.constants import REASONING_EFFORT_LEVELS

DEFAULT_TRAINING_RECIPE = BaseTrainingRecipeConfig()

@dataclass(frozen=True)
class LongRoPE2WorkflowOptions:
    """工作流级 LongRoPE2 覆盖项。"""

    train_max_sequence_length: int | None = None
    train_rope_cache_max_sequence_length: int | None = None
    original_window: int | None = None
    target_window: int | None = None
    long_factors_path: Path | None = None
    train_embedding_mode: str | None = None
    inference_embedding_mode: str | None = None
    mixed_original_window: int | None = None
    window_lengths: tuple[int, ...] | None = None
    window_weights: tuple[float, ...] | None = None


def build_generation_config_from_args(
    args,
    *,
    default_thinking_mode=None,
    default_thinking_visibility=None,
):
    """从 CLI 生成 GenerationConfig。"""
    generation = GenerationConfig()
    return GenerationConfig(
        reasoning_effort=getattr(args, "reasoning_effort", generation.reasoning_effort),
        do_sample=not args.greedy,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        max_length=args.max_new_tokens,
        repetition_penalty=args.repetition_penalty,
        repetition_window_size=args.repetition_window_size,
        thinking_mode=args.thinking_mode or default_thinking_mode or generation.thinking_mode,
        thinking_visibility=(
            args.thinking_visibility
            or default_thinking_visibility
            or generation.thinking_visibility
        ),
        max_thinking_tokens=args.max_thinking_tokens,
        output_format=getattr(args, "output_format", generation.output_format),
        tool_choice=getattr(args, "tool_choice", generation.tool_choice),
    )


def add_generation_arguments(parser):
    """注册生成参数。"""
    generation = GenerationConfig()
    parser.add_argument("--max-new-tokens", type=int, default=generation.max_length, help="最多生成 token 数。")
    parser.add_argument("--temperature", type=float, default=generation.temperature, help="采样温度。")
    parser.add_argument("--top-k", type=int, default=generation.top_k, help="top-k 采样。")
    parser.add_argument("--top-p", type=float, default=generation.top_p, help="top-p 采样。")
    parser.add_argument("--greedy", action="store_true", help="使用贪心解码。")
    parser.add_argument("--repetition-penalty", type=float, default=generation.repetition_penalty, help="重复惩罚。")
    parser.add_argument("--repetition-window-size", type=int, default=generation.repetition_window_size, help="重复惩罚窗口。")
    parser.add_argument("--reasoning-effort", choices=REASONING_EFFORT_LEVELS, default=generation.reasoning_effort, help="推理强度，按档位设置思考模式、思考预算和采样参数（默认 %(default)s）。")
    parser.add_argument("--thinking-mode", choices=("off", "on", "auto"), default=None, help="原生 thinking 模式；不传时由入口按模型阶段决定。")
    parser.add_argument("--thinking-visibility", choices=("hidden", "visible"), default=None, help="是否返回/展示 thinking；不传时由入口按模型阶段决定。")
    parser.add_argument("--max-thinking-tokens", type=int, default=generation.max_thinking_tokens, help="thinking=on/auto 时最多生成的思考 token 数。")
    parser.add_argument("--output-format", choices=("text", "json", "tool_call"), default=generation.output_format, help="输出格式；json/tool_call 会启用结构化解析。")
    parser.add_argument("--tool-choice", choices=("none", "auto", "required"), default=generation.tool_choice, help="Function Call 策略；required 要求输出 tool_calls。")


def add_model_arguments(parser, recipe=None):
    """注册模型规格参数。"""
    recipe = recipe or DEFAULT_TRAINING_RECIPE
    parser.add_argument("--profile", default=recipe.profile, help="v2 运行 profile。")
    parser.add_argument("--preset", default=recipe.preset or DEFAULT_MODEL_SIZE_PRESET, help="v2 模型规格 preset。")
    parser.add_argument("--device", default=recipe.device, help="auto/cpu/cuda/cuda:0。")
    parser.add_argument("--dtype", default=recipe.dtype, help="auto/fp32/fp16/bf16。")


def add_training_arguments(parser, recipe=None):
    """注册通用训练参数。"""
    recipe = recipe or DEFAULT_TRAINING_RECIPE
    add_model_arguments(parser, recipe=recipe)
    parser.add_argument("--training-optimization-config", type=Path, default=None, help="训练优化配置 JSON；只接受训练参数。")
    parser.add_argument("--epochs", type=int, default=recipe.target_total_epochs, help="训练 epoch 数。")
    parser.add_argument("--target-total-epochs", dest="epochs", type=int, help="训练总 epoch 数，等价于 --epochs。")
    parser.add_argument("--max-steps", type=int, default=recipe.max_steps, help="最多训练 step 数；不传表示按 epochs 跑完整数据。")
    parser.add_argument("--learning-rate", type=float, default=recipe.learning_rate, help="AdamW 学习率。")
    parser.add_argument("--weight-decay", type=float, default=recipe.weight_decay, help="权重衰减。")
    parser.add_argument("--optimizer-type", choices=("adamw", "adamw8bit"), default=recipe.optimizer_type, help="优化器类型：adamw 或 adamw8bit（8bit 量化优化器状态）。")
    parser.add_argument("--gradient-checkpointing", action="store_true", default=recipe.gradient_checkpointing, help="启用梯度检查点以节省激活值显存。")
    parser.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing", action="store_false", help="关闭梯度检查点。")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=recipe.gradient_accumulation_steps, help="梯度累积步数。")
    parser.add_argument("--max-grad-norm", type=float, default=recipe.max_grad_norm, help="梯度裁剪阈值。")
    parser.add_argument("--lm-loss-chunk-tokens", type=int, default=recipe.lm_loss_chunk_tokens, help="每块最多投影多少个监督位置，适用于主词表头和辅助词表头。")
    parser.add_argument("--warmup-ratio", type=float, default=recipe.warmup_ratio, help="warmup 占计划训练 step 数的比例。")
    parser.add_argument("--log-interval", type=int, default=recipe.log_interval_steps, help="日志间隔。")
    parser.add_argument("--eval-interval", type=int, default=recipe.eval_interval_steps, help="验证间隔，0 表示关闭。")
    parser.add_argument("--eval-batch-size", type=int, default=recipe.eval_batch_size, help="验证 batch size，默认使用单样本验证批。")
    parser.add_argument("--eval-max-batches", type=int, default=recipe.eval_max_batches, help="每次验证最多 batch 数；不传表示完整验证集。")
    parser.add_argument("--save-interval", type=int, default=recipe.save_interval_steps, help="额外 step_N checkpoint 间隔，0 表示关闭。")
    parser.add_argument("--latest-save-interval", type=int, default=recipe.latest_save_interval_steps, help="覆盖 latest checkpoint 间隔，0 表示仅训练结束保存。")
    parser.add_argument("--key-checkpoints", type=_parse_int_tuple, default=recipe.key_checkpoints, help="必须额外保存的 step，逗号分隔。")
    parser.add_argument("--save-best-checkpoint", action="store_true", default=recipe.save_best_checkpoint, help="保存 loss 最低的一份完整 checkpoint。")
    parser.add_argument("--best-checkpoint-metric", choices=("loss", "eval_loss"), default=recipe.best_checkpoint_metric, help="best checkpoint 比较指标。")
    parser.add_argument("--best-checkpoint-min-delta", type=float, default=recipe.best_checkpoint_min_delta, help="刷新 best checkpoint 的最小改进幅度。")
    parser.add_argument("--seed", type=int, default=recipe.random_seed, help="随机种子。")
    parser.add_argument("--deterministic", dest="deterministic_algorithms", action="store_true", default=recipe.deterministic_algorithms, help="启用确定性算法。")
    parser.add_argument("--no-deterministic", dest="deterministic_algorithms", action="store_false", help="关闭确定性算法。")
    parser.add_argument("--no-sequence-packing", action="store_true", default=not recipe.sequence_packing_enabled, help="关闭 sequence packing。")
    parser.add_argument("--data-num-workers", type=int, default=recipe.data_num_workers, help="训练 batch 预处理进程数；0 表示在主进程同步执行。")
    parser.add_argument("--data-prefetch-factor", type=int, default=recipe.data_prefetch_factor, help="每个预处理进程提前准备的 batch 数。")
    parser.add_argument("--data-persistent-workers", dest="data_persistent_workers", action="store_true", default=recipe.data_persistent_workers, help="跨 epoch 复用预处理进程。")
    parser.add_argument("--no-data-persistent-workers", dest="data_persistent_workers", action="store_false", help="每轮结束后关闭预处理进程。")
    parser.add_argument("--data-pin-memory", dest="data_pin_memory", action="store_true", default=recipe.data_pin_memory, help="启用训练 batch 锁页内存。")
    parser.add_argument("--no-data-pin-memory", dest="data_pin_memory", action="store_false", help="关闭训练 batch 锁页内存。")
    parser.add_argument("--data-reader-num-workers", type=int, default=recipe.data_reader_num_workers, help="原始 JSONL 解析进程数；0 表示主进程同步读取。")
    parser.add_argument("--data-reader-chunk-bytes", type=int, default=recipe.data_reader_chunk_bytes, help="JSONL reader 每个字节 chunk 大小。")
    parser.add_argument("--data-length-bucket-window", type=int, default=recipe.data_length_bucket_window, help="长度排序窗口中的样本数；0 表示关闭。")
    parser.add_argument("--data-packing-strategy", choices=("sequential", "first_fit"), default=recipe.data_packing_strategy, help="sequence packing 装箱策略。")
    parser.add_argument("--token-cache-dir", type=Path, default=recipe.token_cache_dir, help="离线 token cache 目录；首次启动会并行构建，之后直接 mmap 复用。")
    parser.add_argument("--no-token-cache", dest="token_cache_enabled", action="store_false", default=recipe.token_cache_enabled, help="关闭离线 token cache，回退到 JSONL 流式读取。")
    parser.add_argument("--training-thinking-mode", dest="thinking_mode", choices=("off", "on", "auto"), default=recipe.thinking_mode, help="训练时的原生 thinking 策略。")
    parser.add_argument("--training-thinking-visibility", dest="thinking_visibility", choices=("hidden", "visible"), default=recipe.thinking_visibility, help="训练 thinking 可见性审计字段，不影响 loss。")
    parser.add_argument("--no-resume", action="store_true", help="忽略 latest checkpoint，重新训练。")
    parser.add_argument("--run-id", default=recipe.run_id, help="实验运行 ID，默认自动生成。")
    parser.add_argument("--no-tensorboard", action="store_true", default=not recipe.tensorboard_enabled, help="关闭 TensorBoard 输出。")
    parser.add_argument("--no-save-optimizer", action="store_true", default=not recipe.save_optimizer, help="checkpoint 不保存 optimizer。")
    parser.add_argument("--no-save-scheduler", action="store_true", default=not recipe.save_scheduler, help="checkpoint 不保存 scheduler。")
    parser.add_argument("--no-save-inference-weights", action="store_true", default=False, help="训练结束不额外导出 weights 目录下的推理权重。")


def add_longrope2_training_arguments(parser: ArgumentParser, recipe=None):
    """注册 LongRoPE2 工作流参数。"""
    recipe = recipe or DEFAULT_TRAINING_RECIPE
    parser.add_argument("--train-max-sequence-length", type=int, default=recipe.train_max_sequence_length, help="训练截断长度。")
    parser.add_argument("--train-rope-cache-max-sequence-length", type=int, default=recipe.train_rope_cache_max_sequence_length, help="训练 RoPE cache 长度。")
    parser.add_argument("--longrope2-original-window", type=int, default=recipe.longrope2_original_window, help="LongRoPE2 原始窗口。")
    parser.add_argument("--longrope2-target-window", type=int, default=recipe.longrope2_target_window, help="LongRoPE2 目标窗口。")
    parser.add_argument("--longrope2-long-factors-path", type=Path, default=recipe.longrope2_long_factors_path, help="LongRoPE2 factors 文件。")
    parser.add_argument("--longrope2-train-embedding-mode", default=recipe.longrope2_train_embedding_mode, help="训练 embedding mode。")
    parser.add_argument("--longrope2-inference-embedding-mode", default=recipe.longrope2_inference_embedding_mode, help="推理 embedding mode。")
    parser.add_argument("--longrope2-mixed-original-window", type=int, default=recipe.longrope2_mixed_original_window, help="mixed 原始窗口。")
    parser.add_argument("--longrope2-window-lengths", type=_parse_int_tuple, default=recipe.longrope2_window_lengths, help="训练 batch 混合采样窗口，逗号分隔。")
    parser.add_argument("--longrope2-window-weights", type=_parse_float_tuple, default=recipe.longrope2_window_weights, help="训练 batch 窗口采样权重，逗号分隔。")


def _parse_int_tuple(raw_value):
    """解析逗号分隔整数列表。"""
    values = tuple(int(value.strip()) for value in str(raw_value).split(",") if value.strip())
    if not values:
        raise ValueError("至少需要提供一个整数。")
    return values


def _parse_float_tuple(raw_value):
    """解析逗号分隔浮点列表。"""
    values = tuple(float(value.strip()) for value in str(raw_value).split(",") if value.strip())
    if not values:
        raise ValueError("至少需要提供一个数值。")
    return values


def build_longrope2_options_from_args(args):
    """从 argparse 结果构造 LongRoPE2 选项。"""
    return LongRoPE2WorkflowOptions(
        train_max_sequence_length=getattr(args, "train_max_sequence_length", None),
        train_rope_cache_max_sequence_length=getattr(args, "train_rope_cache_max_sequence_length", None),
        original_window=getattr(args, "longrope2_original_window", None),
        target_window=getattr(args, "longrope2_target_window", None),
        long_factors_path=getattr(args, "longrope2_long_factors_path", None),
        train_embedding_mode=getattr(args, "longrope2_train_embedding_mode", None),
        inference_embedding_mode=getattr(args, "longrope2_inference_embedding_mode", None),
        mixed_original_window=getattr(args, "longrope2_mixed_original_window", None),
        window_lengths=getattr(args, "longrope2_window_lengths", None),
        window_weights=getattr(args, "longrope2_window_weights", None),
    )


def merge_training_args_with_recipe(args, recipe):
    """把阶段 recipe 默认值与外部注入参数合并为 argparse 风格对象。"""
    defaults = {
        "profile": recipe.profile,
        "preset": recipe.preset,
        "device": recipe.device,
        "dtype": recipe.dtype,
        "manifest_path": recipe.manifest_path,
        "artifact_dir": recipe.artifact_dir,
        "epochs": recipe.target_total_epochs,
        "optimization_config": recipe.optimization_config,
        "training_optimization_config": None,
        "max_steps": recipe.max_steps,
        "learning_rate": recipe.learning_rate,
        "optimizer_type": recipe.optimizer_type,
        "gradient_checkpointing": recipe.gradient_checkpointing,
        "weight_decay": recipe.weight_decay,
        "gradient_accumulation_steps": recipe.gradient_accumulation_steps,
        "max_grad_norm": recipe.max_grad_norm,
        "lm_loss_chunk_tokens": recipe.lm_loss_chunk_tokens,
        "warmup_ratio": recipe.warmup_ratio,
        "log_interval": recipe.log_interval_steps,
        "eval_interval": recipe.eval_interval_steps,
        "eval_batch_size": recipe.eval_batch_size,
        "eval_max_batches": recipe.eval_max_batches,
        "save_interval": recipe.save_interval_steps,
        "latest_save_interval": recipe.latest_save_interval_steps,
        "key_checkpoints": recipe.key_checkpoints,
        "save_best_checkpoint": recipe.save_best_checkpoint,
        "best_checkpoint_metric": recipe.best_checkpoint_metric,
        "best_checkpoint_min_delta": recipe.best_checkpoint_min_delta,
        "seed": recipe.random_seed,
        "deterministic_algorithms": recipe.deterministic_algorithms,
        "no_sequence_packing": not recipe.sequence_packing_enabled,
        "data_num_workers": recipe.data_num_workers,
        "data_prefetch_factor": recipe.data_prefetch_factor,
        "data_persistent_workers": recipe.data_persistent_workers,
        "data_pin_memory": recipe.data_pin_memory,
        "data_reader_num_workers": recipe.data_reader_num_workers,
        "data_reader_chunk_bytes": recipe.data_reader_chunk_bytes,
        "data_length_bucket_window": recipe.data_length_bucket_window,
        "data_packing_strategy": recipe.data_packing_strategy,
        "token_cache_dir": recipe.token_cache_dir,
        "token_cache_enabled": recipe.token_cache_enabled,
        "build_cache_only": False,
        "thinking_mode": recipe.thinking_mode,
        "thinking_visibility": recipe.thinking_visibility,
        "no_resume": False,
        "run_id": recipe.run_id,
        "no_tensorboard": not recipe.tensorboard_enabled,
        "no_save_optimizer": not recipe.save_optimizer,
        "no_save_scheduler": not recipe.save_scheduler,
        "no_save_inference_weights": False,
        "train_max_sequence_length": recipe.train_max_sequence_length,
        "train_rope_cache_max_sequence_length": recipe.train_rope_cache_max_sequence_length,
        "longrope2_original_window": recipe.longrope2_original_window,
        "longrope2_target_window": recipe.longrope2_target_window,
        "longrope2_long_factors_path": recipe.longrope2_long_factors_path,
        "longrope2_train_embedding_mode": recipe.longrope2_train_embedding_mode,
        "longrope2_inference_embedding_mode": recipe.longrope2_inference_embedding_mode,
        "longrope2_mixed_original_window": recipe.longrope2_mixed_original_window,
        "longrope2_window_lengths": recipe.longrope2_window_lengths,
        "longrope2_window_weights": recipe.longrope2_window_weights,
    }
    if hasattr(recipe, "lora_rank"):
        defaults.update(
            {
                "lora_rank": recipe.lora_rank,
                "lora_alpha": recipe.lora_alpha,
                "lora_dropout": recipe.lora_dropout,
                "lora_base_source": recipe.lora_base_source,
                "lora_target_modules": ",".join(recipe.lora_target_modules),
            }
        )
    if args is not None:
        # 单元测试常传 SimpleNamespace；CLI 则传 argparse.Namespace。两者都用显式字段覆盖 recipe。
        source = {
            key: getattr(args, key)
            for key in defaults
            if hasattr(args, key)
        }
        if hasattr(args, "__dict__"):
            source.update(vars(args))
        defaults.update(source)
    if defaults["training_optimization_config"] is not None:
        defaults["optimization_config"] = TrainingOptimizationConfig.load_json(defaults["training_optimization_config"])
    return SimpleNamespace(**defaults)
