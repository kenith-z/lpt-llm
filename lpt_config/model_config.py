"""模型结构配置与快照读写。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import json
from pathlib import Path

from .constants import (
    DEFAULT_MODEL_SIZE_PRESET,
    LPT_V2_BASE_PRESET,
    LPT_V2_DEV_TINY_PRESET,
    LPT_V2_LARGE_PRESET,
    LPT_V2_SMALL_PRESET, LPT_V2_SMALL_BASE_PRESET,
)


# 写入快照时记录的 ModelConfig schema 版本。
MODEL_CONFIG_SCHEMA_VERSION = 5
# MoE expert 参数采用按 expert 维度堆叠的 grouped GEMM 权重布局。
MOE_EXPERT_WEIGHT_LAYOUT = "grouped_stacked_v1"
# LPT v2 独立分支架构标识，是 v2 checkpoint 与配置的主入口。
LPT_V2_ARCHITECTURE_VERSION = "lpt_v2"
# LPT v2 block 类型，约束每层使用 Attention 主干 + RetNetAssist Q adapter。
LPT_V2_BLOCK_TYPE = "lpt_attention_retnet_q_adapter"
# LPT v2 sequence mixer 模式，描述局部 Attention 与 RetNet Q-only 辅助的组合语义。
LPT_V2_SEQUENCE_MIXER_MODE = "local_attention_with_retnet_q_adapter"
# 参数量统计策略，要求按 MoE 物理参数和激活参数分别计数。
PARAMETER_COUNT_POLICY_MOE_AWARE = "moe_aware"
# 参数量报告固定输出口径，保证实验报告可横向比较。
PARAMETER_COUNT_MODES = (
    "total_physical_params",
    "active_params_per_token",
    "shared_params",
    "expert_params",
    "router_params",
    "adapter_params",
    "state_runtime_bytes",
)
# LPT v2 block 类型布局值：Attention 层。
ATTENTION_BLOCK_TYPE = "attention"
# Attention 后端：FlashAttention-3，后续性能评估用扩展后端。
FLASH_ATTENTION_3_BACKEND = "flash_attention_3"
# Attention 后端：FlashAttention-2，后续性能评估用扩展后端。
FLASH_ATTENTION_2_BACKEND = "flash_attention_2"
# Attention 后端：PyTorch SDPA，当前 v2 定型默认后端。
SDPA_ATTENTION_BACKEND = "sdpa"
# Attention 后端策略：自动按优先级和能力选择。
AUTO_ATTENTION_BACKEND_POLICY = "auto"
# v2 后端选择器允许识别的具体 Attention 后端。
SUPPORTED_ATTENTION_BACKENDS = (
    FLASH_ATTENTION_3_BACKEND,
    FLASH_ATTENTION_2_BACKEND,
    SDPA_ATTENTION_BACKEND,
)
# v2 后端选择器允许的策略值，包含 auto 与固定后端。
SUPPORTED_ATTENTION_BACKEND_POLICIES = (
    AUTO_ATTENTION_BACKEND_POLICY,
    *SUPPORTED_ATTENTION_BACKENDS,
)
# auto 策略下的默认后端尝试顺序；v2 当前定型为 SDPA-only，避免环境差异静默切换 FA。
DEFAULT_ATTENTION_BACKEND_PRIORITY = (
    SDPA_ATTENTION_BACKEND,
)
# v2 正式缓存后端：Paged KV。
PAGED_KV_CACHE_BACKEND = "paged_kv"
# 启动/对照 profile 可使用的 dense KV 缓存后端。
DENSE_KV_CACHE_BACKEND = "dense_kv"
# 配置校验接受的 KV cache 后端集合。
SUPPORTED_CACHE_BACKENDS = (PAGED_KV_CACHE_BACKEND, DENSE_KV_CACHE_BACKEND)
# LongRoPE2 模式：固定使用长因子。
LONGROPE2_STATIC_EMBEDDING_MODE = "static"
# LongRoPE2 模式：按输入位置动态切换缩放。
LONGROPE2_DYNAMIC_EMBEDDING_MODE = "dynamic"
# LongRoPE2 模式：原始窗口内使用原始 RoPE，窗口外使用长因子。
LONGROPE2_MIXED_EMBEDDING_MODE = "mixed"
# LongRoPE2 配置校验接受的 embedding mode 集合。
LONGROPE2_EMBEDDING_MODES = (
    LONGROPE2_STATIC_EMBEDDING_MODE,
    LONGROPE2_DYNAMIC_EMBEDDING_MODE,
    LONGROPE2_MIXED_EMBEDDING_MODE,
)
# 原生 Thinking 控制 schema。mode: off/on/auto，channel: prompt/thinking/answer。
THINKING_CONTROL_SCHEMA_VERSION = 1
THINKING_MODE_COUNT = 3
THINKING_CHANNEL_COUNT = 3
# 默认 v2 tiny 层类型布局；v2 主干全部是 Attention block。
DEFAULT_LAYER_BLOCK_TYPES = (
    ATTENTION_BLOCK_TYPE,
    ATTENTION_BLOCK_TYPE,
    ATTENTION_BLOCK_TYPE,
    ATTENTION_BLOCK_TYPE,
)
# 从 JSON/list 恢复时需要规范化为 tuple 的 ModelConfig 字段。
_LIST_LIKE_MODEL_CONFIG_FIELDS = (
    "layer_block_types",
    "layer_state_group_ids",
    "parameter_count_modes",
    "longrope2_long_factors",
    "longrope2_mscale_factors",
    "attention_backend_priority",
    "retnet_assist_selected_layers",
    "xlstm_memory_adapter_beta_range",
    "xlstm_memory_selected_layers",
    "xlstm_memory_reset_trigger_mode",
    "xlstm_memory_reset_boundary_policy",
    "xlstm_memory_boundary_token_ids",
    "sparse_kv_source_layers",
    "sparse_index_source_layers",
    "dspark_target_layer_ids",
)

# LPT v2 规格预设表；每个 preset 只负责生成初始完整 ModelConfig。
LPT_V2_MODEL_SIZE_PRESETS = {
    # 默认开发规格：层数和隐藏维度最小，适合快速单元测试。
    LPT_V2_DEV_TINY_PRESET: {
        "num_layers": 4,
        "num_heads": 4,
        "num_kv_heads": 2,
        "head_dim": 192,  # V4.1 MLA: qk_nope_head_dim(128) + qk_rope_head_dim(64)
        "moe_num_experts": 2,
        "moe_top_k": 1,
        "attention_window_size": 512,
    },
    # 小规格验证：保留多层和多 expert 形态，成本仍较低。
    LPT_V2_SMALL_PRESET: {
        "num_layers": 12,
        "num_heads": 12,
        "num_kv_heads": 4,
        "head_dim": 192,  # V4.1 MLA: qk_nope_head_dim(128) + qk_rope_head_dim(64)
        "moe_num_experts": 4,
        "moe_top_k": 2,
        "attention_window_size": 2048,
    },
    # 小规格主训练规格：用于 base 级别正式实验。
    LPT_V2_SMALL_BASE_PRESET: {
        "num_layers": 24,
        "num_heads": 16,
        "num_kv_heads": 4,
        "head_dim": 192,  # V4.1 MLA: qk_nope_head_dim(128) + qk_rope_head_dim(64)
        "moe_num_experts": 6,
        "moe_top_k": 2,
        "attention_window_size": 2048,
    },
    # 主训练规格：用于 base 级别正式实验。
    LPT_V2_BASE_PRESET: {
        "num_layers": 24,
        "num_heads": 16,
        "num_kv_heads": 4,
        "head_dim": 192,  # V4.1 MLA: qk_nope_head_dim(128) + qk_rope_head_dim(64)
        "moe_num_experts": 8,
        "moe_top_k": 2,
        "attention_window_size": 4096,
    },
    # 扩展规格：更深更宽，用于后续放大验证。
    LPT_V2_LARGE_PRESET: {
        "num_layers": 32,
        "num_heads": 32,
        "num_kv_heads": 8,
        "head_dim": 192,  # V4.1 MLA: qk_nope_head_dim(128) + qk_rope_head_dim(64)
        "moe_num_experts": 8,
        "moe_top_k": 2,
        "attention_window_size": 4096,
    },
}
# 默认 preset 展开后的尺寸字段；ModelConfig 字段默认值直接读取这里，保证默认构造与 preset 表一致。
DEFAULT_MODEL_SIZE_PRESET_VALUES = LPT_V2_MODEL_SIZE_PRESETS[DEFAULT_MODEL_SIZE_PRESET]


def _as_tuple(value):
    """把配置输入统一成 tuple，便于 dataclass frozen 字段稳定比较。"""
    if value is None:
        return None
    if isinstance(value, tuple):
        return value
    if isinstance(value, list):
        return tuple(value)
    return (value,)


def _resolve_every_n_layers_interval(layer_policy, *, default_interval=1):
    """解析 all/every_N 层策略，返回启用间隔。"""
    policy = str(layer_policy)
    if policy == "all_layers":
        return 1
    if policy == "every_n_layers":
        return int(default_interval)
    if policy.startswith("every_") and policy.endswith("_layers"):
        raw_interval = policy.removeprefix("every_").removesuffix("_layers")
        if raw_interval.isdigit():
            return int(raw_interval)
    return None


def is_valid_xlstm_memory_layer_policy(layer_policy):
    """判断 xLSTMAssist 层启用策略是否为当前可执行口径。"""
    policy = str(layer_policy)
    if policy in {"disabled", "selected_layers"}:
        return True
    interval = _resolve_every_n_layers_interval(policy)
    return interval is not None and interval > 0


def is_valid_retnet_assist_layer_policy(layer_policy):
    """判断 RetNetAssist 层启用策略是否为当前可执行口径。"""
    policy = str(layer_policy)
    if policy in {"disabled", "selected_layers"}:
        return True
    interval = _resolve_every_n_layers_interval(policy)
    return interval is not None and interval > 0


def is_retnet_assist_enabled_for_layer(config, layer_index):
    """判断指定层是否启用 RetNetAssist。"""
    if not bool(config.retnet_assist_enabled):
        return False
    policy = str(config.retnet_assist_layers)
    if policy == "disabled":
        return False
    if policy == "selected_layers":
        return int(layer_index) in config.retnet_assist_selected_layers
    interval = _resolve_every_n_layers_interval(policy)
    if interval is None or interval <= 0:
        return False
    return int(layer_index) % interval == 0


def count_retnet_assist_enabled_layers(config):
    """按 ModelConfig 统计实际启用 RetNetAssist 的层数。"""
    if not bool(config.retnet_assist_enabled):
        return 0
    policy = str(config.retnet_assist_layers)
    if policy == "disabled":
        return 0
    if policy == "all_layers":
        return int(config.num_layers)
    if policy == "selected_layers":
        return len(config.retnet_assist_selected_layers)
    interval = _resolve_every_n_layers_interval(policy)
    if interval is None or interval <= 0:
        return 0
    return sum(1 for layer_index in range(int(config.num_layers)) if layer_index % interval == 0)


def is_xlstm_memory_enabled_for_layer(config, layer_index):
    """判断指定层是否启用 xLSTMAssist。"""
    if not bool(config.xlstm_memory_enabled):
        return False
    policy = str(config.xlstm_memory_layers)
    if policy == "disabled":
        return False
    if policy == "selected_layers":
        return int(layer_index) in config.xlstm_memory_selected_layers
    interval = _resolve_every_n_layers_interval(policy)
    if interval is None or interval <= 0:
        return False
    return int(layer_index) % interval == 0


def count_xlstm_memory_enabled_layers(config):
    """按 ModelConfig 统计实际启用 xLSTMAssist 的层数。"""
    if not bool(config.xlstm_memory_enabled):
        return 0
    return sum(
        1
        for layer_index in range(int(config.num_layers))
        if is_xlstm_memory_enabled_for_layer(config, layer_index)
    )


@dataclass(frozen=True)
class ModelConfig:
    """可序列化的模型结构配置。"""

    # 记录当前配置来自哪个 LPT v2 规格预设；checkpoint 会保存展开后的完整字段和该标识。
    model_size_preset: str = DEFAULT_MODEL_SIZE_PRESET
    # 项目默认规格标识，用于明确无参构造时应走 dev tiny。
    default_model_size_preset: str = DEFAULT_MODEL_SIZE_PRESET
    # 参数量统计策略；当前固定为 MoE-aware，区分物理参数与每 token 激活参数。
    parameter_count_policy: str = PARAMETER_COUNT_POLICY_MOE_AWARE
    # 参数量报告需要输出的统计维度集合。
    parameter_count_modes: tuple[str, ...] = field(default_factory=lambda: PARAMETER_COUNT_MODES)
    # 写入配置快照的当前模型架构名称。
    architecture_version: str = LPT_V2_ARCHITECTURE_VERSION
    # v2 block 结构标识，描述每层使用 Attention 主干加 RetNetAssist Q adapter。
    block_type: str = LPT_V2_BLOCK_TYPE
    # sequence mixer 语义标识，约束主干为局部 Attention + RetNet Q-only 辅助。
    sequence_mixer_mode: str = LPT_V2_SEQUENCE_MIXER_MODE

    # Transformer block 层数。
    num_layers: int = DEFAULT_MODEL_SIZE_PRESET_VALUES["num_layers"]
    # Attention query 头数。
    num_heads: int = DEFAULT_MODEL_SIZE_PRESET_VALUES["num_heads"]
    # GQA 的 key/value 头数。
    num_kv_heads: int = DEFAULT_MODEL_SIZE_PRESET_VALUES["num_kv_heads"]
    # 单个 attention head 的维度。
    head_dim: int = DEFAULT_MODEL_SIZE_PRESET_VALUES["head_dim"]
    # 隐藏层宽度；为空时由 num_heads * head_dim 推导。
    hidden_size: int | None = None
    # 词表大小（从 tokenizer 读取）
    vocab_size: int = 128000
    # MLA (Multi-head Latent Attention) 开关；启用后使用低秩 Q/KV 投影。
    use_mla: bool = True
    # V4.1 MLA Q 低秩维度；标准配置 1536。
    q_lora_rank: int = 1536
    # V4.1 MLA O 低秩维度；分组低秩输出投影。
    o_lora_rank: int = 512
    # V4.1 MLA O 分组数；分组低秩输出投影。
    o_groups: int = 4
    # MLA RoPE 分离：不应用 RoPE 的 head 维度。
    qk_nope_head_dim: int = 128
    # MLA RoPE 分离：应用 RoPE 的 head 维度。
    qk_rope_head_dim: int = 64
    # LayerNorm/RMSNorm epsilon 值（V4.1 标准：1e-20）。
    layer_norm_eps: float = 1e-20
    # CLA/KV 共享粒度；v2 固定为 1，表示 Attention 层不共享 KV。
    cla_share_every_n_layers: int = 1
    # 每层 block 类型；v2 必须全部为 attention。
    layer_block_types: tuple[str, ...] = field(default_factory=lambda: DEFAULT_LAYER_BLOCK_TYPES)
    # 层状态分组 id；为空时由层布局和 CLA 规则自动生成。
    layer_state_group_ids: tuple[int | None, ...] | None = None
    # Attention 后端选择策略，auto 表示按优先级和能力自动选择。
    attention_backend_policy: str = AUTO_ATTENTION_BACKEND_POLICY
    # auto 策略下的后端优先级。
    attention_backend_priority: tuple[str, ...] = field(default_factory=lambda: DEFAULT_ATTENTION_BACKEND_PRIORITY)
    # 局部 Attention 滑动窗口大小。
    attention_window_size: int = DEFAULT_MODEL_SIZE_PRESET_VALUES["attention_window_size"]
    # Attention 是否使用 causal mask；语言模型场景固定为 true。
    attention_is_causal: bool = True
    # Attention 位置编码类型；v2 固定为 LongRoPE2。
    attention_position_encoding: str = "longrope2"
    # KV cache 后端；v2 正式路径使用 paged_kv。
    cache_backend: str = PAGED_KV_CACHE_BACKEND
    # KV cache 保存范围；只缓存局部窗口内真实 token 的 K/V。
    kv_cache_scope: str = "local_real_tokens_only"
    # Paged KV 单个 page/block 包含的 token 数。
    page_block_size: int = 256
    # 原生 Thinking 控制开关；通过结构化张量控制，不依赖自然文本标签。
    thinking_control_enabled: bool = True
    # 原生 Thinking 控制 schema 版本，便于 checkpoint 审计。
    thinking_control_schema_version: int = THINKING_CONTROL_SCHEMA_VERSION
    # thinking mode 数量：off/on/auto。
    thinking_mode_count: int = THINKING_MODE_COUNT
    # 目标输出通道数量：prompt/thinking/answer。
    thinking_channel_count: int = THINKING_CHANNEL_COUNT
    # RetNetAssist 基础开关；第 24/25/26/27 项都以启用该全局摘要为前提。
    retnet_assist_enabled: bool = True
    # 第 24 项：RetNetAssist 作用模式；主线默认 Q adapter，Q/K adapter 只作为归档对照。
    retnet_assist_mode: str = "q_adapter"
    # 第 26 项：RetNetAssist 启用层策略，实验后选定 every_4_layers/rank16 作为主候选。
    retnet_assist_layers: str = "every_4_layers"
    # 第 26 项：selected_layers 策略下显式启用的层号，0 基索引。
    retnet_assist_selected_layers: tuple[int, ...] = field(default_factory=tuple)
    # 第 25 项：RetNetAssist 参数共享策略，global 表示跨层共享一组参数。
    retnet_parameter_sharing: str = "global"
    # 第 25 项：RetNetAssist group sharing 的连续层分组大小。
    retnet_sharing_group_size: int = 4
    # 第 25 项：RetNetAssist 状态共享策略；选定 global/per_layer 作为组合候选。
    retnet_state_sharing: str = "per_layer"
    # RetNetAssist prefill 扫描策略，要求支持 sequence parallel 友好的 chunkwise scan。
    retnet_prefill_scan_policy: str = "sp_compatible_chunkwise_scan"
    # RetNetAssist 在 sequence parallel 下的状态交接策略。
    retnet_sequence_parallel_policy: str = "disabled"
    # 是否记录 RetNetAssist sequence-parallel handoff 指标。
    retnet_sp_handoff_metrics_enabled: bool = True
    # 第 25/26/27 项：RetNetAssist 状态生命周期；必须绑定 request state pool。
    retnet_state_lifecycle: str = "request_bound_state_pool"
    # 第 26 项：RetNetAssist 轻量全局摘要状态维度。
    retnet_state_dim: int = 64
    # 第 26 项：RetNetAssist Q adapter 的低秩投影 rank，实验后保持 rank16。
    retnet_adapter_rank: int = 16
    # 第 24/26 项：Q adapter FP32 scale 初始值。
    retnet_adapter_alpha_q_init: float = 1e-4
    # 第 24/26 项：Q adapter alpha 的参数 dtype；当前固定 FP32。
    retnet_adapter_alpha_q_dtype: str = "fp32"
    # 第 24/26 项：Q adapter alpha 是否可训练。
    retnet_adapter_alpha_q_trainable: bool = True
    # 第 27 项：是否启用上下文 adapter；复用 RetNetAssist summary，不新增第二套状态。
    retnet_context_adapter_enabled: bool = True
    # 第 27 项：上下文 adapter 的 FP32 trainable scale 初始值。
    retnet_context_adapter_alpha: float = 0.0
    # 第 19/24/27 项约束：RetNetAssist 是否写入 Paged KV；必须为 false。
    retnet_enters_paged_kv: bool = False
    # 第 19/24/27 项约束：RetNetAssist 是否替换 KV cache；必须为 false。
    retnet_kv_replacement: bool = False
    # 第 24/27 项约束：是否从 RetNetAssist 生成 attention logit bias；当前禁止。
    attention_logit_bias_from_retnet: bool = False
    # FFN 类型；v2 使用 memory-augmented SwiGLU MoE。
    ffn_type: str = "memory_augmented_swiglu_moe"
    # 每层 MoE 的物理 expert 数。
    moe_num_experts: int = DEFAULT_MODEL_SIZE_PRESET_VALUES["moe_num_experts"]
    # 每 token 路由激活的 expert 数。
    moe_top_k: int = DEFAULT_MODEL_SIZE_PRESET_VALUES["moe_top_k"]
    # MoE 路由评分函数：softmax、sigmoid 或 sqrtsoftplus（V4.1 默认）。
    moe_score_func: str = "sqrtsoftplus"
    # 路由温度：scores 除以 gate_temp，值越小越确定。
    moe_gate_temp: float = 1.0
    # 路由缩放因子：最终权重乘以 route_scale。
    moe_route_scale: float = 1.0
    # 是否启用 per-expert bias（用于负载均衡，不影响最终权重）。
    moe_gate_bias_enabled: bool = True
    # MoE router logits dtype；固定 FP32 以保证路由稳定。
    moe_router_dtype: str = "fp32"
    # MoE expert 权重布局；schema v4 固定为 grouped GEMM 所需的堆叠布局。
    moe_expert_weight_layout: str = MOE_EXPERT_WEIGHT_LAYOUT
    # 是否启用 MoE load balance loss。
    moe_load_balance_loss_enabled: bool = True
    # 是否启用 router z-loss。
    moe_router_z_loss_enabled: bool = True
    # 第 21/23 项：Router 输入模式，控制是否读取 xLSTM memory 调制后的 x_ffn。
    moe_router_input_mode: str = "memory_augmented_input"
    # 第 19 项：是否启用 FFN 侧 xLSTMAssist 记忆。
    xlstm_memory_enabled: bool = True
    # 第 19/21 项：xLSTMAssist 作用模式；当前作为 FFN 输入 adapter。
    xlstm_memory_mode: str = "ffn_input_adapter"
    # 第 23 项：xLSTMAssist 启用层策略；选定 every_4_layers 作为记忆粒度候选。
    xlstm_memory_layers: str = "every_4_layers"
    # 第 23 项：selected_layers 策略下显式启用的层号，0 基索引。
    xlstm_memory_selected_layers: tuple[int, ...] = field(default_factory=tuple)
    # 第 19/20 项：xLSTMAssist 记忆状态维度。
    xlstm_memory_state_dim: int = 64
    # 第 21 项：xLSTMAssist memory adapter 的低秩投影 rank。
    xlstm_memory_adapter_rank: int = 16
    # 第 21 项：xLSTM memory adapter beta 初始值。
    xlstm_memory_adapter_beta_init: float = 1e-4
    # 第 21 项：xLSTM memory adapter beta 参数 dtype；固定 FP32。
    xlstm_memory_adapter_beta_dtype: str = "fp32"
    # 第 21 项：xLSTM memory adapter beta 的有效值约束策略。
    xlstm_memory_adapter_beta_policy: str = "fp32_sigmoid_clamped"
    # 第 21 项：xLSTM memory adapter beta 的有效取值范围。
    xlstm_memory_adapter_beta_range: tuple[float, float] = (1e-5, 1.0)
    # 第 19 项约束：xLSTMAssist 是否作为 router 目标；必须为 false。
    xlstm_memory_as_router_target: bool = False
    # 第 23 项：xLSTMAssist 状态粒度策略；与 every_4_layers 层策略保持一致。
    xlstm_memory_granularity: str = "every_4_layers"
    # 第 19/20 项：xLSTMAssist prefill 策略。
    xlstm_memory_prefill_policy: str = "chunkwise_recurrent_scan"
    # 第 19/20 项：xLSTMAssist 状态从 prefill 延续到 decode 的策略。
    xlstm_memory_state_continuity: str = "prefill_to_decode"
    # 第 20 项：xLSTMAssist 状态生命周期；必须绑定 request state pool。
    xlstm_memory_state_lifecycle: str = "request_bound_state_pool"
    # 第 20 项：xLSTMAssist 状态更新策略；启用层确定性更新。
    xlstm_memory_update_policy: str = "deterministic_on_enabled_layers"
    # 第 20 项：xLSTMAssist 状态遗忘/重置策略。
    xlstm_memory_state_policy: str = "window_decay_and_boundary_reset"
    # 第 20 项：xLSTMAssist 状态窗口大小；None 表示不按固定窗口截断。
    xlstm_memory_state_window_size: int | None = None
    # 第 20 项：xLSTMAssist decay 计数单位。
    xlstm_memory_decay_counter_unit: str = "tokens"
    # 第 20 项：xLSTMAssist 每隔多少 token 触发一次 decay。
    xlstm_memory_state_decay_interval: int = 1024
    # 第 20 项：xLSTMAssist decay 乘法因子。
    xlstm_memory_state_decay_factor: float = 0.95
    # 第 20 项：触发 xLSTMAssist reset 的事件来源。
    xlstm_memory_reset_trigger_mode: tuple[str, ...] = field(
        default_factory=lambda: ("boundary_metadata", "special_token", "session_event")
    )
    # 第 20 项：reset 支持的语义边界类型。
    xlstm_memory_reset_boundary_policy: tuple[str, ...] = field(
        default_factory=lambda: ("document", "file", "chapter", "session_reset")
    )
    # 第 20 项：触发 reset 的特殊 token id 列表。
    xlstm_memory_boundary_token_ids: tuple[int, ...] = field(default_factory=tuple)
    # 第 20 项：reset 动作；当前固定清零状态。
    xlstm_memory_reset_action: str = "zero_state"
    # 第 19 项约束：xLSTMAssist 是否作为 MoE expert；必须为 false。
    xlstm_memory_as_expert: bool = False
    # 第 19 项约束：xLSTM expert 数量；v2 中必须为 0。
    xlstm_expert_count: int = 0
    # 第 19 项约束：xLSTM 是否作为独立主干 block；必须为 false。
    xlstm_as_standalone_block: bool = False
    # MoE router warmup 策略；当前只使用标准 balance 约束。
    moe_router_warmup_policy: str = "standard_balance_only"
    # 模型内部 dropout 概率。
    dropout_rate: float = 0.0
    # RoPE/LongRoPE2 的 base 参数。
    rope_base: float = 10000.0
    # 原始上下文窗口长度，LongRoPE2 mixed/static 以此为基准。
    original_max_len: int = 2048
    # LongRoPE2 目标上下文长度。
    longrope2_target_length: int = 4096
    # LongRoPE2 long factors；可为标量、数组或 None。
    longrope2_long_factors: tuple[float, ...] | float | None = None
    # 当前 long factors 覆盖的最大序列长度。
    longrope2_factor_max_sequence_length: int | None = None
    # LongRoPE2 magnitude scaling 策略。
    longrope2_magnitude_scaling_policy: str = "su"
    # LongRoPE2 mscale 因子数组；为空时由位置编码实现推导。
    longrope2_mscale_factors: tuple[float, ...] | None = None
    # 训练侧 LongRoPE2 embedding mode。
    longrope2_train_embedding_mode: str = LONGROPE2_MIXED_EMBEDDING_MODE
    # 推理侧 LongRoPE2 embedding mode。
    longrope2_inference_embedding_mode: str = LONGROPE2_MIXED_EMBEDDING_MODE
    # mixed 模式下使用原始 RoPE 的窗口大小；为空时使用 original_max_len。
    longrope2_mixed_original_window: int | None = None

    # ========== YaRN RoPE 参数 ==========
    # YaRN beta_fast: 高频维度的缩放因子（通常为 32）
    yarn_beta_fast: float = 32.0
    # YaRN beta_slow: 低频维度的缩放因子（通常为 1）
    yarn_beta_slow: float = 1.0
    # YaRN attention_factor: attention 温度缩放因子（通常为 0.1 * ln(scale) + 1.0）
    yarn_attention_factor: float | None = None

    # ========== Sparse Attention (V4.1 Compressor + Indexer) ==========
    # 是否启用 Sparse Attention（压缩 + 索引）
    sparse_attention_enabled: bool = True
    # KV 压缩比率（compress_ratio）；0 表示禁用压缩，>1 表示每 N 个 token 压缩为 1 个 latent
    sparse_compress_ratio: int = 4
    # KV 压缩源层（kv_source_layers）；这些层执行压缩，其他层共享压缩结果
    sparse_kv_source_layers: tuple[int, ...] = field(default_factory=lambda: (0, 2))
    # 索引源层（index_source_layers）；这些层计算 topk 索引，其他层共享索引结果
    sparse_index_source_layers: tuple[int, ...] = field(default_factory=lambda: (1, 3))
    # Indexer 每个 query 选择的压缩位置数（index_topk）；dev_tiny 降低到 32
    sparse_index_topk: int = 32
    # Indexer 独立 attention 头数（index_n_heads）；dev_tiny 降低到 32
    sparse_index_n_heads: int = 32
    # Indexer 每个头的维度（index_head_dim）；保持 128
    sparse_index_head_dim: int = 128
    # 候选块源层 id（candidate_source_layer）；-1 表示禁用两级 topk
    sparse_candidate_source_layer: int = -1
    # 候选块 topk 数量（candidate_topk_blocks）
    sparse_candidate_topk_blocks: int = 128
    # 候选块大小（candidate_block_size）
    sparse_candidate_block_size: int = 64

    # ========== DSpark MTP (Multi-Token Prediction) ==========
    # 是否启用 DSpark MTP（多 token 预测）
    dspark_mtp_enabled: bool = True
    # MTP draft 层数（n_mtp_layers）；V4.1 标准值 1
    dspark_n_mtp_layers: int = 1
    # Markov head 的低秩维度（markov_rank）；dev_tiny 降低到 128
    dspark_markov_rank: int = 128
    # Markov 初始化 scale
    dspark_markov_init_scale: float = 1e-3
    # Confidence 初始化 scale
    dspark_confidence_init_scale: float = 1e-3
    # 采样目标层 id（从哪些层获取 draft token）；dev_tiny 4层，选最后2层
    dspark_target_layer_ids: tuple[int, ...] = field(default_factory=lambda: (2, 3))

    # ========== mHC (Manifold-Constrained Hyper-Connections) ==========
    # 是否启用 mHC（流形约束超连接）。当前 v2 主线默认启用。
    mhc_enabled: bool = True
    # 残差副本数（hyper-connections multiplier）
    mhc_mult: int = 4
    # Sinkhorn 双随机归一化迭代次数
    mhc_sinkhorn_iters: int = 20
    # Sinkhorn epsilon（数值稳定性）
    mhc_eps: float = 1e-6

    def __post_init__(self):
        """规范化字段类型并执行 v2-only 语义校验。"""
        object.__setattr__(self, "model_size_preset", str(self.model_size_preset))
        object.__setattr__(self, "default_model_size_preset", str(self.default_model_size_preset))
        object.__setattr__(self, "parameter_count_policy", str(self.parameter_count_policy))
        object.__setattr__(
            self,
            "parameter_count_modes",
            tuple(str(value) for value in _as_tuple(self.parameter_count_modes)),
        )
        object.__setattr__(self, "architecture_version", LPT_V2_ARCHITECTURE_VERSION)
        object.__setattr__(self, "block_type", str(self.block_type))
        object.__setattr__(self, "sequence_mixer_mode", str(self.sequence_mixer_mode))
        object.__setattr__(self, "num_layers", int(self.num_layers))
        object.__setattr__(self, "num_heads", int(self.num_heads))
        object.__setattr__(self, "num_kv_heads", int(self.num_kv_heads))
        object.__setattr__(self, "head_dim", int(self.head_dim))
        object.__setattr__(self, "vocab_size", int(self.vocab_size))
        object.__setattr__(self, "use_mla", bool(self.use_mla))
        object.__setattr__(self, "q_lora_rank", int(self.q_lora_rank))
        object.__setattr__(self, "o_lora_rank", int(self.o_lora_rank))
        object.__setattr__(self, "o_groups", int(self.o_groups))
        object.__setattr__(self, "qk_nope_head_dim", int(self.qk_nope_head_dim))
        object.__setattr__(self, "qk_rope_head_dim", int(self.qk_rope_head_dim))
        object.__setattr__(self, "cla_share_every_n_layers", int(self.cla_share_every_n_layers))
        object.__setattr__(self, "attention_backend_policy", str(self.attention_backend_policy))
        object.__setattr__(
            self,
            "attention_backend_priority",
            tuple(str(value) for value in _as_tuple(self.attention_backend_priority)),
        )
        object.__setattr__(self, "attention_window_size", int(self.attention_window_size))
        object.__setattr__(self, "attention_is_causal", bool(self.attention_is_causal))
        object.__setattr__(self, "attention_position_encoding", str(self.attention_position_encoding))
        object.__setattr__(self, "cache_backend", str(self.cache_backend))
        object.__setattr__(self, "kv_cache_scope", str(self.kv_cache_scope))
        object.__setattr__(self, "page_block_size", int(self.page_block_size))
        object.__setattr__(self, "thinking_control_enabled", bool(self.thinking_control_enabled))
        object.__setattr__(self, "thinking_control_schema_version", THINKING_CONTROL_SCHEMA_VERSION)
        object.__setattr__(self, "thinking_mode_count", int(self.thinking_mode_count))
        object.__setattr__(self, "thinking_channel_count", int(self.thinking_channel_count))
        object.__setattr__(self, "mhc_enabled", bool(self.mhc_enabled))
        object.__setattr__(self, "mhc_mult", int(self.mhc_mult))
        object.__setattr__(self, "mhc_sinkhorn_iters", int(self.mhc_sinkhorn_iters))
        object.__setattr__(self, "mhc_eps", float(self.mhc_eps))
        object.__setattr__(self, "retnet_assist_enabled", bool(self.retnet_assist_enabled))
        object.__setattr__(self, "retnet_assist_mode", str(self.retnet_assist_mode))
        object.__setattr__(self, "retnet_assist_layers", str(self.retnet_assist_layers))
        selected_retnet_layers = tuple(int(value) for value in (_as_tuple(self.retnet_assist_selected_layers) or ()))
        if self.retnet_assist_enabled and self.retnet_assist_layers == "selected_layers":
            if len(set(selected_retnet_layers)) != len(selected_retnet_layers):
                raise ValueError("retnet_assist_selected_layers 不能包含重复层号。")
            if any(layer_index < 0 or layer_index >= self.num_layers for layer_index in selected_retnet_layers):
                raise ValueError("retnet_assist_selected_layers 中的层号必须在 [0, num_layers) 范围内。")
        object.__setattr__(self, "retnet_assist_selected_layers", tuple(sorted(selected_retnet_layers)))
        object.__setattr__(self, "retnet_parameter_sharing", str(self.retnet_parameter_sharing))
        object.__setattr__(self, "retnet_sharing_group_size", int(self.retnet_sharing_group_size))
        object.__setattr__(self, "retnet_state_sharing", str(self.retnet_state_sharing))
        object.__setattr__(self, "retnet_prefill_scan_policy", str(self.retnet_prefill_scan_policy))
        object.__setattr__(self, "retnet_sequence_parallel_policy", str(self.retnet_sequence_parallel_policy))
        object.__setattr__(
            self,
            "retnet_sp_handoff_metrics_enabled",
            bool(self.retnet_sp_handoff_metrics_enabled),
        )
        object.__setattr__(self, "retnet_state_lifecycle", str(self.retnet_state_lifecycle))
        object.__setattr__(self, "retnet_state_dim", int(self.retnet_state_dim))
        object.__setattr__(self, "retnet_adapter_rank", int(self.retnet_adapter_rank))
        object.__setattr__(self, "retnet_adapter_alpha_q_init", float(self.retnet_adapter_alpha_q_init))
        object.__setattr__(self, "retnet_adapter_alpha_q_dtype", str(self.retnet_adapter_alpha_q_dtype))
        object.__setattr__(
            self,
            "retnet_adapter_alpha_q_trainable",
            bool(self.retnet_adapter_alpha_q_trainable),
        )
        object.__setattr__(
            self,
            "retnet_context_adapter_enabled",
            bool(self.retnet_context_adapter_enabled),
        )
        object.__setattr__(self, "retnet_context_adapter_alpha", float(self.retnet_context_adapter_alpha))
        object.__setattr__(self, "retnet_enters_paged_kv", bool(self.retnet_enters_paged_kv))
        object.__setattr__(self, "retnet_kv_replacement", bool(self.retnet_kv_replacement))
        object.__setattr__(
            self,
            "attention_logit_bias_from_retnet",
            bool(self.attention_logit_bias_from_retnet),
        )
        object.__setattr__(self, "ffn_type", str(self.ffn_type))
        object.__setattr__(self, "moe_num_experts", int(self.moe_num_experts))
        object.__setattr__(self, "moe_top_k", int(self.moe_top_k))
        object.__setattr__(self, "moe_score_func", str(self.moe_score_func))
        object.__setattr__(self, "moe_gate_temp", float(self.moe_gate_temp))
        object.__setattr__(self, "moe_route_scale", float(self.moe_route_scale))
        object.__setattr__(self, "moe_gate_bias_enabled", bool(self.moe_gate_bias_enabled))
        object.__setattr__(self, "moe_router_dtype", str(self.moe_router_dtype))
        object.__setattr__(self, "moe_expert_weight_layout", str(self.moe_expert_weight_layout))
        object.__setattr__(
            self,
            "moe_load_balance_loss_enabled",
            bool(self.moe_load_balance_loss_enabled),
        )
        object.__setattr__(self, "moe_router_z_loss_enabled", bool(self.moe_router_z_loss_enabled))
        object.__setattr__(self, "moe_router_input_mode", str(self.moe_router_input_mode))
        object.__setattr__(self, "xlstm_memory_enabled", bool(self.xlstm_memory_enabled))
        object.__setattr__(self, "xlstm_memory_mode", str(self.xlstm_memory_mode))
        object.__setattr__(self, "xlstm_memory_layers", str(self.xlstm_memory_layers))
        selected_layers = tuple(int(value) for value in (_as_tuple(self.xlstm_memory_selected_layers) or ()))
        if self.xlstm_memory_enabled and self.xlstm_memory_layers == "selected_layers":
            if len(set(selected_layers)) != len(selected_layers):
                raise ValueError("xlstm_memory_selected_layers 不能包含重复层号。")
            if any(layer_index < 0 or layer_index >= self.num_layers for layer_index in selected_layers):
                raise ValueError("xlstm_memory_selected_layers 中的层号必须在 [0, num_layers) 范围内。")
        object.__setattr__(self, "xlstm_memory_selected_layers", tuple(sorted(selected_layers)))
        object.__setattr__(self, "xlstm_memory_state_dim", int(self.xlstm_memory_state_dim))
        object.__setattr__(self, "xlstm_memory_adapter_rank", int(self.xlstm_memory_adapter_rank))
        object.__setattr__(self, "xlstm_memory_adapter_beta_init", float(self.xlstm_memory_adapter_beta_init))
        object.__setattr__(self, "xlstm_memory_adapter_beta_dtype", str(self.xlstm_memory_adapter_beta_dtype))
        object.__setattr__(self, "xlstm_memory_adapter_beta_policy", str(self.xlstm_memory_adapter_beta_policy))
        object.__setattr__(
            self,
            "xlstm_memory_adapter_beta_range",
            tuple(float(value) for value in _as_tuple(self.xlstm_memory_adapter_beta_range)),
        )
        object.__setattr__(
            self,
            "xlstm_memory_as_router_target",
            bool(self.xlstm_memory_as_router_target),
        )
        object.__setattr__(self, "xlstm_memory_granularity", str(self.xlstm_memory_granularity))
        object.__setattr__(self, "xlstm_memory_prefill_policy", str(self.xlstm_memory_prefill_policy))
        object.__setattr__(self, "xlstm_memory_state_continuity", str(self.xlstm_memory_state_continuity))
        object.__setattr__(self, "xlstm_memory_state_lifecycle", str(self.xlstm_memory_state_lifecycle))
        object.__setattr__(self, "xlstm_memory_update_policy", str(self.xlstm_memory_update_policy))
        object.__setattr__(self, "xlstm_memory_state_policy", str(self.xlstm_memory_state_policy))
        if self.xlstm_memory_state_window_size is not None:
            object.__setattr__(
                self,
                "xlstm_memory_state_window_size",
                int(self.xlstm_memory_state_window_size),
            )
        object.__setattr__(self, "xlstm_memory_decay_counter_unit", str(self.xlstm_memory_decay_counter_unit))
        object.__setattr__(
            self,
            "xlstm_memory_state_decay_interval",
            int(self.xlstm_memory_state_decay_interval),
        )
        object.__setattr__(
            self,
            "xlstm_memory_state_decay_factor",
            float(self.xlstm_memory_state_decay_factor),
        )
        object.__setattr__(
            self,
            "xlstm_memory_reset_trigger_mode",
            tuple(str(value) for value in _as_tuple(self.xlstm_memory_reset_trigger_mode)),
        )
        object.__setattr__(
            self,
            "xlstm_memory_reset_boundary_policy",
            tuple(str(value) for value in _as_tuple(self.xlstm_memory_reset_boundary_policy)),
        )
        object.__setattr__(
            self,
            "xlstm_memory_boundary_token_ids",
            tuple(int(value) for value in _as_tuple(self.xlstm_memory_boundary_token_ids)),
        )
        object.__setattr__(self, "xlstm_memory_reset_action", str(self.xlstm_memory_reset_action))
        object.__setattr__(self, "xlstm_memory_as_expert", bool(self.xlstm_memory_as_expert))
        object.__setattr__(self, "xlstm_expert_count", int(self.xlstm_expert_count))
        object.__setattr__(self, "xlstm_as_standalone_block", bool(self.xlstm_as_standalone_block))
        object.__setattr__(self, "moe_router_warmup_policy", str(self.moe_router_warmup_policy))
        object.__setattr__(self, "dropout_rate", float(self.dropout_rate))
        object.__setattr__(self, "rope_base", float(self.rope_base))
        object.__setattr__(self, "original_max_len", int(self.original_max_len))
        object.__setattr__(self, "longrope2_target_length", int(self.longrope2_target_length))
        if self.original_max_len <= 0:
            raise ValueError("original_max_len 必须为正整数。")
        if self.longrope2_target_length <= 0:
            raise ValueError("longrope2_target_length 必须为正整数。")
        if self.longrope2_target_length < self.original_max_len:
            raise ValueError("longrope2_target_length 不能小于 original_max_len。")

        train_embedding_mode = str(self.longrope2_train_embedding_mode)
        inference_embedding_mode = str(self.longrope2_inference_embedding_mode)
        if train_embedding_mode not in LONGROPE2_EMBEDDING_MODES:
            raise ValueError(
                f"longrope2_train_embedding_mode 必须是 {LONGROPE2_EMBEDDING_MODES} 之一。"
            )
        if inference_embedding_mode not in LONGROPE2_EMBEDDING_MODES:
            raise ValueError(
                f"longrope2_inference_embedding_mode 必须是 {LONGROPE2_EMBEDDING_MODES} 之一。"
            )
        object.__setattr__(self, "longrope2_train_embedding_mode", train_embedding_mode)
        object.__setattr__(self, "longrope2_inference_embedding_mode", inference_embedding_mode)

        if self.longrope2_mixed_original_window is not None:
            mixed_original_window = int(self.longrope2_mixed_original_window)
            if mixed_original_window < 0:
                raise ValueError("longrope2_mixed_original_window 不能为负数。")
            object.__setattr__(self, "longrope2_mixed_original_window", mixed_original_window)

        # YaRN 参数规范化
        object.__setattr__(self, "yarn_beta_fast", float(self.yarn_beta_fast))
        object.__setattr__(self, "yarn_beta_slow", float(self.yarn_beta_slow))
        if self.yarn_attention_factor is not None:
            object.__setattr__(self, "yarn_attention_factor", float(self.yarn_attention_factor))

        inferred_hidden_size = self.num_heads * self.head_dim
        if self.hidden_size is None:
            # v2 只允许 hidden_size 由 attention 头配置唯一确定，避免 checkpoint 恢复时出现歧义。
            object.__setattr__(self, "hidden_size", inferred_hidden_size)
        else:
            normalized_hidden_size = int(self.hidden_size)
            if normalized_hidden_size != inferred_hidden_size:
                raise ValueError(
                    f"hidden_size ({normalized_hidden_size}) 必须等于 "
                    f"num_heads * head_dim ({inferred_hidden_size})。"
                )
            object.__setattr__(self, "hidden_size", normalized_hidden_size)

        # MLA 配置验证
        if self.use_mla:
            if self.q_lora_rank <= 0:
                raise ValueError("use_mla=True 时 q_lora_rank 必须为正整数。")
            if self.o_lora_rank <= 0:
                raise ValueError("use_mla=True 时 o_lora_rank 必须为正整数。")
            if self.o_groups <= 0:
                raise ValueError("use_mla=True 时 o_groups 必须为正整数。")
            if self.qk_nope_head_dim <= 0:
                raise ValueError("use_mla=True 时 qk_nope_head_dim 必须为正整数。")
            if self.qk_rope_head_dim <= 0:
                raise ValueError("use_mla=True 时 qk_rope_head_dim 必须为正整数。")
            # 验证 head_dim 拆分
            expected_qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
            if self.head_dim != expected_qk_head_dim:
                raise ValueError(
                    f"use_mla=True 时 head_dim ({self.head_dim}) 必须等于 "
                    f"qk_nope_head_dim + qk_rope_head_dim ({expected_qk_head_dim})。"
                )
            # V4.1 分组验证
            if (self.num_heads * self.head_dim) % self.o_groups != 0:
                raise ValueError(
                    f"use_mla=True 时 num_heads × head_dim ({self.num_heads * self.head_dim}) "
                    f"必须能被 o_groups ({self.o_groups}) 整除。"
                )

        # MoE 路由配置验证
        if self.moe_score_func not in ("softmax", "sigmoid", "sqrtsoftplus"):
            raise ValueError(
                f"不支持的 moe_score_func: {self.moe_score_func}。"
                f"可选值: softmax, sigmoid, sqrtsoftplus"
            )
        if self.moe_gate_temp <= 0:
            raise ValueError("moe_gate_temp 必须为正数。")
        if self.moe_route_scale <= 0:
            raise ValueError("moe_route_scale 必须为正数。")

        normalized_layer_block_types = tuple(str(value) for value in self.layer_block_types)
        if len(normalized_layer_block_types) != self.num_layers and normalized_layer_block_types == DEFAULT_LAYER_BLOCK_TYPES:
            normalized_layer_block_types = tuple(ATTENTION_BLOCK_TYPE for _ in range(int(self.num_layers)))
        if len(normalized_layer_block_types) != self.num_layers:
            raise ValueError(
                f"layer_block_types 长度 ({len(normalized_layer_block_types)}) "
                f"必须等于 num_layers ({self.num_layers})。"
            )
        object.__setattr__(self, "layer_block_types", normalized_layer_block_types)

        if self.layer_state_group_ids is not None:
            normalized_group_ids = tuple(
                None if value is None else int(value)
                for value in self.layer_state_group_ids
            )
            if len(normalized_group_ids) != self.num_layers:
                raise ValueError(
                    f"layer_state_group_ids 长度 ({len(normalized_group_ids)}) "
                    f"必须等于 num_layers ({self.num_layers})。"
                )
            object.__setattr__(self, "layer_state_group_ids", normalized_group_ids)

        rotary_pairs = self.rotary_head_dim // 2
        if self.longrope2_long_factors is not None:
            if isinstance(self.longrope2_long_factors, (list, tuple)):
                factors = tuple(float(value) for value in self.longrope2_long_factors)
            else:
                factors = (float(self.longrope2_long_factors),) * rotary_pairs
            if len(factors) != rotary_pairs or not all(value > 0 for value in factors):
                raise ValueError(f"longrope2_long_factors 必须包含 {rotary_pairs} 个正数。")
            object.__setattr__(self, "longrope2_long_factors", factors)

        if self.longrope2_factor_max_sequence_length is not None:
            # 该字段记录 factors 生成时覆盖的最大长度，不隐式修改训练或推理截断长度。
            factor_max_sequence_length = int(self.longrope2_factor_max_sequence_length)
            if factor_max_sequence_length <= 0:
                raise ValueError("longrope2_factor_max_sequence_length 必须为正整数或 None。")
            object.__setattr__(
                self,
                "longrope2_factor_max_sequence_length",
                factor_max_sequence_length,
            )

        if self.longrope2_mscale_factors is not None:
            object.__setattr__(
                self,
                "longrope2_mscale_factors",
                tuple(float(value) for value in self.longrope2_mscale_factors),
            )

        # Sparse Attention 参数规范化
        object.__setattr__(self, "sparse_attention_enabled", bool(self.sparse_attention_enabled))
        object.__setattr__(self, "sparse_compress_ratio", int(self.sparse_compress_ratio))
        object.__setattr__(
            self,
            "sparse_kv_source_layers",
            tuple(int(v) for v in _as_tuple(self.sparse_kv_source_layers)),
        )
        object.__setattr__(
            self,
            "sparse_index_source_layers",
            tuple(int(v) for v in _as_tuple(self.sparse_index_source_layers)),
        )
        object.__setattr__(self, "sparse_index_topk", int(self.sparse_index_topk))
        object.__setattr__(self, "sparse_index_n_heads", int(self.sparse_index_n_heads))
        object.__setattr__(self, "sparse_index_head_dim", int(self.sparse_index_head_dim))
        object.__setattr__(self, "sparse_candidate_source_layer", int(self.sparse_candidate_source_layer))
        object.__setattr__(self, "sparse_candidate_topk_blocks", int(self.sparse_candidate_topk_blocks))
        object.__setattr__(self, "sparse_candidate_block_size", int(self.sparse_candidate_block_size))

        # DSpark MTP 参数规范化
        object.__setattr__(self, "dspark_mtp_enabled", bool(self.dspark_mtp_enabled))
        object.__setattr__(self, "dspark_n_mtp_layers", int(self.dspark_n_mtp_layers))
        object.__setattr__(self, "dspark_markov_rank", int(self.dspark_markov_rank))
        object.__setattr__(self, "dspark_markov_init_scale", float(self.dspark_markov_init_scale))
        object.__setattr__(self, "dspark_confidence_init_scale", float(self.dspark_confidence_init_scale))
        object.__setattr__(
            self,
            "dspark_target_layer_ids",
            tuple(int(v) for v in _as_tuple(self.dspark_target_layer_ids)),
        )

        self._validate_lpt_v2_fields()

    def _validate_lpt_v2_fields(self):
        """校验 LPT v2 配置骨架，避免 checkpoint 写入互相冲突的语义。"""
        if self.attention_backend_policy not in SUPPORTED_ATTENTION_BACKEND_POLICIES:
            raise ValueError(
                f"attention_backend_policy 必须是 {SUPPORTED_ATTENTION_BACKEND_POLICIES} 之一。"
            )
        unknown_backend_priority = sorted(
            set(self.attention_backend_priority) - set(SUPPORTED_ATTENTION_BACKENDS)
        )
        if unknown_backend_priority:
            raise ValueError(f"attention_backend_priority 包含未支持后端: {unknown_backend_priority}")
        if not self.attention_backend_priority:
            raise ValueError("attention_backend_priority 不能为空。")
        if self.attention_window_size <= 0:
            raise ValueError("attention_window_size 必须为正整数。")
        if self.cache_backend not in SUPPORTED_CACHE_BACKENDS:
            raise ValueError(f"cache_backend 必须是 {SUPPORTED_CACHE_BACKENDS} 之一。")
        if self.page_block_size <= 0:
            raise ValueError("page_block_size 必须为正整数。")
        if self.thinking_mode_count < THINKING_MODE_COUNT:
            raise ValueError(f"thinking_mode_count 至少为 {THINKING_MODE_COUNT}。")
        if self.thinking_channel_count < THINKING_CHANNEL_COUNT:
            raise ValueError(f"thinking_channel_count 至少为 {THINKING_CHANNEL_COUNT}。")

        if self.mhc_enabled:
            if self.mhc_mult <= 0:
                raise ValueError("mhc_mult 必须为正整数。")
            if self.mhc_sinkhorn_iters <= 0:
                raise ValueError("mhc_sinkhorn_iters 必须为正整数。")
            if self.mhc_eps <= 0:
                raise ValueError("mhc_eps 必须为正数。")

        if self.retnet_assist_enabled:
            if self.retnet_assist_mode not in {"q_adapter", "qk_adapter"}:
                raise ValueError("retnet_assist_mode 必须是 q_adapter 或 qk_adapter。")
            if self.retnet_parameter_sharing not in {"global", "group", "per_layer"}:
                raise ValueError("retnet_parameter_sharing 必须是 global、group 或 per_layer。")
            if self.retnet_sharing_group_size <= 0:
                raise ValueError("retnet_sharing_group_size 必须为正整数。")
            if self.retnet_state_sharing not in {"group", "per_layer"}:
                raise ValueError("retnet_state_sharing 必须是 group 或 per_layer。")
            if not is_valid_retnet_assist_layer_policy(self.retnet_assist_layers):
                raise ValueError(
                    "retnet_assist_layers 必须是 disabled、all_layers、every_n_layers、"
                    "every_<正整数>_layers 或 selected_layers。"
                )
            if self.retnet_assist_layers == "selected_layers":
                if not self.retnet_assist_selected_layers:
                    raise ValueError("retnet_assist_layers=selected_layers 时必须配置 retnet_assist_selected_layers。")
            if self.retnet_assist_layers == "disabled":
                raise ValueError("retnet_assist_enabled=true 时 retnet_assist_layers 不能是 disabled。")
            if self.retnet_state_dim <= 0:
                raise ValueError("retnet_state_dim 必须为正整数。")
            if self.retnet_adapter_rank <= 0:
                raise ValueError("retnet_adapter_rank 必须为正整数。")
            if self.retnet_adapter_alpha_q_init < 0:
                raise ValueError("retnet_adapter_alpha_q_init 不能为负数。")
            if self.retnet_context_adapter_enabled and self.retnet_context_adapter_alpha < 0:
                raise ValueError("retnet_context_adapter_alpha 不能为负数。")
        if self.moe_num_experts <= 0:
            raise ValueError("moe_num_experts 必须为正整数。")
        if self.moe_top_k <= 0 or self.moe_top_k > self.moe_num_experts:
            raise ValueError("moe_top_k 必须在 1 到 moe_num_experts 之间。")
        if self.xlstm_memory_enabled:
            if self.moe_router_input_mode not in {"memory_augmented_input", "ffn_norm_only_eval"}:
                raise ValueError("moe_router_input_mode 必须是 memory_augmented_input 或 ffn_norm_only_eval。")

            if self.xlstm_memory_state_dim <= 0:
                raise ValueError("xlstm_memory_state_dim 必须为正整数。")
            if self.xlstm_memory_adapter_rank <= 0:
                raise ValueError("xlstm_memory_adapter_rank 必须为正整数。")
            if self.xlstm_memory_adapter_beta_init < 0:
                raise ValueError("xlstm_memory_adapter_beta_init 不能为负数。")
            if len(self.xlstm_memory_adapter_beta_range) != 2:
                raise ValueError("xlstm_memory_adapter_beta_range 必须包含 min/max 两个值。")
            beta_min, beta_max = self.xlstm_memory_adapter_beta_range
            if beta_min <= 0 or beta_max < beta_min:
                raise ValueError("xlstm_memory_adapter_beta_range 必须满足 0 < min <= max。")
            if self.xlstm_memory_state_decay_interval <= 0:
                raise ValueError("xlstm_memory_state_decay_interval 必须为正整数。")
            if not 0 < self.xlstm_memory_state_decay_factor <= 1:
                raise ValueError("xlstm_memory_state_decay_factor 必须在 (0, 1] 范围内。")
            if self.xlstm_memory_state_window_size is not None and self.xlstm_memory_state_window_size <= 0:
                raise ValueError("xlstm_memory_state_window_size 必须为正整数或 None。")
            if not is_valid_xlstm_memory_layer_policy(self.xlstm_memory_layers):
                raise ValueError(
                    "xlstm_memory_layers 必须是 disabled、all_layers、every_n_layers、"
                    "every_<正整数>_layers 或 selected_layers。"
                )
            if self.xlstm_memory_layers == "selected_layers":
                if not self.xlstm_memory_selected_layers:
                    raise ValueError("xlstm_memory_layers=selected_layers 时必须配置 xlstm_memory_selected_layers。")
            if self.xlstm_memory_layers == "disabled":
                raise ValueError("xlstm_memory_enabled=true 时 xlstm_memory_layers 不能是 disabled。")

        # Sparse Attention 配置校验
        if self.sparse_attention_enabled:
            if self.sparse_compress_ratio <= 0:
                raise ValueError("sparse_attention_enabled=True 时 sparse_compress_ratio 必须为正整数。")
            if self.sparse_index_topk <= 0:
                raise ValueError("sparse_attention_enabled=True 时 sparse_index_topk 必须为正整数。")
            if self.sparse_index_n_heads <= 0:
                raise ValueError("sparse_attention_enabled=True 时 sparse_index_n_heads 必须为正整数。")
            if self.sparse_index_head_dim <= 0:
                raise ValueError("sparse_attention_enabled=True 时 sparse_index_head_dim 必须为正整数。")
            # 校验层索引范围
            for layer_id in self.sparse_kv_source_layers:
                if layer_id < 0 or layer_id >= self.num_layers:
                    raise ValueError(
                        f"sparse_kv_source_layers 包含无效层索引 {layer_id}，"
                        f"有效范围 [0, {self.num_layers})。"
                    )
            for layer_id in self.sparse_index_source_layers:
                if layer_id < 0 or layer_id >= self.num_layers:
                    raise ValueError(
                        f"sparse_index_source_layers 包含无效层索引 {layer_id}，"
                        f"有效范围 [0, {self.num_layers})。"
                    )
            if self.sparse_candidate_source_layer >= 0 and (
                self.sparse_candidate_block_size <= 0 or self.sparse_candidate_topk_blocks <= 0
            ):
                raise ValueError("使用候选块时 sparse_candidate_block_size 和 sparse_candidate_topk_blocks 必须为正整数。")
            if self.sparse_candidate_source_layer >= self.num_layers:
                raise ValueError(
                    f"sparse_candidate_source_layer ({self.sparse_candidate_source_layer}) "
                    f"不能大于等于 num_layers ({self.num_layers})。"
                )
            if self.sparse_candidate_source_layer >= 0 and self.sparse_candidate_source_layer not in self.sparse_index_source_layers:
                raise ValueError("sparse_candidate_source_layer 必须配置在 sparse_index_source_layers 中。")

        # DSpark MTP 配置校验
        if self.dspark_mtp_enabled:
            if not self.dspark_target_layer_ids or len(set(self.dspark_target_layer_ids)) != len(self.dspark_target_layer_ids):
                raise ValueError("启用 DSpark 时 dspark_target_layer_ids 必须非空且不能重复。")
            if self.dspark_n_mtp_layers <= 0:
                raise ValueError("dspark_mtp_enabled=True 时 dspark_n_mtp_layers 必须为正整数。")
            if self.dspark_markov_rank <= 0:
                raise ValueError("dspark_mtp_enabled=True 时 dspark_markov_rank 必须为正整数。")
            if self.dspark_markov_init_scale <= 0:
                raise ValueError("dspark_mtp_enabled=True 时 dspark_markov_init_scale 必须为正数。")
            if self.dspark_confidence_init_scale <= 0:
                raise ValueError("dspark_mtp_enabled=True 时 dspark_confidence_init_scale 必须为正数。")
            # 校验目标层索引
            for layer_id in self.dspark_target_layer_ids:
                if layer_id < 0 or layer_id >= self.num_layers:
                    raise ValueError(
                        f"dspark_target_layer_ids 包含无效层索引 {layer_id}，"
                        f"有效范围 [0, {self.num_layers})。"
                    )

    @property
    def rotary_head_dim(self):
        """MLA 仅旋转每个头的 RoPE 部分，普通注意力旋转整个头。"""
        return self.qk_rope_head_dim if self.use_mla else self.head_dim

    def to_dict(self):
        """导出为可 JSON 序列化的字典。"""
        return asdict(self)

    def to_json_payload(self):
        """导出包含 schema version 的 JSON 载荷。"""
        return {
            "model_config_schema_version": MODEL_CONFIG_SCHEMA_VERSION,
            "model_config": self.to_dict(),
        }

    def with_overrides(self, **overrides):
        """基于当前配置派生一个新配置。"""
        return replace(self, **overrides)

    @classmethod
    def from_preset(cls, preset, **overrides):
        """按 LPT v2 规格预设展开为完整 ModelConfig。"""
        # payload 是 preset 展开的完整配置字典，随后再应用显式覆盖项。
        payload = expand_lpt_v2_model_config_preset(preset)
        payload.update(overrides)
        return cls(**payload)

    def save_json(self, path):
        """把配置快照保存为 JSON。"""
        target_path = Path(path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(
            json.dumps(self.to_json_payload(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def from_dict(cls, payload):
        """从字典恢复模型结构配置。"""
        if payload is None:
            return cls()
        # normalized_payload 保存可被 dataclass 构造器直接接收的规范化字段。
        normalized_payload = dict(payload)
        for field_name in _LIST_LIKE_MODEL_CONFIG_FIELDS:
            if field_name in normalized_payload and isinstance(normalized_payload[field_name], list):
                normalized_payload[field_name] = tuple(normalized_payload[field_name])
        return cls(**normalized_payload)

    @classmethod
    def from_json_payload(cls, payload):
        """读取当前快照中的模型配置，外层描述字段不参与构造。"""
        snapshot = payload.get("model_config")
        if not isinstance(snapshot, dict):
            raise ValueError("快照需要 model_config 配置字典。")
        return cls.from_dict(snapshot)

    @classmethod
    def load_json(cls, path):
        """从 JSON 文件加载模型结构配置。"""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_json_payload(payload)


def normalize_model_config(config=None):
    """标准化模型结构配置输入。"""
    if config is None:
        return ModelConfig()
    if isinstance(config, ModelConfig):
        return config
    raise TypeError("config 必须是 ModelConfig 实例或 None。")


def expand_lpt_v2_model_config_preset(preset=DEFAULT_MODEL_SIZE_PRESET):
    """把 LPT v2 规格预设展开为完整配置字段字典。"""
    # preset_name 是外部传入的规格名称，先转成字符串再校验。
    preset_name = str(preset)
    if preset_name not in LPT_V2_MODEL_SIZE_PRESETS:
        raise ValueError(f"未知 LPT v2 model_size_preset: {preset_name}")
    # preset_payload 是该规格的核心尺寸字段，返回时补齐 v2 必需结构字段。
    preset_payload = dict(LPT_V2_MODEL_SIZE_PRESETS[preset_name])
    # num_layers 用于生成与层数一致的 v2 attention-only layer_block_types。
    num_layers = int(preset_payload["num_layers"])
    return {
        "model_size_preset": preset_name,
        "default_model_size_preset": DEFAULT_MODEL_SIZE_PRESET,
        "architecture_version": LPT_V2_ARCHITECTURE_VERSION,
        "block_type": LPT_V2_BLOCK_TYPE,
        "sequence_mixer_mode": LPT_V2_SEQUENCE_MIXER_MODE,
        "layer_block_types": tuple(ATTENTION_BLOCK_TYPE for _ in range(num_layers)),
        "cla_share_every_n_layers": 1,
        **preset_payload,
    }


def build_lpt_v2_model_config_preset(preset=DEFAULT_MODEL_SIZE_PRESET, **overrides):
    """构造某个 LPT v2 规格预设对应的完整 ModelConfig。"""
    return ModelConfig.from_preset(preset, **overrides)


def build_model_config_from_checkpoint(checkpoint):
    """从 checkpoint 中恢复模型配置。"""
    return ModelConfig.from_json_payload(checkpoint)


def model_config_snapshot_path(artifact_dir):
    """返回约定的模型配置快照路径。"""
    return Path(artifact_dir) / "config" / "model_config.json"


def load_model_config_json(path):
    """从独立 JSON 快照中加载模型配置。"""
    return ModelConfig.load_json(path)


def load_longrope2_factors_file(path):
    """从搜索因子文件导入 LongRoPE2 factors，仅作为配置数组的导入入口。"""
    # factor_path 指向外部搜索或手工导出的 factors 文件。
    factor_path = Path(path)
    if not factor_path.exists():
        raise FileNotFoundError(f"未找到 LongRoPE2 long factors 文件: {factor_path}")

    # raw_text 同时兼容逗号分隔和换行分隔的 factors 文件。
    raw_text = factor_path.read_text(encoding="utf-8").replace(",", "\n")
    # factors 是最终写入 ModelConfig 的 LongRoPE2 因子数组。
    factors = tuple(float(value) for value in raw_text.split() if value.strip())
    if not factors:
        raise ValueError(f"LongRoPE2 long factors 文件为空: {factor_path}")
    if any(factor <= 0 for factor in factors):
        raise ValueError("LongRoPE2 long factors 必须全部大于 0。")
    return factors


def build_longrope2_uniform_factors(config, sequence_length):
    """基于数据最长 token 长度生成一组确定性 bootstrap factors。"""
    # rotary_dims 是每个 head 参与 RoPE 的成对旋转维度数量。
    rotary_dims = config.rotary_head_dim // 2
    if rotary_dims <= 0:
        raise ValueError("head_dim 必须至少包含一组 rotary 维度。")
    # coverage_length 取数据最长长度和目标长度的较大值，避免因子覆盖不足。
    coverage_length = max(int(sequence_length), int(config.longrope2_target_length))
    # factor 是 uniform bootstrap 缩放倍数。
    factor = max(float(coverage_length) / float(config.original_max_len), 1.0)
    return tuple(float(factor) for _ in range(rotary_dims))
