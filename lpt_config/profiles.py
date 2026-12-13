"""LPT v2 运行 profile 配置。"""

from __future__ import annotations

from .constants import (
    DEFAULT_MODEL_SIZE_PRESET,
    LPT_V2_ASSIST_PROFILE,
    LPT_V2_BASELINE_PROFILES,
    LPT_V2_BOOTSTRAP_PROFILE,
    LPT_V2_MEMORY_PROFILE,
    LPT_V2_PAGED_KV_PROFILE,
)
from .model_config import DENSE_KV_CACHE_BACKEND, PAGED_KV_CACHE_BACKEND, ModelConfig


def build_lpt_v2_profile_config(profile_name, *, preset=DEFAULT_MODEL_SIZE_PRESET, **overrides):
    """按运行 profile 展开 ModelConfig。"""
    # profile 是 CLI/测试传入的运行剖面名，先转字符串再校验，避免枚举外值静默落入默认配置。
    profile = str(profile_name)
    if profile not in LPT_V2_BASELINE_PROFILES:
        raise ValueError(f"未知 LPT v2 profile: {profile}")

    # 依次引入分页缓存、RetNet 和 xLSTM，使相邻两组只改变一种机制。
    retnet_enabled = profile in (LPT_V2_ASSIST_PROFILE, LPT_V2_MEMORY_PROFILE)
    memory_enabled = profile == LPT_V2_MEMORY_PROFILE
    payload = {
        "cache_backend": DENSE_KV_CACHE_BACKEND if profile == LPT_V2_BOOTSTRAP_PROFILE else PAGED_KV_CACHE_BACKEND,
        "retnet_assist_enabled": retnet_enabled,
        "retnet_assist_layers": "every_4_layers" if retnet_enabled else "disabled",
        "retnet_context_adapter_enabled": retnet_enabled,
        "xlstm_memory_enabled": memory_enabled,
        "xlstm_memory_layers": "every_4_layers" if memory_enabled else "disabled",
    }

    # 显式 overrides 优先级最高，方便 smoke test 和 CLI 做最小覆盖。
    payload.update(overrides)
    return ModelConfig.from_preset(preset, **payload)


def parse_profile_list(raw_profiles=None):
    """解析逗号分隔 profile 列表。"""
    # 空值和 all 都表示跑完整基线矩阵。
    if raw_profiles is None or str(raw_profiles).strip() in {"", "all"}:
        return LPT_V2_BASELINE_PROFILES
    # profiles 保留用户输入顺序，报告输出也会按该顺序排列。
    profiles = tuple(profile.strip() for profile in str(raw_profiles).split(",") if profile.strip())
    unknown_profiles = sorted(set(profiles) - set(LPT_V2_BASELINE_PROFILES))
    if unknown_profiles:
        raise ValueError(f"未知 LPT v2 profile: {unknown_profiles}")
    return profiles
