"""可独立保存、加载的推理策略；模型结构由 ModelConfig 单独管理。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

from .constants import (
    LPT_V2_DEV_TINY_PRESET,
    LPT_V2_1B_PRESET,
    LPT_V2_3B_PRESET,
    LPT_V2_6B_PRESET,
    LPT_V2_9B_PRESET,
)


@dataclass(frozen=True)
class InferenceOptimizationConfig:
    """推理专用策略，不混入另一阶段的参数或决定权重形状的结构参数。"""

    # 每个模型实例的推理缓存上限，不修改训练阶段的全局长度。
    rope_cache_max_sequence_length: int = 32768
    # 推理优化开关由 model_loader 配置模型运行时对象，再由正式入口读取。
    weight_quant_enabled: bool = False
    weight_quant_dtype: str = "fp8"
    weight_quant_mode: str = "static"
    weight_quant_per_channel: bool = True
    kv_cache_quant_enabled: bool = False
    kv_cache_quant_dtype: str = "fp4"
    kv_cache_quant_group_size: int = 128
    dspark_block_size: int = 0
    sspu_enabled: bool = False
    sspu_segment_size: int = 2048
    sspu_cross_segment_comm: bool = True

    def __post_init__(self):
        """在配置入口校验类型与数值范围。"""
        for field_name in ['weight_quant_enabled', 'weight_quant_per_channel', 'kv_cache_quant_enabled', 'sspu_enabled', 'sspu_cross_segment_comm']:
            if type(getattr(self, field_name)) is not bool:
                raise TypeError(f"{field_name} 必须为布尔值。")
        for field_name, minimum in {'rope_cache_max_sequence_length': 1, 'kv_cache_quant_group_size': 1, 'dspark_block_size': 0, 'sspu_segment_size': 1}.items():
            value = getattr(self, field_name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{field_name} 必须为不小于 {minimum} 的整数。")
        if self.weight_quant_dtype != "fp8":
            raise ValueError("weight_quant_dtype 当前仅支持 fp8。")
        if self.weight_quant_mode not in {"static", "dynamic"}:
            raise ValueError("weight_quant_mode 必须是 static 或 dynamic。")
        if self.kv_cache_quant_dtype != "fp4":
            raise ValueError("kv_cache_quant_dtype 当前仅支持 fp4。")

    def to_dict(self):
        """导出独立策略快照。"""
        return asdict(self)

    @classmethod
    def from_dict(cls, payload):
        """恢复策略；未知字段明确报错，避免拼写错误被静默忽略。"""
        return cls() if payload is None else cls(**payload)

    def save_json(self, path):
        """将策略单独保存为 JSON。"""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path):
        """从独立 JSON 恢复策略。"""
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


INFERENCE_OPT_DEV_TINY = InferenceOptimizationConfig(sspu_segment_size=1024)
INFERENCE_OPT_SMALL = InferenceOptimizationConfig(sspu_segment_size=2048)
INFERENCE_OPT_BASE = InferenceOptimizationConfig(sspu_segment_size=2048)
INFERENCE_OPT_LARGE = InferenceOptimizationConfig(sspu_segment_size=4096)


def get_inference_optimization_preset(model_size_preset: str) -> InferenceOptimizationConfig:
    """按结构规格选择独立策略，未知规格明确报错。"""
    presets = {
        LPT_V2_DEV_TINY_PRESET: INFERENCE_OPT_DEV_TINY,
        LPT_V2_1B_PRESET: INFERENCE_OPT_SMALL,
        LPT_V2_3B_PRESET: INFERENCE_OPT_BASE,
        LPT_V2_6B_PRESET: INFERENCE_OPT_BASE,
        LPT_V2_9B_PRESET: INFERENCE_OPT_LARGE,
    }
    return presets[model_size_preset]
