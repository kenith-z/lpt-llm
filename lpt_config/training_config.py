"""可独立保存、加载的训练策略；模型结构由 ModelConfig 单独管理。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

from .constants import (
    LPT_V2_DEV_TINY_PRESET,
    LPT_V2_1B_PRESET,
    LPT_V2_3B_PRESET,
    LPT_V2_6B_PRESET,
    LPT_V2_9B_PRESET,
)


@dataclass(frozen=True)
class TrainingOptimizationConfig:
    """训练专用策略，不混入另一阶段的参数或决定权重形状的结构参数。"""

    dspark_draft_loss_weight: float = 0.3
    dspark_confidence_loss_weight: float = 0.1
    # QAT 与 SSPU 尚未接入主线执行路径，默认关闭。
    qat_enabled: bool = False
    qat_start_step: int = 1000
    qat_fake_quant: bool = True
    sspu_enabled: bool = False
    sspu_segment_size: int = 1024
    sspu_cross_segment_comm: bool = True

    def __post_init__(self):
        """在配置入口校验类型与数值范围。"""
        for field_name in ['qat_enabled', 'qat_fake_quant', 'sspu_enabled', 'sspu_cross_segment_comm']:
            if type(getattr(self, field_name)) is not bool:
                raise TypeError(f"{field_name} 必须为布尔值。")
        for field_name, minimum in {'qat_start_step': 0, 'sspu_segment_size': 1}.items():
            value = getattr(self, field_name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{field_name} 必须为不小于 {minimum} 的整数。")
        for value in (self.dspark_draft_loss_weight, self.dspark_confidence_loss_weight):
            if type(value) not in (int, float):
                raise TypeError("MTP 损失权重必须为数值。")
            if not math.isfinite(value) or value < 0:
                raise ValueError("MTP 损失权重必须为有限非负数。")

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


TRAINING_OPT_DEV_TINY = TrainingOptimizationConfig(sspu_segment_size=1024)
TRAINING_OPT_SMALL = TrainingOptimizationConfig(sspu_segment_size=1024)
TRAINING_OPT_BASE = TrainingOptimizationConfig(sspu_segment_size=2048)
TRAINING_OPT_LARGE = TrainingOptimizationConfig(sspu_segment_size=2048)


def get_training_optimization_preset(model_size_preset: str) -> TrainingOptimizationConfig:
    """按结构规格选择独立策略，未知规格明确报错。"""
    presets = {
        LPT_V2_DEV_TINY_PRESET: TRAINING_OPT_DEV_TINY,
        LPT_V2_1B_PRESET: TRAINING_OPT_SMALL,
        LPT_V2_3B_PRESET: TRAINING_OPT_BASE,
        LPT_V2_6B_PRESET: TRAINING_OPT_BASE,
        LPT_V2_9B_PRESET: TRAINING_OPT_LARGE,
    }
    return presets[model_size_preset]
