"""LPT v2 训练工程包。"""

from .train import (
    TrainingRunConfig,
    configure_training_runtime,
    has_complete_training_state,
    load_data_progress,
    load_trainer_state,
    resolve_latest_training_checkpoint,
    train,
)
from .losses import compute_training_losses
from .mtp_loss import compute_confidence_loss, compute_draft_loss
from .quantization.qat import (
    FakeQuantize,
    QATLinear,
    disable_qat_for_model,
    enable_qat_for_model,
    replace_linear_with_qat,
)

__all__ = [
    "TrainingRunConfig",
    "configure_training_runtime",
    "has_complete_training_state",
    "load_data_progress",
    "load_trainer_state",
    "resolve_latest_training_checkpoint",
    "train",
    "compute_training_losses",
    "compute_draft_loss",
    "compute_confidence_loss",
    "FakeQuantize",
    "QATLinear",
    "replace_linear_with_qat",
    "enable_qat_for_model",
    "disable_qat_for_model",
]
