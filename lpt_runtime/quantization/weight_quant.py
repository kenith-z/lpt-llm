"""FP8 权重量化器

支持静态量化和动态量化，可选择 per-tensor 或 per-channel scale。
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Dict, Optional


def dequantize_fp8_weight(weight_fp8, scale, target_dtype):
    """先在 FP32 恢复权重幅度，再转换为矩阵乘法的输入精度。"""
    weight = weight_fp8.float()
    scale = scale.to(device=weight.device, dtype=torch.float32)
    # 逐通道缩放沿输出维广播，逐张量缩放直接使用标量。
    if scale.ndim:
        scale = scale.view(-1, *([1] * (weight.ndim - 1)))
    return (weight * scale).to(target_dtype)


class FP8WeightQuantizer:
    """FP8 权重量化器

    支持：
    - 静态量化（训练后量化，PTQ）
    - 动态量化（运行时量化）
    - Per-tensor scale（整个张量共享一个 scale）
    - Per-channel scale（每个输出通道一个 scale）

    FP8 格式：torch.float8_e4m3fn
    - 动态范围：[-448, 448]
    - 适用于权重和激活
    """

    def __init__(self, mode: str = 'static', per_channel: bool = False):
        """初始化量化器

        Args:
            mode: 量化模式，'static' 或 'dynamic'
            per_channel: 是否使用 per-channel scale
        """
        if mode not in ('static', 'dynamic'):
            raise ValueError(f"mode 必须是 'static' 或 'dynamic'，当前值：{mode}")

        self.mode = mode
        self.per_channel = per_channel
        self.scales: Dict[str, torch.Tensor] = {}  # 存储每个权重的 scale

    def quantize_weight(
        self,
        weight: torch.Tensor,
        name: str
    ) -> torch.Tensor:
        """量化权重到 FP8

        Args:
            weight: 原始权重张量 [out_features, in_features] 或更高维
            name: 权重名称，用于存储 scale

        Returns:
            量化后的 FP8 权重
        """
        # FP16 能表示的小权重除以 448 后可能下溢；缩放与归一化均用 FP32。
        weight = weight.float()
        if self.per_channel:
            abs_max = weight.reshape(weight.size(0), -1).abs().amax(dim=1)
        else:
            abs_max = weight.abs().amax()
        scale = abs_max / 448.0
        # FP32 最小次正规数除以 448 会舍入为零。保留一个正的最小
        # scale，使该通道仍能编码并在 FP32 反量化时恢复原值。
        minimum_positive = torch.nextafter(torch.zeros_like(scale), torch.ones_like(scale))
        scale = torch.where((abs_max > 0) & (scale == 0), minimum_positive, scale)
        # 次正规 scale 的向下舍入既可能得到零，也可能把最大权重推到 FP8 范围之外。
        # 此时取下一个可表示的 scale，使整个通道仍能使用有限 FP8 编码。
        rounded_down = (scale < torch.finfo(scale.dtype).tiny) & (scale * 448.0 < abs_max)
        scale = torch.where(rounded_down, torch.nextafter(scale, abs_max), scale)
        scale = torch.where(abs_max == 0, torch.ones_like(scale), scale)
        self.scales[name] = scale
        if self.per_channel:
            scale = scale.view(-1, *([1] * (weight.ndim - 1)))
        return (weight / scale).to(torch.float8_e4m3fn)

    def dequantize_weight(
        self,
        weight_fp8: torch.Tensor,
        name: str,
        target_dtype: torch.dtype = torch.bfloat16
    ) -> torch.Tensor:
        """反量化 FP8 权重

        Args:
            weight_fp8: FP8 量化权重
            name: 权重名称，用于查找 scale
            target_dtype: 目标数据类型

        Returns:
            反量化后的权重
        """
        if name not in self.scales:
            raise ValueError(f"未找到权重 '{name}' 的 scale，请先调用 quantize_weight")

        return dequantize_fp8_weight(weight_fp8, self.scales[name], target_dtype)

    def get_scale(self, name: str) -> Optional[torch.Tensor]:
        """获取指定权重的 scale

        Args:
            name: 权重名称

        Returns:
            scale 张量，如果不存在返回 None
        """
        return self.scales.get(name)

    def save_scales(self, path: str):
        """保存所有 scale 到文件

        Args:
            path: 保存路径
        """
        torch.save({
            'mode': self.mode,
            'per_channel': self.per_channel,
            'scales': self.scales,
        }, path)

    def load_scales(self, path: str):
        """从文件加载 scale

        Args:
            path: 文件路径
        """
        checkpoint = torch.load(path, map_location='cpu')

        # 验证模式一致
        if checkpoint['mode'] != self.mode:
            raise ValueError(
                f"量化模式不匹配：当前 {self.mode}，文件 {checkpoint['mode']}"
            )
        if checkpoint['per_channel'] != self.per_channel:
            raise ValueError(
                f"per_channel 设置不匹配：当前 {self.per_channel}，文件 {checkpoint['per_channel']}"
            )

        self.scales = checkpoint['scales']


def quantize_model_weights(
    model: nn.Module,
    mode: str = 'static',
    per_channel: bool = False,
    exclude_modules: Optional[tuple] = None
) -> tuple[FP8WeightQuantizer, dict[str, torch.Tensor]]:
    """导出线性层的 FP8 权重和缩放系数，保留原模型参数。

    需要原地替换推理模块时使用 lpt_model.quantized_linear.replace_linear_with_quantized。

    Args:
        model: 要量化的模型
        mode: 量化模式
        per_channel: 是否使用 per-channel scale
        exclude_modules: 要排除的模块类型元组

    Returns:
        (quantizer, quantized_weights):
            - quantizer: 量化器实例，包含所有 scale 信息
            - quantized_weights: 字典，键为 "{module_name}.weight"，值为量化后的 FP8 张量
    """
    if exclude_modules is None:
        exclude_modules = ()

    quantizer = FP8WeightQuantizer(mode=mode, per_channel=per_channel)
    quantized_weights = {}

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and not isinstance(module, exclude_modules):
            weight_name = f"{name}.weight"
            quantized_weights[weight_name] = quantizer.quantize_weight(module.weight.detach(), weight_name)

    return quantizer, quantized_weights
