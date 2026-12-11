"""量化感知训练（QAT）支持

提供伪量化（Fake Quantization）和 QAT 训练支持。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Literal


class FakeQuantize(nn.Module):
    """伪量化模块

    在前向传播中模拟量化（量化 -> 反量化），但在反向传播中使用
    Straight-Through Estimator (STE)，使梯度可以正常流动。

    用于量化感知训练（QAT），在训练过程中让模型适应量化带来的精度损失。
    """

    def __init__(
        self,
        dtype: Literal['fp8', 'fp4'] = 'fp8',
        per_channel: bool = False,
        enabled: bool = True
    ):
        """初始化伪量化模块

        Args:
            dtype: 量化类型（'fp8' 或 'fp4'）
            per_channel: 是否使用 per-channel scale（仅对 fp8 有效）
            enabled: 是否启用伪量化
        """
        super().__init__()
        self.dtype = dtype
        self.per_channel = per_channel
        self.enabled = enabled

        # 动态范围
        if dtype == 'fp8':
            self.max_val = 448.0
        elif dtype == 'fp4':
            self.max_val = 6.0
        else:
            raise ValueError(f"不支持的量化类型：{dtype}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播

        Args:
            x: 输入张量

        Returns:
            伪量化后的张量（训练时）或原始张量（推理时/禁用时）
        """
        if not self.enabled or not self.training:
            return x

        # 计算 scale
        if self.per_channel and self.dtype == 'fp8':
            # Per-channel: 沿第 0 维（输出通道）
            abs_max = x.abs().amax(dim=tuple(range(1, x.ndim)), keepdim=True)
        else:
            # Per-tensor
            abs_max = x.abs().max()

        # 避免除零
        scale = torch.where(
            abs_max > 0,
            abs_max / self.max_val,
            torch.ones_like(abs_max)
        )

        # 伪量化：量化到目标范围，然后反量化
        # 使用 STE：前向量化，反向直通
        x_scaled = x / (scale + 1e-8)
        x_clamped = torch.clamp(x_scaled, -self.max_val, self.max_val)

        # 模拟量化精度损失（量化到离散值）
        if self.dtype == 'fp8':
            # 修复问题14：FP8 需要真正的离散化，不只是 clamp
            # FP8 E4M3 格式有 256 个离散值，通过 to(float8) -> to(float32) 模拟离散化
            # 使用 detach + 原值实现 STE
            x_fp8 = x_clamped.to(torch.float8_e4m3fn)
            x_quant = x_fp8.to(x.dtype)
            # STE: 前向使用量化值，反向使用原值的梯度
            x_quant = x_clamped + (x_quant - x_clamped).detach()
        elif self.dtype == 'fp4':
            # FP4 只有 16 个离散值，模拟更粗糙的量化
            # 将值映射到 FP4 的 8 个级别（+ 符号位）
            x_quant = self._quantize_to_fp4_levels(x_clamped)

        # 反量化
        x_dequant = x_quant * scale

        return x_dequant

    def _quantize_to_fp4_levels(self, x: torch.Tensor) -> torch.Tensor:
        """将值量化到 FP4 的离散级别

        Args:
            x: 输入张量（已缩放到 [-6, 6] 范围）

        Returns:
            量化到 FP4 级别的张量
        """
        # FP4 值：0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6
        # 使用最近邻量化
        levels = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
            device=x.device,
            dtype=x.dtype
        )

        # 提取符号和绝对值
        signs = torch.sign(x)
        abs_x = x.abs()

        # 找到最近的级别（广播计算）
        # abs_x: [...], levels: [8] -> distances: [..., 8]
        distances = (abs_x.unsqueeze(-1) - levels).abs()
        indices = distances.argmin(dim=-1)

        # 查表获取量化值
        quantized_abs = levels[indices]

        # 恢复符号
        quantized = quantized_abs * signs

        # 修复：实现 STE（Straight-Through Estimator）
        # 前向：使用量化后的离散值
        # 反向：梯度直接传递给输入 x（绕过离散化操作）
        # 实现方式：output = input + (quantized - input).detach()
        # 这样前向得到 quantized，反向 grad_output 直接传给 input
        quantized_ste = x + (quantized - x).detach()

        return quantized_ste

    def extra_repr(self) -> str:
        """额外的表示信息"""
        return (
            f'dtype={self.dtype}, '
            f'per_channel={self.per_channel}, '
            f'enabled={self.enabled}'
        )


class QATLinear(nn.Linear):
    """支持 QAT 的线性层

    在标准 nn.Linear 基础上添加权重伪量化。
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        qat_enabled: bool = False,
        weight_dtype: Literal['fp8', 'fp4'] = 'fp8',
        per_channel: bool = False,
        device=None,
        dtype=None
    ):
        """初始化 QAT 线性层

        Args:
            in_features: 输入特征维度
            out_features: 输出特征维度
            bias: 是否使用 bias
            qat_enabled: 是否启用 QAT
            weight_dtype: 权重量化类型
            per_channel: 是否使用 per-channel scale
            device: 设备
            dtype: 数据类型
        """
        super().__init__(in_features, out_features, bias, device, dtype)

        self.qat_enabled = qat_enabled
        self.weight_dtype = weight_dtype
        self.per_channel = per_channel  # 保存 per_channel 属性供 enable_qat 使用

        if qat_enabled:
            self.fake_quant = FakeQuantize(
                dtype=weight_dtype,
                per_channel=per_channel,
                enabled=True
            )
        else:
            self.fake_quant = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播

        Args:
            x: 输入张量 [..., in_features]

        Returns:
            输出张量 [..., out_features]
        """
        weight = self.weight

        # 训练时应用伪量化
        if self.qat_enabled and self.training and self.fake_quant is not None:
            weight = self.fake_quant(weight)

        return F.linear(x, weight, self.bias)

    def enable_qat(self):
        """启用 QAT"""
        self.qat_enabled = True

        # 修复：如果 fake_quant 为 None（初始化时 qat_enabled=False），需要创建它
        if self.fake_quant is None:
            self.fake_quant = FakeQuantize(
                dtype=self.weight_dtype,
                per_channel=self.per_channel,
                enabled=True
            )
        else:
            self.fake_quant.enabled = True

    def disable_qat(self):
        """禁用 QAT"""
        self.qat_enabled = False
        if self.fake_quant is not None:
            self.fake_quant.enabled = False

    def extra_repr(self) -> str:
        """额外的表示信息"""
        base_repr = super().extra_repr()
        return f'{base_repr}, qat_enabled={self.qat_enabled}'


def replace_linear_with_qat(
    model: nn.Module,
    qat_enabled: bool = True,
    weight_dtype: Literal['fp8', 'fp4'] = 'fp8',
    per_channel: bool = False,
    exclude_names: tuple[str, ...] = (),
    _parent_name: str = ""  # 内部参数：用于递归时跟踪完整路径
) -> nn.Module:
    """递归替换模型中的所有 nn.Linear 为 QATLinear

    注意：此函数会检测并保持权重共享关系（如 embedding 和 lm_head 的权重绑定）

    Args:
        model: 要处理的模型
        qat_enabled: 是否启用 QAT
        weight_dtype: 权重量化类型
        per_channel: 是否使用 per-channel scale
        exclude_names: 要排除的模块名称前缀元组
        _parent_name: （内部参数）父模块路径，用于递归构建完整名称

    Returns:
        替换后的模型（原地修改）
    """
    # 第一步：收集所有权重共享关系（仅在顶层调用时执行）
    # 修复问题9：使用完整路径名称跟踪共享关系，支持跨层级的权重绑定
    if _parent_name == "":
        # 顶层调用：收集全模型的权重共享关系
        weight_sharing_map = {}  # data_ptr -> (第一个模块的完整名称, 权重 Parameter)
        shared_weights = {}  # 模块完整名称 -> (共享源模块完整名称, 共享的权重 Parameter)

        # 先扫描所有 Embedding 模块，记录其权重
        for name, module in model.named_modules():
            if isinstance(module, nn.Embedding):
                weight_ptr = module.weight.data_ptr()
                if weight_ptr not in weight_sharing_map:
                    weight_sharing_map[weight_ptr] = (name, module.weight)

        # 再扫描所有 Linear 模块，检测共享关系
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                weight_ptr = module.weight.data_ptr()
                if weight_ptr in weight_sharing_map:
                    # 发现权重共享（可能与 Embedding 或另一个 Linear 共享）
                    first_module_name, first_weight = weight_sharing_map[weight_ptr]
                    shared_weights[name] = (first_module_name, first_weight)
                else:
                    weight_sharing_map[weight_ptr] = (name, module.weight)

        # 将共享关系存储在模型上，供递归调用使用
        model._qat_shared_weights = shared_weights
        model._qat_replaced_modules = {}  # 完整名称 -> 新的 QATLinear
    else:
        # 递归调用：从顶层模型获取共享关系
        # 通过向上遍历找到根模型（假设从根开始调用）
        # 这里简化处理：如果是递归调用，假设已在顶层设置好
        pass

    # 第二步：替换模块
    # 修复问题9：使用完整路径名称，正确处理递归替换中的权重共享
    shared_weights = getattr(model, '_qat_shared_weights', {})
    replaced_modules = getattr(model, '_qat_replaced_modules', {})

    for name, module in list(model.named_children()):
        # 构建完整路径名称
        full_name = f"{_parent_name}.{name}" if _parent_name else name

        # 检查是否应该排除
        should_exclude = any(full_name.startswith(prefix) for prefix in exclude_names)

        if isinstance(module, nn.Linear) and not isinstance(module, QATLinear) and not should_exclude:
            # 创建 QATLinear
            qat_linear = QATLinear(
                in_features=module.in_features,
                out_features=module.out_features,
                bias=module.bias is not None,
                qat_enabled=qat_enabled,
                weight_dtype=weight_dtype,
                per_channel=per_channel,
                device=module.weight.device,
                dtype=module.weight.dtype
            )

            # 检查此模块是否共享权重
            if full_name in shared_weights:
                # 此模块与其他模块共享权重
                first_module_name, shared_weight = shared_weights[full_name]
                # 查找第一个模块对应的新 QATLinear
                if first_module_name in replaced_modules:
                    # 第一个模块已替换为 QATLinear，共享其权重 Parameter
                    qat_linear.weight = replaced_modules[first_module_name].weight
                else:
                    # 第一个模块还未替换（可能是 Embedding 或还未遍历到的 Linear）
                    # 直接使用原始的共享权重 Parameter（不复制数据）
                    qat_linear.weight = shared_weight
            else:
                # 正常复制权重
                qat_linear.weight.data.copy_(module.weight.data)

            # 复制 bias
            if module.bias is not None:
                qat_linear.bias.data.copy_(module.bias.data)

            # 替换模块
            setattr(model, name, qat_linear)
            replaced_modules[full_name] = qat_linear

        elif len(list(module.children())) > 0:
            # 递归处理子模块
            # 共享映射和已替换模块表必须沿递归路径传递，否则子模块读取不到
            # 根模型收集的完整名称映射，会重新创建一份权重 Parameter。
            module._qat_shared_weights = shared_weights
            module._qat_replaced_modules = replaced_modules
            replace_linear_with_qat(
                module,
                qat_enabled=qat_enabled,
                weight_dtype=weight_dtype,
                per_channel=per_channel,
                exclude_names=exclude_names,
                _parent_name=full_name  # 传递完整路径
            )

    # 清理临时属性（仅在顶层调用时）
    if _parent_name == "":
        # 递归节点上的临时引用不参与 state_dict，统一清理。
        for child in model.modules():
            if child is model:
                continue
            for attr in ("_qat_shared_weights", "_qat_replaced_modules"):
                if hasattr(child, attr):
                    delattr(child, attr)
        if hasattr(model, '_qat_shared_weights'):
            delattr(model, '_qat_shared_weights')
        if hasattr(model, '_qat_replaced_modules'):
            delattr(model, '_qat_replaced_modules')

    return model


def enable_qat_for_model(model: nn.Module):
    """启用模型中所有 QATLinear 的 QAT

    Args:
        model: 模型
    """
    for module in model.modules():
        if isinstance(module, QATLinear):
            module.enable_qat()


def disable_qat_for_model(model: nn.Module):
    """禁用模型中所有 QATLinear 的 QAT

    Args:
        model: 模型
    """
    for module in model.modules():
        if isinstance(module, QATLinear):
            module.disable_qat()
