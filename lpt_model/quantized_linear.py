"""FP8 量化线性层

提供与标准 nn.Linear 兼容的 FP8 量化线性层实现。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from lpt_runtime.quantization.weight_quant import FP8WeightQuantizer, dequantize_fp8_weight


class QuantizedLinear(nn.Module):
    """FP8 量化的线性层

    支持：
    - FP8 权重存储（节省 50% 内存）
    - 动态反量化计算
    - 与标准 nn.Linear 接口兼容
    - Per-tensor 或 per-channel scale

    前向传播时，权重会先反量化到计算 dtype（如 BF16），然后执行标准线性运算。
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        quant_mode: str = 'static',
        per_channel: bool = False,
        device=None,
        dtype=None
    ):
        """初始化量化线性层

        Args:
            in_features: 输入特征维度
            out_features: 输出特征维度
            bias: 是否使用 bias
            quant_mode: 量化模式（'static' 或 'dynamic'）
            per_channel: 是否使用 per-channel scale
            device: 设备
            dtype: 数据类型（用于 bias 和 scale）
        """
        factory_kwargs = {'device': device, 'dtype': dtype}
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.quant_mode = quant_mode
        self.per_channel = per_channel

        # 权重存储为 FP8（使用 buffer 而非 Parameter，因为 FP8 不支持梯度）
        # 修复：初始化为占位张量而非 None，避免 state_dict 恢复失败
        self.register_buffer(
            'weight_fp8',
            torch.empty((out_features, in_features), dtype=torch.float8_e4m3fn, device=device)
        )

        # Scale 存储为 FP32（per-channel 时是 [out_features]，per-tensor 时是标量）
        # 修复：初始化为占位张量而非 None
        if per_channel:
            scale_shape = (out_features,)
        else:
            scale_shape = ()
        self.register_buffer(
            'weight_scale',
            torch.ones(scale_shape, dtype=torch.float32, device=device)
        )

        # Bias 仍使用高精度（FP32 或 BF16）
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, **factory_kwargs))
        else:
            self.register_parameter('bias', None)

        # 标记权重是否已初始化（from_float 会设为 True）
        # 修复问题8：将 _weight_initialized 注册为 buffer，使其能够被保存和恢复
        self.register_buffer(
            '_weight_initialized',
            torch.tensor(False, dtype=torch.bool)
        )

    @property
    def weight(self) -> torch.Tensor:
        """兼容性属性：返回反量化后的权重

        修复问题：外部代码可能访问 layer.weight.device 等属性
        注意：这会在每次访问时反量化，仅用于兼容性，不应在热路径中使用
        """
        return dequantize_fp8_weight(self.weight_fp8, self.weight_scale, torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播

        Args:
            x: 输入张量 [..., in_features]

        Returns:
            输出张量 [..., out_features]
        """
        weight = dequantize_fp8_weight(self.weight_fp8, self.weight_scale, x.dtype)
        bias = self.bias
        if bias is not None and bias.dtype != x.dtype:
            bias = bias.to(dtype=x.dtype)
        return F.linear(x, weight, bias)

    @staticmethod
    def from_float(
        module: nn.Linear,
        quant_mode: str = 'static',
        per_channel: bool = False
    ) -> QuantizedLinear:
        """从标准线性层转换为量化线性层

        Args:
            module: 标准 nn.Linear 模块
            quant_mode: 量化模式
            per_channel: 是否使用 per-channel scale

        Returns:
            量化后的 QuantizedLinear 模块
        """
        # 创建量化线性层
        qlinear = QuantizedLinear(
            in_features=module.in_features,
            out_features=module.out_features,
            bias=module.bias is not None,
            quant_mode=quant_mode,
            per_channel=per_channel,
            device=module.weight.device,
            dtype=module.weight.dtype
        )

        # 量化权重
        quantizer = FP8WeightQuantizer(mode=quant_mode, per_channel=per_channel)
        weight_fp8 = quantizer.quantize_weight(module.weight.data, 'weight')

        # 设置量化权重和 scale
        qlinear.weight_fp8 = weight_fp8
        qlinear.weight_scale = quantizer.get_scale('weight')
        # 修复问题8：_weight_initialized 现在是 buffer，需要用 fill_ 或 copy_ 设置值
        qlinear._weight_initialized.fill_(True)

        # 复制 bias
        if module.bias is not None:
            qlinear.bias.data.copy_(module.bias.data)

        return qlinear

    def to_float(self) -> nn.Linear:
        """转换回标准线性层（反量化）

        Returns:
            标准 nn.Linear 模块
        """
        # 确定目标 dtype（使用 bias 的 dtype 或 bfloat16）
        target_dtype = self.bias.dtype if self.bias is not None else torch.bfloat16

        # 创建标准线性层
        linear = nn.Linear(
            in_features=self.in_features,
            out_features=self.out_features,
            bias=self.bias is not None,
            device=self.weight_fp8.device,
            dtype=target_dtype
        )

        linear.weight.data.copy_(self.weight)

        # 复制 bias
        if self.bias is not None:
            linear.bias.data.copy_(self.bias.data)

        return linear

    def _apply(self, fn, recurse=True):
        """覆盖 _apply 以处理 .to() 调用

        修复问题11：保护 weight_scale 不被 dtype 转换导致精度损失（如 FP32 -> FP16 下溢）
        修复问题15：接受 recurse 参数以兼容 PyTorch 标准接口
        修复原有问题：保护 weight_fp8 不被 dtype 转换影响

        Args:
            fn: 应用的函数（通常是设备或dtype转换）
            recurse: 是否递归应用到子模块（PyTorch 标准参数）
        """
        # 检查权重是否已初始化（在调用父类之前检查）
        was_initialized = self._weight_initialized.item()

        # 如果已初始化，保存原始权重和 scale
        if was_initialized:
            original_weight_fp8 = self.weight_fp8.clone()
            original_weight_scale = self.weight_scale.clone()
            original_device = self.weight_fp8.device

        # 调用父类 _apply（会处理所有 buffer 和 parameter）
        super()._apply(fn, recurse=recurse)

        # 如果权重已初始化，恢复 FP8 权重和 FP32 scale（防止被转换为其他 dtype）
        if was_initialized:
            # 只允许设备迁移，不允许 dtype 转换
            if self.weight_fp8.dtype != torch.float8_e4m3fn:
                # dtype 被改变了，恢复为 FP8（应用设备迁移）
                device = self.weight_fp8.device
                self.weight_fp8 = original_weight_fp8.to(device=device)

            # 修复问题11：保护 weight_scale 始终保持 FP32 精度
            # scale 值可能非常小（如 1e-9），转换到 FP16 会下溢为 0
            if self.weight_scale.dtype != torch.float32:
                # dtype 被改变了，恢复为 FP32（应用设备迁移）
                device = self.weight_scale.device
                self.weight_scale = original_weight_scale.to(device=device, dtype=torch.float32)

        return self

    def extra_repr(self) -> str:
        """额外的表示信息"""
        return (
            f'in_features={self.in_features}, '
            f'out_features={self.out_features}, '
            f'bias={self.bias is not None}, '
            f'quant_mode={self.quant_mode}, '
            f'per_channel={self.per_channel}'
        )


def replace_linear_with_quantized(
    model: nn.Module,
    quant_mode: str = 'static',
    per_channel: bool = False,
    exclude_names: Optional[tuple[str, ...]] = None
) -> nn.Module:
    """转换尚未量化的线性层，保留与词嵌入绑定的输出投影。

    Args:
        model: 要处理的模型
        quant_mode: 量化模式
        per_channel: 是否使用 per-channel scale
        exclude_names: 要排除的模块名称前缀元组

    Returns:
        替换后的模型（原地修改）
    """
    if exclude_names is None:
        exclude_names = ()

    # LPTV2 的 lm_head 与 token_embedding 共享同一 Parameter。量化 lm_head
    # 会把共享关系拆成独立的 FP8 副本，因此保留 tied lm_head 原模块。
    tied_embedding_weight = None
    token_embedding = getattr(model, "token_embedding", None)
    if token_embedding is not None:
        tied_embedding_weight = getattr(token_embedding, "weight", None)

    # 遍历所有子模块
    for name, module in list(model.named_children()):
        # 检查是否应该排除
        should_exclude = any(name.startswith(prefix) for prefix in exclude_names)

        is_tied_lm_head = (
            name == "lm_head"
            and tied_embedding_weight is not None
            and getattr(module, "weight", None) is tied_embedding_weight
        )
        if isinstance(module, nn.Linear) and not should_exclude and not is_tied_lm_head:
            # 转换为量化线性层
            qlinear = QuantizedLinear.from_float(
                module,
                quant_mode=quant_mode,
                per_channel=per_channel
            )
            setattr(model, name, qlinear)
        elif len(list(module.children())) > 0:
            # 递归处理子模块
            replace_linear_with_quantized(
                module,
                quant_mode=quant_mode,
                per_channel=per_channel,
                exclude_names=exclude_names
            )

    return model
