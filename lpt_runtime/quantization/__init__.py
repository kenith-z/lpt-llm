"""FP8/FP4 量化工具模块

提供 FP8 (float8_e4m3fn) 激活量化和 FP4 KV cache 量化的基础设施。

PagedKVCache 写入时保存打包的 K/V 和各自的分组 scale，读取时恢复页的原始 dtype。
"""

import torch


def is_fp8_available() -> bool:
    """检查当前 PyTorch 是否支持 FP8。

    Returns:
        bool: True 如果支持 float8_e4m3fn
    """
    return hasattr(torch, 'float8_e4m3fn')


def cast_to_fp8(tensor: torch.Tensor, scale: float | None = None) -> tuple[torch.Tensor, float]:
    """将张量转换为 FP8 (E4M3) 格式。

    使用 per-tensor scale 进行量化。FP8 E4M3 格式：
    - 1 bit 符号
    - 4 bits 指数
    - 3 bits 尾数
    - 动态范围：约 [-448, 448]

    Args:
        tensor: 输入张量（FP32/BF16/FP16）
        scale: 可选的预计算 scale，None 时自动计算

    Returns:
        fp8_tensor: FP8 量化后的张量
        scale: 使用的 scale 值
    """
    # 计算 per-tensor scale
    if scale is None:
        # FP8 E4M3 最大值约为 448
        abs_max = tensor.abs().max().item()
        if abs_max == 0:
            scale = 1.0
        else:
            scale = abs_max / 448.0

    # 量化：scaled_tensor = tensor / scale, 然后转为 FP8
    scaled_tensor = tensor / scale
    fp8_tensor = scaled_tensor.to(torch.float8_e4m3fn)

    return fp8_tensor, scale


def cast_from_fp8(fp8_tensor: torch.Tensor, scale: float, target_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """从 FP8 恢复到高精度格式。

    Args:
        fp8_tensor: FP8 格式的张量
        scale: 量化时使用的 scale
        target_dtype: 目标数据类型（默认 FP32）

    Returns:
        tensor: 恢复后的高精度张量
    """
    # 反量化：tensor = fp8_tensor * scale
    fp32_tensor = fp8_tensor.to(target_dtype)
    return fp32_tensor * scale


def quantize_activation_fp8(activation: torch.Tensor) -> tuple[torch.Tensor, float]:
    """激活量化的便捷接口。

    Args:
        activation: 激活张量

    Returns:
        quantized_activation: FP8 量化后的激活
        scale: 量化 scale
    """
    return cast_to_fp8(activation)


def dequantize_activation_fp8(
    quantized_activation: torch.Tensor,
    scale: float,
    target_dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """激活反量化的便捷接口。

    Args:
        quantized_activation: FP8 量化的激活
        scale: 量化 scale
        target_dtype: 目标数据类型（默认 BF16）

    Returns:
        activation: 反量化后的激活
    """
    return cast_from_fp8(quantized_activation, scale, target_dtype)


# ========== FP4 KV Cache 量化 ==========

# FP4 值映射表：使用对称的 8 个非零值 + 0
# 符号位单独处理，这里只存储正值
_FP4_VALUES = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def quantize_fp4(
    tensor: torch.Tensor,
    group_size: int = 128
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP4 量化（使用 int8 存储，2 个 FP4 值打包为 1 个 int8）

    FP4 格式（简化）：
    - 1 bit 符号
    - 3 bits 值索引（8 个值：0, 0.5, 1, 1.5, 2, 3, 4, 6）
    - 动态范围：[-6, 6]

    使用 per-group scale 提高精度。

    Args:
        tensor: 输入张量 [..., hidden]，最后一维会被量化
        group_size: 分组大小（per-group scale）

    Returns:
        packed_tensor: [..., ceil(hidden/2)] int8 打包的 FP4
        scales: [..., hidden//group_size] 分组缩放系数，至少使用 FP32
    """
    original_shape = tensor.shape
    hidden = original_shape[-1]

    if hidden % group_size != 0:
        raise ValueError(f"hidden 维度 ({hidden}) 必须是 group_size ({group_size}) 的整数倍")

    # Reshape 为 [..., n_groups, group_size]
    n_groups = hidden // group_size
    prefix_shape = original_shape[:-1]
    # FP16 中 65504 / 6 会向上舍入，而次正规数除以 6 可能直接变零。
    # 低精度页使用 FP32 缩放和选码，scale 保持工作精度直到读页。
    work_dtype = torch.promote_types(tensor.dtype, torch.float32)
    tensor_grouped = tensor.to(work_dtype).reshape(*prefix_shape, n_groups, group_size)

    # 计算 per-group scale
    abs_max = tensor_grouped.abs().max(dim=-1, keepdim=True)[0]  # [..., n_groups, 1]
    # 对 FP32/FP64 最小次正规数组，scale 本身也必须是可表示的正数。
    limits = torch.finfo(work_dtype)
    scales = torch.where(
        abs_max > 0,
        (abs_max / 6.0).clamp_min(limits.tiny * limits.eps),
        torch.ones_like(abs_max)
    ).squeeze(-1)  # [..., n_groups]

    # 量化到 scaled space
    tensor_scaled = tensor_grouped / scales.unsqueeze(-1)  # [..., n_groups, group_size]

    # Flatten 回 [..., hidden]
    tensor_scaled_flat = tensor_scaled.view(*prefix_shape, hidden)

    # 量化到最近的 FP4 值
    # 使用符号和绝对值分别处理
    signs = torch.sign(tensor_scaled_flat)  # [..., hidden]
    abs_vals = tensor_scaled_flat.abs()  # [..., hidden]

    # 找到最近的 FP4 值索引（0-7）
    fp4_values = _FP4_VALUES.to(tensor.device)

    # 广播计算距离：abs_vals[..., :, None] - fp4_values[None, ...]
    # 结果形状：[..., hidden, 8]
    distances = (abs_vals.unsqueeze(-1) - fp4_values).abs()
    indices = distances.argmin(dim=-1)  # [..., hidden]

    # 应用符号：正数保持索引，负数使用负索引（用补码表示）
    # 使用 int8 存储：0-7 表示正值，-1 到 -7 表示负值（0 的符号忽略）
    tensor_int8 = torch.where(
        signs >= 0,
        indices.to(torch.int8),
        -indices.to(torch.int8)
    )

    # 打包：2 个 FP4 值（int8）打包到 1 个 int8
    # 低 4 位存储偶数位置，高 4 位存储奇数位置
    # 奇数组宽保留最后一个低半字节，高半字节填零，不增加 scale 组。
    if hidden % 2:
        tensor_int8 = torch.nn.functional.pad(tensor_int8, (0, 1))
    even_vals = tensor_int8[..., 0::2]  # [..., ceil(hidden/2)]
    odd_vals = tensor_int8[..., 1::2]   # [..., ceil(hidden/2)]

    # 打包：注意需要处理负数的符号扩展
    # 将 int8 映射到 0-15 范围（4 bits）
    even_packed = (even_vals & 0x0F).to(torch.uint8)
    odd_packed = (odd_vals & 0x0F).to(torch.uint8)
    packed_tensor = (odd_packed << 4) | even_packed
    packed_tensor = packed_tensor.to(torch.int8)  # 转回 int8

    return packed_tensor, scales


def dequantize_fp4(
    packed_tensor: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 128,
    target_dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """FP4 反量化

    Args:
        packed_tensor: [..., ceil(hidden/2)] int8 打包的 FP4
        scales: [..., hidden//group_size] 分组缩放系数，至少使用 FP32
        group_size: 分组大小
        target_dtype: 目标数据类型

    Returns:
        tensor: [..., hidden] 反量化后的张量
    """
    packed_shape = packed_tensor.shape
    hidden_half = packed_shape[-1]
    hidden = scales.size(-1) * group_size
    prefix_shape = packed_shape[:-1]

    n_groups = hidden // group_size

    # 解包
    packed_uint8 = packed_tensor.to(torch.uint8)
    even_packed = (packed_uint8 & 0x0F).to(torch.int8)
    odd_packed = ((packed_uint8 >> 4) & 0x0F).to(torch.int8)

    # 恢复符号：如果值 >= 8，则是负数（需要符号扩展）
    even_vals = torch.where(even_packed >= 8, even_packed - 16, even_packed)
    odd_vals = torch.where(odd_packed >= 8, odd_packed - 16, odd_packed)

    # 交错拼接回 [..., hidden]
    tensor_int8 = torch.empty(*prefix_shape, hidden_half * 2, dtype=torch.int8, device=packed_tensor.device)
    tensor_int8[..., 0::2] = even_vals
    tensor_int8[..., 1::2] = odd_vals
    tensor_int8 = tensor_int8[..., :hidden]

    # 映射回浮点值
    fp4_values = _FP4_VALUES.to(packed_tensor.device)
    signs = torch.sign(tensor_int8.to(torch.float32))  # 提取符号
    indices = tensor_int8.abs()  # 绝对值索引

    # 使用索引查找 FP4 值
    tensor_float = fp4_values[indices.long()] * signs  # [..., hidden]

    # Reshape 并应用 scale
    tensor_grouped = tensor_float.view(*prefix_shape, n_groups, group_size)
    tensor_scaled = tensor_grouped * scales.unsqueeze(-1)

    # Flatten 回原始形状
    # 分组峰值本可由原 dtype 表示；scale 舍入后乘回 6 可能越过最大有限值。
    limit = min(torch.finfo(target_dtype).max, torch.finfo(tensor_scaled.dtype).max)
    return tensor_scaled.clamp_(min=-limit, max=limit).reshape(*prefix_shape, hidden).to(target_dtype)


# 导出公共 API
__all__ = [
    'is_fp8_available',
    'cast_to_fp8',
    'cast_from_fp8',
    'quantize_activation_fp8',
    'dequantize_activation_fp8',
    'quantize_fp4',
    'dequantize_fp4',
]
