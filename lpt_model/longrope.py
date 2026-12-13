# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
"""LongRoPE 官方 rotary 组件的本地封装。

本文件保留原始 LongRoPE 实现的核心公式，供 `position_encoding.py` 适配到
LPT v2 的 LongRoPE2 训练/推理策略。项目侧新增注释只解释接入边界：
- LPT 路径使用显式 position_ids，兼容 sequence packing。
- dynamic/mixed 类只影响 RoPE 频率表，不修改 checkpoint 权重。
"""

import math
import torch



class LongRoPEScaledRotaryEmbedding(torch.nn.Module):
    """
    LongRoPE Scaled Rotary Positional Encoding class for LPT-like model.

    Args:
        dim (int): Head dimension.
        rescale_factors (list): List of rescale factors for each dimension.
        scale (float, optional): Length scale for code compatibility.
        max_position_embeddings (int, optional): Maximum number of position embeddings (after scaled).
        original_max_position_embeddings (int, optional): Original maximum number of position embeddings (before scaled).
        base (int, optional): Base value for the positional encoding. Defaults to 10000.
        magnitude_scaling_policy (str, optional): Attention temperature scaling function. Defaults to "su".
        device (torch.device, optional): Device on which to create the embedding. Defaults to None.
    """

    def __init__(
        self,
        dim,
        rescale_factors,
        scale=1.0,
        max_position_embeddings=4096,
        original_max_position_embeddings=4096,
        base=10000,
        magnitude_scaling_policy="su",
        model_type="LPT",
        mscale_factors=None,
        device=None,
        beta_fast=32.0,
        beta_slow=1.0,
        yarn_attention_factor=None,
    ):
        """初始化 LongRoPE 频率缩放表与 magnitude scaling。"""
        super().__init__()

        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.original_max_position_embeddings = original_max_position_embeddings
        self.base = base
        self.beta_fast = beta_fast
        self.beta_slow = beta_slow
        self.yarn_attention_factor = yarn_attention_factor

        if magnitude_scaling_policy == "su":
            calc_mscale = self._calc_mscale_su
        elif magnitude_scaling_policy == "yarn":
            calc_mscale = self._calc_mscale_yarn
        else:
            calc_mscale = lambda scale: float(magnitude_scaling_policy)
        if mscale_factors is None:
            self.mscale = calc_mscale(self.max_position_embeddings / self.original_max_position_embeddings)
        else:
            self.mscale = torch.tensor([*mscale_factors, *mscale_factors], dtype=torch.float32, device=device)

        self.rescale_factors = torch.tensor(rescale_factors, dtype=torch.float32, device=device)
        # 静态反频率按计算设备生成，独立于模型精度，避免随模型转成半精度。
        self._fixed_inv_freq = None

        self.forward = {"LPT": self._forward_LPT, "mistral": self._forward_mistral}[model_type]
        if model_type == "mistral":
            self.register_buffer("inv_freq", self._calc_inv_freq(max_position_embeddings, device))

    def _calc_mscale_su(self, scale):
        """SU 策略的 attention magnitude scaling。"""
        if scale <= 1.0:
            return 1.0
        return math.sqrt(1 + math.log(scale) / math.log(self.original_max_position_embeddings))

    def _calc_mscale_yarn(self, scale):
        """YaRN 策略的 attention magnitude scaling。

        使用 yarn_attention_factor 调整缩放强度。
        参考：https://arxiv.org/abs/2309.00071
        """
        if scale <= 1.0:
            return 1.0
        # 基础 mscale 计算
        base_mscale = 0.1 * math.log(scale) + 1.0
        # 应用 attention_factor（如果提供）
        if self.yarn_attention_factor is not None:
            # attention_factor 用于调整 attention 温度
            # 更大的 factor 意味着更强的缩放
            return base_mscale * self.yarn_attention_factor
        return base_mscale

    def _calc_inv_freq(self, seq_len, device):
        """按 rescale_factors 和 YaRN NTK-aware 插值计算 RoPE 反频率。

        边界情况：
        - dim < 4 时不使用 NTK 缩放（避免除零和数值不稳定）
        - beta_fast == beta_slow 时直接使用 rescale_factors
        """
        if self._fixed_inv_freq is not None and self._fixed_inv_freq.device == device:
            return self._fixed_inv_freq
        rescale_factors = self.rescale_factors.to(device)
        exponent = torch.arange(0, self.dim, 2, dtype=torch.float32, device=device) / self.dim

        # YaRN NTK-aware 插值
        # 参考：https://arxiv.org/abs/2309.00071
        if self.beta_fast != self.beta_slow and self.dim >= 4:
            # 计算每个维度的频率
            freq = 1.0 / (self.base ** exponent)

            # 计算 low 和 high 频率边界
            freq_low = 1.0 / (self.base ** (self.beta_slow / self.dim))
            freq_high = 1.0 / (self.base ** (self.beta_fast / self.dim))

            # 计算插值系数
            scale = self.max_position_embeddings / self.original_max_position_embeddings

            # 对于每个维度，根据频率范围选择缩放策略
            # freq < freq_high: 使用 NTK 缩放（高频）
            # freq_high <= freq <= freq_low: 线性插值
            # freq > freq_low: 使用 rescale_factors（低频）

            interpolation_range = torch.clamp(
                (freq - freq_high) / (freq_low - freq_high),
                min=0.0,
                max=1.0
            )

            # NTK 缩放基础：base * scale^(dim/(dim-2))
            # 使用 max(dim-2, 1) 避免除零
            ntk_exponent = self.dim / max(self.dim - 2, 1.0)
            ntk_base = self.base * (scale ** ntk_exponent)
            ntk_freq = 1.0 / (ntk_base ** exponent)

            # 线性插值：高频用 NTK，低频用 rescale_factors
            inv_freq = ntk_freq * (1 - interpolation_range) + (1.0 / (rescale_factors * (self.base ** exponent))) * interpolation_range
        else:
            # 不使用 YaRN 插值，直接使用 rescale_factors
            # dim < 4 或 beta_fast == beta_slow 时走此分支
            inv_freq = 1.0 / (rescale_factors * (self.base ** exponent))

        self._fixed_inv_freq = inv_freq
        return inv_freq

    @torch.no_grad()
    def _forward_mistral(self, x, seq_len=None):
        """兼容 Mistral 形态的 RoPE cos/sin 生成。"""
        seq_len = x.shape[-2] if seq_len is None else seq_len
        t = torch.arange(seq_len, device=x.device, dtype=torch.float32)
        inv_freq = self.inv_freq.to(x.device)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return (emb.cos() * self.mscale).to(x.dtype), (emb.sin() * self.mscale).to(x.dtype)

    @torch.no_grad()
    def rotary_pairs(self, x, position_ids, seq_len=None):
        """每个旋转对只生成一组系数，供两半通道及所有注意力头共享。"""
        seq_len = x.shape[-2] if seq_len is None else seq_len
        inv_freq = self._calc_inv_freq(seq_len, x.device)
        # 长窗位置在 BF16 中会丢失低位，先用 FP32 做外积和三角函数。
        device_type = "cpu" if x.device.type == "mps" else x.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = position_ids.float().unsqueeze(-1) * inv_freq
            scale = self.mscale
            if isinstance(scale, torch.Tensor):
                scale = scale[:self.dim // 2].to(x.device)
            return (freqs.cos() * scale).to(x.dtype), (freqs.sin() * scale).to(x.dtype)

    def _forward_LPT(self, x, position_ids, seq_len=None):
        """直接调用底层 embedding 时返回完整旋转维度。"""
        cos, sin = self.rotary_pairs(x, position_ids, seq_len)
        return torch.cat((cos, cos), dim=-1), torch.cat((sin, sin), dim=-1)


class DynamicLongRoPEScaledRotaryEmbedding(LongRoPEScaledRotaryEmbedding):
    """随当前序列长度动态插值 rescale_factors 的 LongRoPE。"""

    def _calc_inv_freq(self, seq_len, device):
        """基于当前 seq_len 计算动态缩放后的反频率（支持 YaRN）。

        边界情况：
        - dim < 4 时不使用 NTK 缩放（避免除零和数值不稳定）
        - beta_fast == beta_slow 时直接使用 rescale_factors
        """
        rescale_factors = self.rescale_factors.to(device)
        current_scale = seq_len / self.original_max_position_embeddings
        original_scale = self.max_position_embeddings / self.original_max_position_embeddings
        dynamic_scale = (current_scale - 1.0) / (original_scale - 1.0)
        rescale_factors = 1.0 + (rescale_factors - 1.0) * dynamic_scale
        exponent = torch.arange(0, self.dim, 2, dtype=torch.float32, device=device) / self.dim

        # YaRN NTK-aware 插值（与基类相同逻辑）
        if self.beta_fast != self.beta_slow and self.dim >= 4:
            freq = 1.0 / (self.base ** exponent)
            freq_low = 1.0 / (self.base ** (self.beta_slow / self.dim))
            freq_high = 1.0 / (self.base ** (self.beta_fast / self.dim))

            scale = self.max_position_embeddings / self.original_max_position_embeddings
            interpolation_range = torch.clamp(
                (freq - freq_high) / (freq_low - freq_high),
                min=0.0,
                max=1.0
            )

            # NTK 缩放基础：使用 max(dim-2, 1) 避免除零
            ntk_exponent = self.dim / max(self.dim - 2, 1.0)
            ntk_base = self.base * (scale ** ntk_exponent)
            ntk_freq = 1.0 / (ntk_base ** exponent)

            inv_freq = ntk_freq * (1 - interpolation_range) + (1.0 / (rescale_factors * (self.base ** exponent))) * interpolation_range
        else:
            # 不使用 YaRN 插值，直接使用 rescale_factors
            # dim < 4 或 beta_fast == beta_slow 时走此分支
            inv_freq = 1.0 / (rescale_factors * (self.base ** exponent))

        return inv_freq


class MixedLongRoPEScaledRotaryEmbedding(LongRoPEScaledRotaryEmbedding):
    """原始窗口内保留原始 RoPE、窗口外使用 LongRoPE 的混合 embedding。"""

    def __init__(
        self,
        dim,
        rescale_factors,
        start_token_idx,
        original_embeddings,
        scale=1.0,
        max_position_embeddings=4096,
        original_max_position_embeddings=4096,
        base=10000,
        magnitude_scaling_policy="su",
        model_type="LPT",
        device=None,
    ):
        """保存原始窗口 embedding，并初始化长窗口 embedding。"""
        self.start_token_idx = start_token_idx
        self.original_embeddings = tuple(x.to(device) for x in original_embeddings)
        super().__init__(
            dim=dim,
            rescale_factors=rescale_factors,
            scale=scale,
            max_position_embeddings=max_position_embeddings,
            original_max_position_embeddings=original_max_position_embeddings,
            base=base,
            magnitude_scaling_policy=magnitude_scaling_policy,
            model_type=model_type,
            device=device,
        )
        self._longrope_forward = self.forward
        self.forward = lambda *inputs: self._add_original_embeddings(*self._longrope_forward(*inputs))

    def _add_original_embeddings(self, emb_cos, emb_sin):
        """把原始窗口的 cos/sin 复制回混合结果。"""
        if self.start_token_idx > 0:
            emb_cos_origin, emb_sin_origin = self.original_embeddings
            emb_cos[..., :self.start_token_idx, :] = emb_cos_origin[..., :self.start_token_idx, :]
            emb_sin[..., :self.start_token_idx, :] = emb_sin_origin[..., :self.start_token_idx, :]
        return emb_cos, emb_sin
