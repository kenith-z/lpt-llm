"""V4.1 Sparse Attention Compressor 实现

Compressor 将连续的 compress_ratio 个 token 压缩为单个 latent：
- 使用 learned softmax gate 进行加权池化
- 支持 prefill 和 decode 两种模式
- decode 时维护部分组状态，等待组完成后才压缩

参考：deepseekv41/model.py line 429-485
"""

import torch
import torch.nn as nn


class Compressor(nn.Module):
    """将多个 token 池化为单个 KV latent

    核心机制：
    1. 每 compress_ratio 个 token 为一组
    2. 通过 learned gate 计算每个 token 的权重
    3. 加权求和得到压缩后的 latent
    4. 返回 RoPE 之前的 latent（Indexer 需要未旋转的版本）

    Args:
        config: ModelConfig 配置
        layer_id: 当前层 id
    """

    def __init__(self, config, layer_id: int):
        super().__init__()

        self.compress_ratio = config.sparse_compress_ratio
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size
        self.layer_norm_eps = config.layer_norm_eps

        # RMSNorm for output
        self.norm = nn.RMSNorm(self.head_dim, eps=self.layer_norm_eps)

        # ratio=1: 无压缩，直接投影（使用 bf16）
        # ratio>1: 需要 softmax pooling（使用 fp32 保证数值稳定）
        if self.compress_ratio == 1:
            self.wkv = nn.Linear(self.hidden_size, self.head_dim, dtype=torch.bfloat16, bias=False)
            self.wgate = None
        else:
            self.wkv = nn.Linear(self.hidden_size, self.head_dim, dtype=torch.float32, bias=False)
            self.wgate = nn.Linear(self.hidden_size, self.head_dim, dtype=torch.float32, bias=False)

            # 修复问题5：移除模块级缓存，改为使用请求状态中的缓存
            # decode 时的部分组状态将从 previous_state 读取，不再使用模块级 buffer

    def forward(
        self,
        x: torch.Tensor,
        start_pos: int,
        previous_kv_state: torch.Tensor | None = None,
        previous_score_state: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        segment_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """
        压缩输入 token 序列

        Args:
            x: [batch, seq_len, hidden_size] - 输入 token 表示
            start_pos: 当前序列的起始位置（用于 decode）
            previous_kv_state: [batch, compress_ratio, head_dim] - 上一次的部分组 KV 状态
            previous_score_state: [batch, compress_ratio, head_dim] - 上一次的部分组 score 状态

        Returns:
            (latent, new_kv_state, new_score_state):
                - latent: [batch, n_groups, head_dim] 或 None
                    - prefill: 返回完整组的压缩结果，可能为 None（seq_len < ratio）
                    - decode: 返回这次追加后新完成的所有组
                - new_kv_state: [batch, compress_ratio, head_dim] 或 None - 更新后的部分组 KV 状态
                - new_score_state: [batch, compress_ratio, head_dim] 或 None - 更新后的部分组 score 状态

        注意：返回的是 RoPE 之前的 latent，调用者需要自行应用 RoPE
        """
        bsz, seqlen, _ = x.size()
        ratio = self.compress_ratio

        # ratio=1: 无压缩，直接投影
        if ratio == 1:
            return self.norm(self.wkv(x)), None, None

        # ratio>1: 需要 softmax pooling
        # 修复 D：保持输入 dtype，避免与 BF16 模型权重不匹配
        # 将输入转换为与权重相同的 dtype（FP32）
        input_dtype = x.dtype
        x = x.to(dtype=self.wkv.weight.dtype)
        kv = self.wkv(x)        # [batch, seq_len, head_dim]
        score = self.wgate(x)   # [batch, seq_len, head_dim]

        # padding 和 sequence packing 位置不能参与压缩池化。segment 边界通常与
        # 压缩组对齐，非零段标记同时可以屏蔽 padding 段（segment_id=0）。
        if attention_mask is not None:
            valid = attention_mask.to(device=x.device, dtype=torch.bool)
            score = score.masked_fill(~valid.unsqueeze(-1), -torch.inf)
        if segment_ids is not None:
            valid_segment = segment_ids.to(device=x.device).ne(0)
            score = score.masked_fill(~valid_segment.unsqueeze(-1), -torch.inf)

        # 历史仅需携带上次未满组的有效前缀；完整组只池化一次。
        kv, score = kv.float(), score.float()
        kv_state = kv.new_zeros((bsz, ratio, self.head_dim))
        score_state = score.new_full(kv_state.shape, -torch.inf)
        slot = start_pos % ratio
        if slot:
            prior_kv = previous_kv_state if previous_kv_state is not None else kv_state
            prior_score = previous_score_state if previous_score_state is not None else score_state
            kv = torch.cat((prior_kv[:, :slot].to(kv), kv), dim=1)
            score = torch.cat((prior_score[:, :slot].to(score), score), dim=1)

        remainder = kv.size(1) % ratio
        cutoff = kv.size(1) - remainder
        kv_state[:, :remainder] = kv[:, cutoff:]
        score_state[:, :remainder] = score[:, cutoff:]
        if cutoff == 0:
            return None, kv_state, score_state

        kv = kv[:, :cutoff].unflatten(1, (-1, ratio))
        score = score[:, :cutoff].unflatten(1, (-1, ratio))
        invalid = torch.isneginf(score).all(dim=2, keepdim=True)
        weights = score.masked_fill(invalid, 0).softmax(dim=2)
        latent = (kv * weights).sum(dim=2).masked_fill(invalid.squeeze(2), 0)
        return self.norm(latent.to(input_dtype)), kv_state, score_state
