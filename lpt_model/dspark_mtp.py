"""V4.1 DSpark MTP (Multi-Token Prediction) 实现

DSpark MTP 通过 Markov 链建模实现多 token 预测和 speculative decoding：
- DSparkMarkovHead: 建模 P(token_i | token_{i-1}) 的 Markov 链
- DSparkConfidenceHead: 估计 draft token 的接受概率
- 训练时联合优化主 loss + draft loss + confidence loss
- 推理时通过 speculative decoding 加速 2-4×

参考：deepseekv41/model.py line 1164-1217
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DSparkMarkovHead(nn.Module):
    """Markov 链建模头

    核心机制：
    1. 从多个中间层采样隐藏状态
    2. 通过低秩投影建模 P(token_i | token_{i-1})
    3. 轻量级架构（markov_rank=256）

    Args:
        config: ModelConfig 配置
        vocab_size: 词表大小
    """

    def __init__(self, config, vocab_size: int):
        super().__init__()

        self.hidden_size = config.hidden_size
        self.vocab_size = vocab_size
        self.markov_rank = config.dspark_markov_rank
        self.n_mtp_layers = config.dspark_n_mtp_layers
        self.target_layer_ids = tuple(config.dspark_target_layer_ids)
        self.init_scale = config.dspark_markov_init_scale

        # 每个目标层一个低秩投影
        # hidden -> markov_rank -> vocab
        self.draft_projections = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.hidden_size, self.markov_rank, bias=False),
                nn.ReLU(),
                nn.Linear(self.markov_rank, self.vocab_size, bias=False)
            )
            for _ in self.target_layer_ids
        ])

        # 初始化为小值
        self._init_weights()

    def _init_weights(self):
        """初始化权重"""
        for module in self.draft_projections:
            for layer in module:
                if isinstance(layer, nn.Linear):
                    nn.init.normal_(layer.weight, mean=0.0, std=self.init_scale)

    def forward(self, hidden_states_list: list[torch.Tensor]) -> list[torch.Tensor]:
        """
        从中间层预测下一个 token

        Args:
            hidden_states_list: 各目标层的隐藏状态列表
                每个元素: [batch, seq_len, hidden_size]

        Returns:
            draft_logits: 各层的 draft logits 列表
                每个元素: [batch, seq_len, vocab_size]
        """
        return [
            projection(hidden) for projection, hidden in zip(self.draft_projections, hidden_states_list, strict=True)
        ]


class DSparkConfidenceHead(nn.Module):
    """Confidence 估计头

    核心机制：
    1. 估计 draft token 的接受概率
    2. 训练阶段估计 draft token 的接受概率
    3. 单层线性投影

    推理阶段的接受/校正由主模型与 draft 分布的拒绝采样规则决定，
    confidence head 不参与运行时决策，避免训练监督头改变目标分布。

    Args:
        config: ModelConfig 配置
    """

    def __init__(self, config):
        super().__init__()

        self.hidden_size = config.hidden_size
        self.init_scale = config.dspark_confidence_init_scale

        # hidden -> 1 (接受概率)
        self.confidence_proj = nn.Linear(self.hidden_size, 1, bias=False)

        # 初始化为小值
        nn.init.normal_(self.confidence_proj.weight, mean=0.0, std=self.init_scale)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        估计接受概率（返回 logits）

        Args:
            hidden_states: [batch, seq_len, hidden_size]

        Returns:
            confidence_logits: [batch, seq_len, 1]
                未经过 sigmoid 的 logits，供 BCEWithLogitsLoss 使用
        """
        confidence_logits = self.confidence_proj(hidden_states)
        return confidence_logits


def compute_draft_loss(
    draft_logits_list: list[torch.Tensor],
    target_ids: torch.Tensor,
    loss_mask: torch.Tensor | None = None,
    n_mtp_layers: int = 1
) -> torch.Tensor:
    """
    计算 draft loss（支持多步未来预测）

    当 n_mtp_layers > 1 时，每个 draft head 预测不同未来步长的 token：
    - head[0] 预测 next_token (target_ids[:, 1:])
    - head[1] 预测 next_next_token (target_ids[:, 2:])
    - head[i] 预测 target_ids[:, i+1:]

    Args:
        draft_logits_list: 各层的 draft logits
            每个元素: [batch, seq_len, vocab_size]
        target_ids: [batch, seq_len] - 目标 token id
        loss_mask: [batch, seq_len] - loss mask（可选）
        n_mtp_layers: 多步预测的层数（默认1）

    Returns:
        loss: 标量 - 平均 draft loss
    """
    total_loss = 0.0
    used_heads = 0
    n_heads = len(draft_logits_list)
    if n_heads == 0:
        return target_ids.new_zeros(())
    n_mtp_layers = max(int(n_mtp_layers), 1)

    for head_idx, draft_logits in enumerate(draft_logits_list):
        # 确定该 head 预测的未来步长
        # 如果 n_mtp_layers > 1，则按顺序分配：head_idx % n_mtp_layers
        # 这样每组 n_mtp_layers 个 head 都覆盖 1~n_mtp_layers 步预测
        future_step = (head_idx % n_mtp_layers) + 1

        # 偏移目标：预测 future_step 步之后的 token
        # draft_logits[:, i, :] 预测的是 target_ids[:, i + future_step]
        if future_step >= target_ids.size(1):
            # 如果未来步长超过序列长度，跳过该 head
            continue

        used_heads += 1

        shifted_targets = target_ids[:, future_step:]  # [batch, seq_len - future_step]
        shifted_logits = draft_logits[:, :-future_step, :]  # [batch, seq_len - future_step, vocab]

        # 计算交叉熵
        loss = F.cross_entropy(
            shifted_logits.reshape(-1, shifted_logits.size(-1)),
            shifted_targets.reshape(-1),
            reduction='none'
        )
        loss = loss.view(shifted_targets.shape)

        # 应用 mask（也需要对应偏移）
        if loss_mask is not None:
            # mask 与目标位点保持同一坐标系。源位点 i 的预测目标是
            # target_ids[i + future_step]，因此应读取目标位点的 mask。
            shifted_mask = loss_mask[:, future_step:]
            loss = loss * shifted_mask
            total_loss += loss.sum() / shifted_mask.sum().clamp(min=1.0)
        else:
            total_loss += loss.mean()

    return total_loss / used_heads if used_heads > 0 else target_ids.new_zeros(())


def compute_confidence_loss(
    confidence_logits: torch.Tensor,
    draft_logits: torch.Tensor,
    target_ids: torch.Tensor,
    loss_mask: torch.Tensor | None = None,
    future_step: int = 1,
) -> torch.Tensor:
    """
    计算 confidence loss

    目标：confidence 应该预测 draft token 是否被接受

    Args:
        confidence_logits: [batch, seq_len, 1] - 预测的接受概率 logits（未经 sigmoid）
        draft_logits: [batch, seq_len, vocab_size] - draft logits
        target_ids: [batch, seq_len] - 真实 token
        loss_mask: [batch, seq_len] - loss mask（可选）

    Returns:
        loss: 标量 - confidence BCE loss
    """
    future_step = max(int(future_step), 1)
    if target_ids.size(1) <= future_step:
        return confidence_logits.new_zeros(())
    # draft 在源位置预测未来 token，confidence 也必须监督同一个目标位置。
    source_confidence = confidence_logits[:, :-future_step, :]
    draft_pred = draft_logits[:, :-future_step, :].argmax(dim=-1)
    target = target_ids[:, future_step:]
    is_correct = (draft_pred == target).float().unsqueeze(-1)

    # BCE loss with logits（autocast 安全）
    loss = F.binary_cross_entropy_with_logits(
        source_confidence,
        is_correct,
        reduction='none'
    )
    loss = loss.squeeze(-1)  # [batch, seq_len]

    # 应用 mask
    if loss_mask is not None:
        shifted_mask = loss_mask[:, future_step:]
        loss = loss * shifted_mask
        return loss.sum() / shifted_mask.sum().clamp(min=1.0)
    else:
        return loss.mean()
