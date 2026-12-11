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

__all__ = ["DSparkMarkovHead", "DSparkConfidenceHead"]
