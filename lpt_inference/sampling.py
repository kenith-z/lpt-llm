"""对话和推测解码共用的 token 采样分布。"""

import torch


def sampling_probabilities(logits, temperature, top_p, top_k=0):
    """在 FP32 中缩放和截断，返回按原词表顺序归一化的概率。"""
    scores = logits.float() / max(temperature, 1e-5)
    if 0 < top_k < scores.size(-1):
        threshold = scores.topk(top_k, dim=-1).values[..., -1:]
        scores = scores.masked_fill(scores < threshold, -torch.inf)
    if 0 < top_p < 1:
        ordered, indices = scores.sort(dim=-1, descending=True)
        cumulative = ordered.softmax(dim=-1).cumsum(dim=-1)
        # 保留累计概率首次超过阈值的 token，后续位置置零。
        ordered[..., 1:] = ordered[..., 1:].masked_fill(cumulative[..., :-1] > top_p, -torch.inf)
        scores = torch.empty_like(scores).scatter_(-1, indices, ordered)
    return scores.softmax(dim=-1)
