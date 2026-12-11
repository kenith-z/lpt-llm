"""训练与教师强制验证使用的分块词表投影损失。"""

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def compute_training_losses(
    lm_head, normalized_states, labels, *, chunk_tokens, markov_head=None,
    confidence_head=None, target_layer_hidden_states=(), n_mtp_layers=1,
    compute_draft=False, compute_confidence=False,
):
    """只投影有监督的位置，并分别按各预测步长的有效标签数归一。"""
    next_targets = _align_targets(labels, 1)
    lm_loss, _ = _project_head(
        lm_head, normalized_states, chunk_tokens, ce_targets=next_targets,
    )
    losses = {"lm_loss": lm_loss}
    if not (compute_draft or compute_confidence):
        return losses

    # 最后一个 draft 头同时生成 confidence 的监督信号。其 CE 可以预测多步，
    # 但 confidence 按原训练目标始终预测一步，因此两种 mask 分开对齐。
    projections = markov_head.draft_projections
    draft_losses = []
    for index, (projection, hidden) in enumerate(zip(projections, target_layer_hidden_states)):
        future_step = 1 + index % n_mtp_layers
        need_ce = compute_draft and future_step < labels.size(1)
        need_confidence = compute_confidence and index == len(projections) - 1
        if not (need_ce or need_confidence):
            continue
        draft_targets = _align_targets(labels, future_step) if need_ce else None
        confidence_logits = confidence_head(normalized_states).squeeze(-1) if need_confidence else None
        draft_loss, confidence_loss = _project_head(
            projection, hidden, chunk_tokens, ce_targets=draft_targets,
            confidence_targets=next_targets if need_confidence else None,
            confidence_logits=confidence_logits,
        )
        if need_ce:
            draft_losses.append(draft_loss)
        if need_confidence:
            losses["confidence_loss"] = confidence_loss
    if compute_draft:
        # 原多步目标跳过越界头，其余头等权，即使个别头本批有效标签数为零。
        losses["draft_loss"] = torch.stack(draft_losses).mean() if draft_losses else lm_loss.new_zeros(())
    return losses


def _align_targets(labels, future_step):
    """把目标移到预测它的源位置，越过序列末尾的位置沿用忽略标签。"""
    step = min(future_step, labels.size(1))
    return F.pad(labels[:, step:], (0, step), value=-100)


def _project_head(projection, hidden, chunk_tokens, *, ce_targets=None,
                  confidence_targets=None, confidence_logits=None):
    """共享同一词表投影，反向只重算当前块的投影与 CE。"""
    if ce_targets is None:
        positions = confidence_targets.ne(-100)
    else:
        positions = ce_targets.ne(-100)
        if confidence_targets is not None:
            positions |= confidence_targets.ne(-100)
    rows, columns = positions.nonzero(as_tuple=True)
    features = hidden[rows, columns]

    def project_and_score(block, targets):
        logits = projection(block)
        ce = F.cross_entropy(logits.float(), targets, reduction="sum", ignore_index=-100)
        predictions = logits.detach().argmax(-1) if confidence_targets is not None else None
        return ce, predictions

    ce_sum = hidden.new_zeros((), dtype=torch.float32)
    predictions = []
    if ce_targets is not None:
        targets = ce_targets[rows, columns]
        # split 在空输入下仍产生一个空块；sum CE 的零梯度保持空监督头的优化器语义。
        for block, block_targets in zip(features.split(chunk_tokens), targets.split(chunk_tokens)):
            if torch.is_grad_enabled():
                block_loss, predicted = checkpoint(
                    project_and_score, block, block_targets, use_reentrant=False,
                )
            else:
                block_loss, predicted = project_and_score(block, block_targets)
            ce_sum = ce_sum + block_loss
            if predicted is not None:
                predictions.append(predicted)
        ce_sum = ce_sum / targets.ne(-100).sum().clamp_min(1)
    else:
        # 只有 confidence 目标时，argmax 的监督信号与 draft 权重之间没有梯度。
        with torch.no_grad():
            for block in features.split(chunk_tokens):
                predictions.append(projection(block).argmax(-1))

    if confidence_targets is None:
        return ce_sum, None
    targets = confidence_targets[rows, columns]
    valid = targets.ne(-100)
    accepted = torch.cat(predictions).eq(targets).float()
    per_token = F.binary_cross_entropy_with_logits(
        confidence_logits[rows, columns], accepted, reduction="none",
    )
    return ce_sum, per_token.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)
