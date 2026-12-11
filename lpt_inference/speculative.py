"""DSpark MTP 推测解码与采样策略。"""

from dataclasses import fields, replace
from uuid import uuid4

import torch

from lpt_model.dspark_mtp import DSparkMarkovHead
from .sampling import sampling_probabilities
from .request import _validate_states, validate_inference_inputs


@torch.no_grad()
def speculative_decode(
    model,
    draft_head: DSparkMarkovHead,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    draft_k: int = 4,
    temperature: float = 1.0,
    top_p: float = 1.0,
    layer_states: tuple | list | None = None,
    stop_token_ids=None,
    return_logits: bool = False,
    *,
    attention_mask=None,
    segment_ids=None,
    position_ids=None,
    thinking_mode_ids=None,
    target_channel_ids=None,
    next_thinking_mode_id=0,
    next_target_channel_id=0,
    prefix_logits=None,
    prefix_hidden_states=None,
    return_hidden_states=False,
):
    """用完整前缀推测并提交。等长批次返回二维张量，不等长批次返回逐行张量列表。

    有历史时须同时传入同一次正式 prefill/decode 的 prefix_logits 和
    prefix_hidden_states（调用时指定 output_hidden_states=True，可仅保留末位）。
    动态旋转频率和 FP4 页的历史由真实分块决定，整段重算无法恢复会话末位。
    无历史时由本函数执行首次 prefill。attention_mask、segment_ids 和
    position_ids 均描述完整输入前缀，有掩码、分段或自定义位置的会话须传入原值。
    省略 mask 或段号分别表示全可见、单段。新 token 可见且续接各行最后一个
    可见的非零段，含尾部 padding 时也按此规则。显式位置从前缀最后的位置递增，
    缺省位置沿用普通 decode 的历史长度。

    各行在不同位置停止时，共用页表无法表示不同的有效长度。此时若传入了状态，
    返回的状态和 logits 也按行排列，原批次仍可从原状态续写。
    整批均未提交 token 时，返回原状态及当前末位 logits、隐藏状态，可直接用于续写。
    """
    max_new_tokens = int(max_new_tokens)
    draft_k = int(draft_k)
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens 必须为非负整数。")
    if draft_k <= 0:
        raise ValueError("draft_k 必须为正整数。")
    if temperature < 0:
        raise ValueError("temperature 不能为负数。")
    if not 0 < top_p <= 1:
        raise ValueError("top_p 必须位于 (0, 1]。")
    stop_token_ids = frozenset() if stop_token_ids is None else frozenset(int(token) for token in stop_token_ids)

    for name, value in (("attention_mask", attention_mask), ("segment_ids", segment_ids)):
        if value is not None and value.shape != input_ids.shape:
            raise ValueError(f"{name} 须与完整的 input_ids 前缀形状一致。")
    validate_inference_inputs(
        model, input_ids, attention_mask=attention_mask, segment_ids=segment_ids, position_ids=position_ids,
        thinking_mode_ids=thinking_mode_ids, target_channel_ids=target_channel_ids,
    )
    modes = torch.zeros_like(input_ids) if thinking_mode_ids is None else thinking_mode_ids
    channels = torch.zeros_like(input_ids) if target_channel_ids is None else target_channel_ids
    batch_size = input_ids.size(0)
    request_id = None
    start_position = 0
    if layer_states is not None:
        if not isinstance(layer_states, (tuple, list)) or not layer_states:
            raise TypeError("layer_states 必须是非空的 LayerStateV2 序列。")
        request_ids = {state.request_id for state in layer_states if getattr(state, "request_id", None) is not None}
        if len(request_ids) != 1:
            raise ValueError("layer_states 必须绑定同一个 request_id。")
        request_id = request_ids.pop()
        start_position, _ = _validate_states(model, layer_states, request_id, batch_size)
        for state in layer_states:
            if state is not None:
                for assist in (state.retnet_assist, state.xlstm_memory):
                    if assist is not None:
                        start_position = max(start_position, assist.token_count)
    if max(start_position, input_ids.size(1)) + max_new_tokens > model.inference_rope_cache_max_sequence_length:
        raise ValueError("推测解码将超出 LongRoPE2 缓存上限。")

    if layer_states is not None and start_position != input_ids.size(1):
        raise ValueError("推测解码需要完整的会话前缀。")

    if layer_states is not None and (prefix_logits is None or prefix_hidden_states is None):
        raise ValueError("有状态推测解码需要正式会话的 prefix_logits 和 prefix_hidden_states；"
                         "请在最近一次 prefill/decode 时指定 output_hidden_states=True。")

    metadata = {}
    if attention_mask is not None:
        metadata["attention_mask"] = torch.nn.functional.pad(attention_mask, (0, max_new_tokens), value=1)
    if segment_ids is not None:
        active = segment_ids.ne(0)
        if attention_mask is not None:
            active = active & attention_mask.to(device=active.device, dtype=torch.bool)
        columns = torch.arange(input_ids.size(1), device=active.device)
        last = columns.expand_as(active).masked_fill(~active, -1).amax(dim=1, keepdim=True)
        if max_new_tokens and (last < 0).any():
            raise ValueError("segment_ids 的每一行都须有可续写的有效段。")
        next_segment = segment_ids.gather(1, last.clamp_min(0))
        metadata["segment_ids"] = torch.cat((segment_ids, next_segment.expand(-1, max_new_tokens)), dim=1)
    if position_ids is not None:
        if int(position_ids[:, -1].max()) + max_new_tokens >= model.inference_rope_cache_max_sequence_length:
            raise ValueError("推测解码将超出 LongRoPE2 缓存上限。")
        steps = torch.arange(1, max_new_tokens + 1, device=position_ids.device)
        metadata["position_ids"] = torch.cat((position_ids, position_ids[:, -1:] + steps), dim=1)

    work_request = f"_mtp_{uuid4().hex}"
    owned_requests = {work_request}
    row_requests = set()
    try:
        if layer_states is None:
            seed = model(input_ids, thinking_mode_ids=modes, target_channel_ids=channels,
                         request_id=work_request, output_hidden_states=True,
                         **{name: value[:, :input_ids.size(1)] for name, value in metadata.items()})
            logits, states, hidden = seed["logits"], seed["layer_states"], seed["hidden_states"]
        else:
            logits, states, hidden = prefix_logits, layer_states, prefix_hidden_states

        # Sparse 行级前向会把 padding 查询位置留为零。推测起点必须取每行
        # 最后一个有效前缀位置，不能直接使用物理序列的最后一列。
        logits, hidden = _select_prefix_outputs(
            logits, hidden, attention_mask, input_ids.size(1), batch_size,
            compact_padding=bool(model.config.use_mla and model.config.sparse_attention_enabled),
        )

        sequence = input_ids
        active = list(range(batch_size))
        active_metadata = metadata
        limit = input_ids.size(1) + max_new_tokens
        finished = {}

        def finish_row(index):
            # 不等长输出由调用方逐行续写；停止 token 本身不进入该行状态。
            final_state = None
            if layer_states is not None:
                name = f"_mtp_{uuid4().hex}"
                owned_requests.add(name)
                row_requests.add(name)
                final_state = _fork_rows(model, states, [index], name)
            last_hidden = tuple(v[index:index + 1, -1:].clone() for v in hidden) if return_hidden_states else None
            finished[active[index]] = (sequence[index:index + 1], final_state, logits[index:index + 1, -1:], last_hidden)

        while sequence.size(1) < limit:
            # LongRoPE2 的动态频率按当前批次的目标位置选择。不同请求行的
            # 物理位置不一致时，一次提交多列会把较晚行的频率带入较早行，
            # 使块提交与普通逐 token 批量 decode 的目标分布不一致。此时
            # 逐列校验和提交，仍保留同位置批次的块级加速。
            count = min(draft_k, limit - sequence.size(1))
            positions = active_metadata.get("position_ids")
            if positions is not None and positions.size(0) > 1:
                current = positions[:, sequence.size(1)]
                if not torch.equal(current, current[0].expand_as(current)):
                    count = 1
            commit, stop_column = _verify_draft(
                model, draft_head, count, sequence.size(1), states, logits, hidden,
                work_request + "_trial", next_thinking_mode_id, next_target_channel_id,
                temperature, top_p, stop_token_ids, active_metadata,
            )
            if commit:
                suffix = torch.cat(commit, dim=1)
                logits, states, hidden = _commit_suffix(
                    model, suffix, sequence.size(1), states, work_request,
                    next_thinking_mode_id, next_target_channel_id, active_metadata, official=False,
                )
                sequence = torch.cat((sequence, suffix), dim=1)
            if stop_column is None:
                continue

            # 目标频率按每列所有活动行的最大位置计算。只在某行结束时收缩批次。
            stopped = [token in stop_token_ids for token in stop_column.flatten().tolist()]
            continuing = [index for index, done in enumerate(stopped) if not done]
            if not continuing:
                break
            for index, done in enumerate(stopped):
                if done:
                    finish_row(index)
            active = [active[index] for index in continuing]
            active_metadata = {name: value[continuing] for name, value in active_metadata.items()}
            next_request = f"_mtp_{uuid4().hex}"
            owned_requests.add(next_request)
            states = _fork_rows(model, states, continuing, next_request)
            model.reset_request_state(work_request)
            owned_requests.remove(work_request)
            work_request = next_request
            sequence = sequence[continuing]
            suffix = stop_column[continuing]
            logits, states, hidden = _commit_suffix(
                model, suffix, sequence.size(1), states, work_request,
                next_thinking_mode_id, next_target_channel_id, active_metadata, official=False,
            )
            sequence = torch.cat((sequence, suffix), dim=1)

        if finished:
            for index in range(len(active)):
                finish_row(index)
            rows, row_states, last_logits, last_hidden = (
                list(items) for items in zip(*(finished[i] for i in range(batch_size)), strict=True)
            )
            owned_requests.difference_update(row_requests)
            result = rows, row_states if layer_states is not None else None
            if return_hidden_states:
                return (*result, last_logits, last_hidden)
            return (*result, last_logits) if return_logits else result

        suffix = sequence[:, input_ids.size(1):]
        final_logits = logits[:, -1:]
        if layer_states is not None and suffix.size(1):
            final_logits, layer_states, hidden = _commit_suffix(
                model, suffix, input_ids.size(1), layer_states, request_id,
                next_thinking_mode_id, next_target_channel_id, metadata, official=True,
            )
        result = sequence, layer_states
        if return_hidden_states:
            return (*result, final_logits, tuple(v[:, -1:] for v in hidden))
        return (*result, final_logits) if return_logits else result
    finally:
        for name in owned_requests:
            model.reset_request_state(name)


def _verify_draft(model, draft_head, count, start, states, logits, hidden, trial_request,
                  next_thinking_mode_id, next_target_channel_id, temperature, top_p, stop_token_ids, metadata):
    """生成候选块，在隔离页表上从相同前缀校验，到首个拒绝或终止符为止。"""
    candidates = []
    proposal_probabilities = []
    features = hidden
    draft_states = states
    targets = [logits[:, -1]]
    try:
        for offset in range(count):
            scores = draft_head([features[n][:, -1:] for n in draft_head.target_layer_ids])[-1][:, -1]
            candidate, probabilities = _sample_token(scores, temperature, top_p, return_probabilities=True)
            proposal_probabilities.append(probabilities)
            candidates.append(candidate)
            if offset + 1 < count:
                trial = model(candidate, **_suffix_inputs(
                    candidate, start + offset, draft_states, trial_request,
                    next_thinking_mode_id, next_target_channel_id, metadata,
                ))
                features, draft_states = trial["hidden_states"], trial["layer_states"]
                # 草稿下一位置所需的主干前向已计算真实目标分布，可直接用于本轮校验。
                targets.append(trial["logits"][:, -1])
    finally:
        model.reset_request_state(trial_request)

    commit = []
    stop_column = None
    for offset, candidate in enumerate(candidates):
        accepted, corrected = _accept_reject_correct(
            targets[offset], None, candidate, temperature, top_p, draft_probabilities=proposal_probabilities[offset],
        )
        if stop_token_ids and any(token in stop_token_ids for token in corrected.flatten().tolist()):
            stop_column = corrected
            break
        commit.append(corrected)
        if not accepted.all():
            break
    return commit, stop_column


def _fork_rows(model, states, rows, request_id):
    """页表、稀疏压缩缓冲和辅助记忆按相同的行分叉。"""
    fork = []
    for state in states:
        components = {}
        has_row_paged_refs = False
        for slot in fields(state):
            component = getattr(state, slot.name)
            if component is None:
                continue
            values = {"request_id": request_id}
            for field in fields(component):
                value = getattr(component, field.name)
                if isinstance(value, torch.Tensor):
                    values[field.name] = value[rows]
            if slot.name == "attention":
                values["dense_kv_state"] = tuple(v[rows] for v in component.dense_kv_state)
                if component.paged_kv_ref is not None:
                    values["paged_kv_ref"] = model.paged_kv_cache.fork_rows(component.paged_kv_ref, rows, request_id)
                if component.row_paged_kv_refs is not None:
                    has_row_paged_refs = True
                    row_refs = []
                    copied_ref_count = 0
                    for row in rows:
                        source_ref = component.row_paged_kv_refs[row]
                        if source_ref is None:
                            row_refs.append(None)
                            continue
                        row_refs.append(model.paged_kv_cache.fork_rows(
                            source_ref, [0], request_id, append=copied_ref_count > 0,
                        ))
                        copied_ref_count += 1
                    values["paged_kv_ref"] = None
                    values["row_paged_kv_refs"] = tuple(row_refs)
            if getattr(component, "release_metadata", None) is not None:
                values["release_metadata"] = replace(component.release_metadata, request_id=request_id)
            if len(rows) == 1:
                # 行元数据在 Tensor 切片后仍可能保留批量标量。普通
                # batch=1 前向只消费这些标量，因此这里同步选中行的
                # 有效长度和辅助记忆边界计数。
                selected = rows[0]
                row_counts = getattr(component, "row_token_counts", None)
                component_fields = {item.name for item in fields(component)}
                if isinstance(row_counts, torch.Tensor) and "token_count" in component_fields:
                    values["token_count"] = int(row_counts[selected].item())
                if slot.name == "attention" and isinstance(row_counts, torch.Tensor):
                    values["dense_token_count"] = int(row_counts[selected].item())
                if slot.name == "xlstm_memory":
                    for scalar, row_name in (
                        ("last_decay_token_count", "row_last_decay"),
                        ("decay_count", "row_decay_counts"),
                        ("reset_count", "row_reset_counts"),
                    ):
                        row_value = getattr(component, row_name, None)
                        if isinstance(row_value, torch.Tensor):
                            values[scalar] = int(row_value[selected].item())
            components[slot.name] = replace(component, **values)
        forked_state = replace(state, **components)
        # 行级页表状态在单行续写时必须恢复为普通单批状态。普通模型
        # 前向只读取 paged_kv_ref，不会从 row_paged_kv_refs 中寻找历史
        # KV。统一复用模型的行状态裁剪逻辑，同时裁去补齐的压缩组。
        if len(rows) == 1 and has_row_paged_refs:
            forked_state = model._split_row_state(forked_state, 0)
        fork.append(forked_state)
    return tuple(fork)


def _select_prefix_outputs(logits, hidden, attention_mask, prefix_length, batch_size, *, compact_padding=False):
    """提取每行真实前缀末位的主模型 logits 和隐藏状态。"""
    if logits.ndim != 3 or logits.size(0) != batch_size or logits.size(1) < 1:
        raise ValueError("prefix_logits 必须是 [batch, sequence, vocab] 张量。")
    if not compact_padding:
        return logits[:, -1:] if logits.size(1) != 1 else logits, tuple(
            value[:, -1:] if value.size(1) != 1 else value for value in hidden
        )
    logits_full = logits.size(1) == prefix_length
    hidden_full = any(value.ndim == 3 and value.size(1) == prefix_length for value in hidden)
    if logits_full or hidden_full:
        if attention_mask is None:
            last = torch.full((batch_size,), prefix_length - 1, device=logits.device, dtype=torch.long)
        else:
            valid = attention_mask.to(device=logits.device, dtype=torch.bool)
            columns = torch.arange(prefix_length, device=logits.device).expand(batch_size, -1)
            last = columns.masked_fill(~valid, -1).amax(dim=1)
            if (last < 0).any():
                raise ValueError("推测解码的每行前缀至少需要一个有效 token。")
    else:
        last = None
    if last is not None and logits_full:
        index = last.view(batch_size, 1, 1).expand(-1, 1, logits.size(-1))
        logits = logits.gather(1, index)
    elif logits.size(1) != 1:
        logits = logits[:, -1:]
    selected_hidden = []
    for value in hidden:
        if value.ndim != 3 or value.size(0) != batch_size or value.size(1) < 1:
            raise ValueError("prefix_hidden_states 必须逐层提供非空的 [batch, sequence, hidden]。")
        if value.size(1) == 1:
            selected_hidden.append(value)
        elif last is None or value.size(1) != prefix_length:
            selected_hidden.append(value[:, -1:])
        else:
            hidden_index = last.view(batch_size, 1, 1).expand(-1, 1, value.size(-1))
            selected_hidden.append(value.gather(1, hidden_index))
    return logits, tuple(selected_hidden)


def _commit_suffix(model, ids, start, states, request_id, thinking, channel, metadata, *, official):
    """正式提交和临时请求沿用普通 decode 的分块边界；临时请求只写自己的页表。"""
    kwargs = _suffix_inputs(ids, start, states, request_id, thinking, channel, metadata)
    if official:
        return model.decode(ids, **kwargs)
    ends = model._decode_chunk_ends(
        ids, states, kwargs.get("position_ids"), "inference", attention_mask=kwargs.get("attention_mask"),
    )
    outputs = []
    offset = 0
    for end in ends:
        part = ids[:, offset:end]
        result = model(part, **_suffix_inputs(part, start + offset, states, request_id, thinking, channel, metadata))
        outputs.append(result["logits"])
        states = result["layer_states"]
        offset = end
    logits = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1)
    return logits, states, result["hidden_states"]


def _suffix_inputs(ids, start, states, request_id, thinking, channel, metadata):
    """位置仅覆盖新查询；掩码和段号覆盖该查询可访问的整个前缀。"""
    end = start + ids.size(1)
    return dict(
        layer_states=states, request_id=request_id, output_hidden_states=True,
        thinking_mode_ids=torch.full_like(ids, thinking), target_channel_ids=torch.full_like(ids, channel),
        **{name: value[:, start:end] if name == "position_ids" else value[:, :end]
           for name, value in metadata.items()},
    )


def _sample_token(logits, temperature=1.0, top_p=1.0, *, return_probabilities=False):
    """生成候选，并可保留本次抽样的确切分布供校验使用。"""
    probabilities = None
    if temperature == 0:
        token = logits.argmax(dim=-1, keepdim=True)
    else:
        probabilities = sampling_probabilities(logits, temperature, top_p)
        token = torch.multinomial(probabilities, num_samples=1)
    return (token, probabilities) if return_probabilities else token


def _accept_reject_correct(main_logits, draft_logits, draft_token, temperature=1.0, top_p=1.0,
                           *, draft_probabilities=None):
    """按候选的目标概率与实际提议概率之比接受；拒绝时抽取正残差分布。"""
    if temperature == 0:
        main_token = main_logits.argmax(dim=-1, keepdim=True)
        return (main_token == draft_token).squeeze(-1), main_token

    target = sampling_probabilities(main_logits, temperature, top_p)
    if draft_probabilities is None:
        draft_probabilities = sampling_probabilities(draft_logits, temperature, top_p)
    # 由提议分布抽出的 token 概率严格为正；加 epsilon 会改变小概率候选的接受率。
    ratio = target.gather(-1, draft_token) / draft_probabilities.gather(-1, draft_token)
    accepted = torch.rand_like(ratio) < ratio.clamp(max=1)
    accepted = accepted.squeeze(-1)
    corrected = draft_token.clone()
    rejected = ~accepted
    if rejected.any():
        residual = (target[rejected] - draft_probabilities[rejected]).clamp_min(0)
        probabilities = residual / residual.sum(dim=-1, keepdim=True)
        corrected[rejected] = torch.multinomial(probabilities, num_samples=1)
    return accepted, corrected
