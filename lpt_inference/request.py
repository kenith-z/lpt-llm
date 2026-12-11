"""在执行有状态推理前验证外部张量与请求归属。"""

import torch

from lpt_model.state_v2 import LayerStateV2


def prefill(model, input_ids, *, output_hidden_states=False, **kwargs):
    """校验输入后初始化请求状态。"""
    validate_inference_inputs(model, input_ids, **kwargs)
    return model.prefill(input_ids, output_hidden_states=output_hidden_states, **kwargs)


def decode(model, input_ids, *, layer_states=None, output_hidden_states=False, **kwargs):
    """校验外部历史状态后追加新 token。"""
    validate_inference_inputs(model, input_ids, layer_states=layer_states, **kwargs)
    return model.decode(input_ids, layer_states=layer_states, output_hidden_states=output_hidden_states, **kwargs)


def validate_inference_inputs(
    model, input_ids, *, request_id="default", layer_states=None,
    attention_mask=None, segment_ids=None, position_ids=None, thinking_mode_ids=None,
    target_channel_ids=None, rope_cache_scope="inference", memory_boundary_metadata=None,
    session_event=None,
):
    """只在请求边界检查外部输入。返回本次 decode 的历史位置偏移。"""
    if not str(request_id):
        raise ValueError("request_id 不能为空。")
    if input_ids.ndim != 2 or input_ids.numel() == 0:
        raise ValueError("input_ids 必须是非空的二维 token 批次。")
    _validate_id_range(input_ids, model.token_embedding.num_embeddings, "input_ids")
    for name, ids, embedding in (
        ("thinking_mode_ids", thinking_mode_ids, model.thinking_mode_embedding),
        ("target_channel_ids", target_channel_ids, model.thinking_channel_embedding),
    ):
        if ids is not None:
            if ids.shape != input_ids.shape:
                raise ValueError(f"{name} 形状必须与 input_ids 一致。")
            _validate_id_range(ids, embedding.num_embeddings, name)

    batch_size, length = input_ids.shape
    previous_length, previous_window = _validate_states(model, layer_states, str(request_id), batch_size)
    key_length = previous_window + length
    if not model.config.use_mla:
        # 块首查询最多访问窗口中 W-1 个历史位置，后续查询再依次看见块内输入。
        key_length = min(previous_window, model.config.attention_window_size - 1) + length
    elif model.config.sparse_attention_enabled and model.config.sparse_index_source_layers:
        # Indexer 对从位置 0 开始的压缩组做全历史检索，页池的局部窗口
        # 只描述未压缩的 KV。丢失旧组的 padding 或段号会改变 TopK。
        key_length = previous_length + length
    for name, mask in (("attention_mask", attention_mask), ("segment_ids", segment_ids)):
        if mask is not None and (mask.ndim != 2 or mask.size(0) != batch_size or mask.size(1) < max(key_length, length)):
            raise ValueError(f"{name} 必须覆盖当前批次的有效 K/V 和查询位置，至少需要 {key_length} 个位置。")

    if rope_cache_scope not in ("inference", "train"):
        raise ValueError(f"未支持的 rope_cache_scope: {rope_cache_scope}")
    limit = model.inference_rope_cache_max_sequence_length if rope_cache_scope == "inference" else model.training_rope_cache_max_sequence_length
    if position_ids is not None:
        if position_ids.shape != input_ids.shape:
            raise ValueError("position_ids 形状必须与 input_ids 一致。")
        _validate_id_range(position_ids, limit, "position_ids")
    else:
        sequence_length = previous_length + length
        if not previous_length and attention_mask is not None:
            sequence_length = max(1, int(attention_mask.long().sum(-1).max()))
        if sequence_length > limit:
            raise ValueError(f"位置索引超出了 LongRoPE2 缓存上限 ({limit})。")
    return previous_length


def _validate_id_range(ids, size, name):
    """在 embedding 查表前拒绝负数和越界 id。"""
    if ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{name} 必须是整数索引张量。")
    if bool(((ids < 0) | (ids >= size)).any()):
        raise ValueError(f"{name} 包含超出范围的 id。")


def _validate_states(model, states, request_id, batch_size):
    """核对外部状态归属并读取位置与可见窗口长度，不展开 KV 页。"""
    history = window = 0
    if states is None:
        return history, window
    if not isinstance(states, (list, tuple)) or len(states) != model.config.num_layers:
        raise ValueError("layer_states 数量必须等于 num_layers。")
    for index, state in enumerate(states):
        if state is None:
            continue
        if not isinstance(state, LayerStateV2):
            raise TypeError("layer_states 必须包含 LayerStateV2。")
        for component in (state.attention, state.sparse_attention, state.retnet_assist, state.xlstm_memory, state.moe):
            if component is not None and (component.request_id != request_id or component.layer_index != index):
                raise ValueError("layer_states 的 request_id 或 layer_index 与请求不一致。")
        if state.retnet_assist is not None and state.retnet_assist.state_slot != model.retnet_layer_to_state_slot[index]:
            raise ValueError("RetNetAssistState state_slot 与状态池层映射不一致。")
        sparse = state.sparse_attention
        if sparse is not None:
            for value in (sparse.compress_latent, sparse.compress_latent_with_rope, sparse.index_k,
                          sparse.compressor_kv_state, sparse.compressor_score_state):
                if value is not None and value.size(0) != batch_size:
                    raise ValueError("稀疏注意力历史状态的 batch 维度与请求不一致。")
            sparse_history = (int(sparse.row_token_counts.max().item())
                              if sparse.row_token_counts is not None else sparse.token_count)
            history = max(history, sparse_history)
        if state.attention is not None:
            row_refs = state.attention.row_paged_kv_refs
            if row_refs is not None:
                if len(row_refs) != batch_size:
                    raise ValueError("逐行 Paged KV 引用数量与请求 batch 不一致。")
                for row_ref in row_refs:
                    if row_ref is None:
                        continue
                    if row_ref.request_id != request_id or row_ref.layer_index != index:
                        raise ValueError("逐行 Paged KV 引用的 request_id 或 layer_index 与请求不一致。")
            ref = state.attention.paged_kv_ref
            if ref is not None:
                if ref.request_id != request_id or ref.layer_index != index:
                    raise ValueError("Paged KV 引用的 request_id 或 layer_index 与请求不一致。")
                history = max(history, int(ref.token_count))
                window = max(window, int(ref.window_token_count))
            elif row_refs is not None:
                valid_refs = [value for value in row_refs if value is not None]
                if valid_refs:
                    history = max(history, max(int(value.token_count) for value in valid_refs))
                    window = max(window, max(int(value.window_token_count) for value in valid_refs))
            elif state.attention.dense_kv_state:
                dense_length = state.attention.dense_kv_state[0].size(-2)
                window = max(window, dense_length)
                history = max(history, state.attention.dense_token_count)
    return history, window
