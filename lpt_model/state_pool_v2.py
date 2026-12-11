"""LPT v2 request-bound Assist 状态池。

本文件同时维护 RetNetAssist 与 xLSTMMemory 两类状态池。二者都以 request_id
为生命周期边界，但不会被 Paged KV 的 page 裁剪、重写或释放连带影响；只有
prefill/decode 显式更新、preempt 标记、release/reset 才会改变这些辅助状态。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from time import time

from .state_v2 import LayerStateV2, RetNetAssistState, xLSTMMemoryState


RETNET_POOL_PHASE_PREFILL = "prefill"
RETNET_POOL_PHASE_DECODE = "decode"
RETNET_POOL_PHASE_PREEMPTED = "preempted"
RETNET_POOL_PHASE_RELEASED = "released"
RETNET_POOL_PHASE_RESET = "reset"

XLSTM_POOL_PHASE_PREFILL = "prefill"
XLSTM_POOL_PHASE_DECODE = "decode"
XLSTM_POOL_PHASE_PREEMPTED = "preempted"
XLSTM_POOL_PHASE_RELEASED = "released"
XLSTM_POOL_PHASE_RESET = "reset"


@dataclass(frozen=True)
class RetNetAssistPoolMetadata:
    """单个 request 在 RetNetAssist 状态池中的生命周期元数据。"""

    request_id: str
    phase: str
    token_count: int = 0
    state_count: int = 0
    update_count: int = 0
    preempt_count: int = 0
    released: bool = False
    release_reason: str | None = None
    created_at: float = 0.0
    updated_at: float = 0.0

    def to_dict(self):
        """序列化 RetNet 状态池生命周期指标。"""
        return {
            "request_id": self.request_id,
            "phase": self.phase,
            "token_count": self.token_count,
            "state_count": self.state_count,
            "update_count": self.update_count,
            "preempt_count": self.preempt_count,
            "released": self.released,
            "release_reason": self.release_reason,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class RetNetAssistStatePool:
    """按 request_id 隔离的 RetNetAssist 状态池。

    Paged KV 裁剪和释放不经过本池；request 结束时应显式调用 release/reset。
    """

    def __init__(self, num_layers, *, layer_to_state_slot=None, state_slot_count=None):
        """创建 RetNet 状态池，并固定 layer 到 state_slot 的映射。"""
        self.num_layers = num_layers
        self.layer_to_state_slot = tuple(range(num_layers)) if layer_to_state_slot is None else tuple(layer_to_state_slot)
        self.state_slot_count = max(self.layer_to_state_slot) + 1 if state_slot_count is None else state_slot_count
        self._states: dict[tuple[str, int], RetNetAssistState] = {}
        self._metadata: dict[str, RetNetAssistPoolMetadata] = {}

    @property
    def request_count(self):
        """当前池中有生命周期记录的 request 数量。"""
        return len(self._metadata)

    @property
    def state_count(self):
        """当前池中实际保留的 RetNet state 数量。"""
        return len(self._states)

    def _metadata_for(self, request_id):
        """读取或创建 request 元数据。"""
        now = time()
        metadata = self._metadata.get(request_id)
        if metadata is not None:
            return metadata
        metadata = RetNetAssistPoolMetadata(
            request_id=request_id,
            phase=RETNET_POOL_PHASE_RESET,
            created_at=now,
            updated_at=now,
        )
        self._metadata[request_id] = metadata
        return metadata

    def _set_metadata(self, request_id, *, phase, token_count=None, state_count=None, released=False, release_reason=None):
        """更新 request 生命周期字段，并递增 update_count。"""
        previous = self._metadata_for(request_id)
        now = time()
        metadata = replace(
            previous,
            phase=phase,
            token_count=previous.token_count if token_count is None else int(token_count),
            state_count=previous.state_count if state_count is None else int(state_count),
            update_count=previous.update_count + 1,
            released=bool(released),
            release_reason=release_reason,
            updated_at=now,
        )
        self._metadata[previous.request_id] = metadata
        return metadata

    def _store_layer_states(self, request_id, layer_states, *, phase):
        """保存模型生成或入口已验证的层状态。"""
        max_token_count = 0
        state_slots = set()
        for layer_index, layer_state in enumerate(layer_states):
            if layer_state is None or layer_state.retnet_assist is None:
                continue
            retnet_state = layer_state.retnet_assist
            expected_slot = self.layer_to_state_slot[layer_index]
            # 同一 state_slot 可能服务多个层；池中只保存槽位状态，bind 时再替换 layer_index。
            self._states[(request_id, expected_slot)] = retnet_state
            max_token_count = max(max_token_count, int(retnet_state.token_count))
            state_slots.add(expected_slot)

        return self._set_metadata(
            request_id,
            phase=phase,
            token_count=max_token_count,
            state_count=len(state_slots),
        )

    def get(self, request_id, layer_index):
        """按 layer_index 获取其映射 state_slot 中的 RetNet 状态。"""
        request_id = str(request_id)
        layer_index = int(layer_index)
        return self._states.get((request_id, self.layer_to_state_slot[layer_index]))

    def get_request_states(self, request_id):
        """按 state_slot 顺序返回某个 request 的 RetNet 状态。"""
        request_id = str(request_id)
        return tuple(
            self._states[(request_id, state_slot)]
            for state_slot in range(self.state_slot_count)
            if (request_id, state_slot) in self._states
        )

    def _bind_layer_states(self, request_id, layer_states):
        """把已验证的输入状态与池内状态合并。"""
        if layer_states is None:
            normalized_states = [LayerStateV2() for _ in range(self.num_layers)]
        else:
            normalized_states = [
                LayerStateV2() if layer_state is None else layer_state
                for layer_state in layer_states
            ]

        merged_states = []
        for layer_index, layer_state in enumerate(normalized_states):
            state_slot = self.layer_to_state_slot[layer_index]
            pooled_state = self._states.get((request_id, state_slot))
            if pooled_state is None:
                merged_states.append(layer_state)
            else:
                merged_states.append(
                    replace(
                        layer_state,
                        # 共享状态绑定到具体层时只改 layer_index，summary 张量不复制。
                        retnet_assist=replace(pooled_state, layer_index=layer_index),
                    )
                )
        return tuple(merged_states)

    def mark_preempted(self, request_id):
        """标记 request 被抢占；状态保留在池内，后续 decode 可继续使用。"""
        request_id = str(request_id)
        previous = self._metadata_for(request_id)
        metadata = replace(
            previous,
            phase=RETNET_POOL_PHASE_PREEMPTED,
            preempt_count=previous.preempt_count + 1,
            updated_at=time(),
        )
        self._metadata[request_id] = metadata
        return metadata

    def release(self, request_id, reason="request_finished"):
        """释放指定 request 的 RetNetAssist 状态，并返回释放前的状态。"""
        request_id = str(request_id)
        released_states = []
        for key, state in list(self._states.items()):
            if key[0] != request_id:
                continue
            released_states.append(state.mark_released(reason, state.token_count))
            self._states.pop(key, None)
        self._set_metadata(
            request_id,
            phase=RETNET_POOL_PHASE_RELEASED,
            state_count=0,
            released=True,
            release_reason=str(reason),
        )
        return tuple(released_states)

    def reset(self, request_id=None):
        """重置状态池；指定 request_id 时只清理该请求。"""
        if request_id is None:
            self._states.clear()
            self._metadata.clear()
            return

        request_id = str(request_id)
        for key in list(self._states):
            if key[0] == request_id:
                self._states.pop(key, None)
        self._set_metadata(
            request_id,
            phase=RETNET_POOL_PHASE_RESET,
            state_count=0,
            released=False,
            release_reason=None,
        )

    def to_runtime_metadata(self):
        """导出状态池元数据，checkpoint 只记录生命周期摘要，不保存状态张量。"""
        return {
            "num_layers": self.num_layers,
            "state_slot_count": self.state_slot_count,
            "layer_to_state_slot": list(self.layer_to_state_slot),
            "request_count": self.request_count,
            "state_count": self.state_count,
            "requests": {
                request_id: metadata.to_dict()
                for request_id, metadata in sorted(self._metadata.items())
            },
        }


@dataclass(frozen=True)
class xLSTMMemoryPoolMetadata:
    """单个 request 在 xLSTMMemory 状态池中的生命周期元数据。"""

    request_id: str
    phase: str
    token_count: int = 0
    state_count: int = 0
    update_count: int = 0
    preempt_count: int = 0
    decay_count: int = 0
    reset_count: int = 0
    released: bool = False
    release_reason: str | None = None
    created_at: float = 0.0
    updated_at: float = 0.0

    def to_dict(self):
        """序列化 xLSTM 状态池生命周期指标。"""
        return {
            "request_id": self.request_id,
            "phase": self.phase,
            "token_count": self.token_count,
            "state_count": self.state_count,
            "update_count": self.update_count,
            "preempt_count": self.preempt_count,
            "decay_count": self.decay_count,
            "reset_count": self.reset_count,
            "released": self.released,
            "release_reason": self.release_reason,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class xLSTMMemoryStatePool:
    """按 request_id 隔离的 xLSTMMemory 状态池。"""

    def __init__(self, num_layers):
        """创建按 request/layer 隔离的 xLSTM 状态池。"""
        self.num_layers = num_layers
        self._states: dict[tuple[str, int], xLSTMMemoryState] = {}
        self._metadata: dict[str, xLSTMMemoryPoolMetadata] = {}

    @property
    def request_count(self):
        """当前池中有生命周期记录的 request 数量。"""
        return len(self._metadata)

    @property
    def state_count(self):
        """当前池中实际保留的 xLSTM state 数量。"""
        return len(self._states)

    def _metadata_for(self, request_id):
        """读取或创建 xLSTM request 元数据。"""
        now = time()
        metadata = self._metadata.get(request_id)
        if metadata is not None:
            return metadata
        metadata = xLSTMMemoryPoolMetadata(
            request_id=request_id,
            phase=XLSTM_POOL_PHASE_RESET,
            created_at=now,
            updated_at=now,
        )
        self._metadata[request_id] = metadata
        return metadata

    def _set_metadata(
        self,
        request_id,
        *,
        phase,
        token_count=None,
        state_count=None,
        decay_count=None,
        reset_count=None,
        released=False,
        release_reason=None,
    ):
        """更新 xLSTM request 生命周期字段。"""
        previous = self._metadata_for(request_id)
        metadata = replace(
            previous,
            phase=phase,
            token_count=previous.token_count if token_count is None else int(token_count),
            state_count=previous.state_count if state_count is None else int(state_count),
            update_count=previous.update_count + 1,
            decay_count=previous.decay_count if decay_count is None else int(decay_count),
            reset_count=previous.reset_count if reset_count is None else int(reset_count),
            released=bool(released),
            release_reason=release_reason,
            updated_at=time(),
        )
        self._metadata[previous.request_id] = metadata
        return metadata

    def _store_layer_states(self, request_id, layer_states, *, phase):
        """保存模型生成或入口已验证的层状态。"""
        max_token_count = 0
        state_count = 0
        decay_count = 0
        reset_count = 0
        for layer_index, layer_state in enumerate(layer_states):
            if layer_state is None or layer_state.xlstm_memory is None:
                continue
            memory_state = layer_state.xlstm_memory
            # xLSTM 状态粒度当前按启用层独立，不参与 RetNet 的 group/per-layer 共享映射。
            self._states[(request_id, layer_index)] = memory_state
            max_token_count = max(max_token_count, int(memory_state.token_count))
            decay_count = max(decay_count, int(memory_state.decay_count))
            reset_count = max(reset_count, int(memory_state.reset_count))
            state_count += 1

        return self._set_metadata(
            request_id,
            phase=phase,
            token_count=max_token_count,
            state_count=state_count,
            decay_count=decay_count,
            reset_count=reset_count,
        )

    def get(self, request_id, layer_index):
        """按 request/layer 获取 xLSTM 状态。"""
        request_id = str(request_id)
        return self._states.get((request_id, int(layer_index)))

    def get_request_states(self, request_id):
        """按层顺序返回某个 request 的全部 xLSTM 状态。"""
        request_id = str(request_id)
        return tuple(
            self._states[(request_id, layer_index)]
            for layer_index in range(self.num_layers)
            if (request_id, layer_index) in self._states
        )

    def _bind_layer_states(self, request_id, layer_states):
        """把已验证的输入状态与池内状态合并。"""
        if layer_states is None:
            normalized_states = [LayerStateV2() for _ in range(self.num_layers)]
        else:
            normalized_states = [
                LayerStateV2() if layer_state is None else layer_state
                for layer_state in layer_states
            ]

        merged_states = []
        for layer_index, layer_state in enumerate(normalized_states):
            pooled_state = self._states.get((request_id, layer_index))
            if pooled_state is None:
                merged_states.append(layer_state)
            else:
                merged_states.append(replace(layer_state, xlstm_memory=pooled_state))
        return tuple(merged_states)

    def mark_preempted(self, request_id):
        """标记 request 被抢占；状态保留在池内，后续 decode 可继续使用。"""
        previous = self._metadata_for(request_id)
        metadata = replace(
            previous,
            phase=XLSTM_POOL_PHASE_PREEMPTED,
            preempt_count=previous.preempt_count + 1,
            updated_at=time(),
        )
        self._metadata[previous.request_id] = metadata
        return metadata

    def release(self, request_id, reason="request_finished"):
        """释放指定 request 的 xLSTMMemory 状态，并返回释放前的状态。"""
        request_id = str(request_id)
        released_states = []
        for key, state in list(self._states.items()):
            if key[0] != request_id:
                continue
            released_states.append(state.mark_released(reason, state.token_count))
            self._states.pop(key, None)
        self._set_metadata(
            request_id,
            phase=XLSTM_POOL_PHASE_RELEASED,
            state_count=0,
            released=True,
            release_reason=str(reason),
        )
        return tuple(released_states)

    def reset(self, request_id=None):
        """重置状态池；指定 request_id 时只清理该请求。"""
        if request_id is None:
            self._states.clear()
            self._metadata.clear()
            return

        request_id = str(request_id)
        for key in list(self._states):
            if key[0] == request_id:
                self._states.pop(key, None)
        self._set_metadata(
            request_id,
            phase=XLSTM_POOL_PHASE_RESET,
            state_count=0,
            released=False,
            release_reason=None,
        )

    def to_runtime_metadata(self):
        """导出 xLSTM 状态池元数据，不保存 memory 张量本体。"""
        return {
            "num_layers": self.num_layers,
            "request_count": self.request_count,
            "state_count": self.state_count,
            "requests": {
                request_id: metadata.to_dict()
                for request_id, metadata in sorted(self._metadata.items())
            },
        }
