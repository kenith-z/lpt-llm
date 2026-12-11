"""LPT v2 推理会话状态管理。"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .request import validate_inference_inputs


@dataclass
class InferenceSession:
    """封装 prefill/decode 所需的 request-bound 状态。"""

    model: object
    request_id: str = "chat"
    token_ids: list[int] = field(default_factory=list)
    thinking_mode_ids: list[int] = field(default_factory=list)
    target_channel_ids: list[int] = field(default_factory=list)
    layer_states: tuple | None = None
    mtp_hidden_states: tuple | None = None

    def _release_model_state(self):
        """释放模型内与本 request_id 绑定的 Paged KV、RetNet 和 xLSTM 状态。"""
        self.model.reset_request_state(self.request_id)
        self.model.release_retnet_assist_state(self.request_id, reason="session_reset")
        self.model.release_xlstm_memory_state(self.request_id, reason="session_reset")

    def reset(self):
        """清空本会话缓存。"""
        self._release_model_state()
        self.token_ids.clear()
        self.thinking_mode_ids.clear()
        self.target_channel_ids.clear()
        self.layer_states = None
        self.mtp_hidden_states = None

    @property
    def device(self):
        """返回模型当前主设备。"""
        return next(self.model.parameters()).device

    def prefill(self, input_ids, *, thinking_mode_ids=None, target_channel_ids=None):
        """先校验请求，再替换已有历史，避免错误 prompt 清空可用状态。"""
        tokens = [int(value) for value in input_ids]
        thinking = [0] * len(tokens) if thinking_mode_ids is None else list(map(int, thinking_mode_ids))
        channels = [0] * len(tokens) if target_channel_ids is None else list(map(int, target_channel_ids))
        inputs = torch.tensor([tokens], dtype=torch.long)
        modes = torch.tensor([thinking], dtype=torch.long)
        targets = torch.tensor([channels], dtype=torch.long)
        validate_inference_inputs(
            self.model, inputs, thinking_mode_ids=modes, target_channel_ids=targets, request_id=self.request_id,
        )
        self.reset()
        optimization = getattr(self.model, "inference_optimization_config", None)
        collect_hidden = (
            (getattr(optimization, "dspark_block_size", 0) or 0) > 1
            and getattr(self.model, "markov_head", None) is not None
        )
        result = self.model.prefill(
            inputs.to(self.device), thinking_mode_ids=modes.to(self.device),
            output_hidden_states=collect_hidden,
            target_channel_ids=targets.to(self.device), request_id=self.request_id,
        )
        logits, states = result[:2]
        if collect_hidden:
            self.mtp_hidden_states = tuple(value[:, -1:].clone() for value in result[2])
        self.token_ids, self.thinking_mode_ids, self.target_channel_ids = tokens, thinking, channels
        self.layer_states = tuple(states)
        return logits

    def rebuild_on_switch(self, *, last_thinking_mode_id=None, last_target_channel_id=None):
        """以完整历史重建 KV，控制通道的更新与重建同时生效。"""
        if not self.token_ids:
            raise ValueError("当前 session 没有可重建的上下文。")
        thinking = self.thinking_mode_ids.copy()
        channels = self.target_channel_ids.copy()
        if last_thinking_mode_id is not None:
            thinking[-1] = int(last_thinking_mode_id)
        if last_target_channel_id is not None:
            channels[-1] = int(last_target_channel_id)
        return self.prefill(self.token_ids, thinking_mode_ids=thinking, target_channel_ids=channels)

    def append(self, token_id, *, thinking_mode_id=0, target_channel_id=0):
        """在 CPU 校验 token 后提交 decode；失败的输入不会推进会话历史。"""
        inputs = torch.tensor([[int(token_id)]], dtype=torch.long)
        modes = torch.tensor([[int(thinking_mode_id)]], dtype=torch.long)
        targets = torch.tensor([[int(target_channel_id)]], dtype=torch.long)
        mask = torch.ones(1, len(self.token_ids) + 1, dtype=torch.long)
        validate_inference_inputs(
            self.model, inputs, attention_mask=mask, thinking_mode_ids=modes, target_channel_ids=targets,
            layer_states=self.layer_states, request_id=self.request_id,
        )
        collect_hidden = self.mtp_hidden_states is not None
        result = self.model.decode(
            inputs.to(self.device), attention_mask=mask.to(self.device),
            output_hidden_states=collect_hidden,
            thinking_mode_ids=modes.to(self.device), target_channel_ids=targets.to(self.device),
            layer_states=self.layer_states, request_id=self.request_id,
        )
        logits, states = result[:2]
        if collect_hidden:
            self.mtp_hidden_states = result[2]
        self.token_ids.append(int(token_id))
        self.thinking_mode_ids.append(int(thinking_mode_id))
        self.target_channel_ids.append(int(target_channel_id))
        self.layer_states = tuple(states)
        return logits

    def export_state(self):
        """导出轻量调试状态。"""
        return {
            "request_id": self.request_id,
            "token_count": len(self.token_ids),
            "has_layer_states": self.layer_states is not None,
        }
