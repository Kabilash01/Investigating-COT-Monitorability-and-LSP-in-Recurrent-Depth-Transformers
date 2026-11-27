"""Original transformer blocks with independently selectable recurrence rules."""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import torch
from torch import nn
from torch.nn import functional as F


def rope(x):
    t, d = x.shape[-2:]
    freq = 1.0 / (10000 ** (torch.arange(0, d, 2, device=x.device) / d))
    angle = torch.arange(t, device=x.device)[:, None] * freq[None]
    cosine, sine = angle.cos(), angle.sin()
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * cosine - b * sine, a * sine + b * cosine], -1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, d, n_head):
        super().__init__()
        self.n_head = n_head
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.q_norm, self.k_norm = nn.RMSNorm(d // n_head), nn.RMSNorm(d // n_head)
        self.k_conv = nn.Conv1d(d, d, 4, groups=d, padding=3, bias=False)
        self.v_conv = nn.Conv1d(d, d, 4, groups=d, padding=3, bias=False)

    def forward(self, x):
        batch, length, channels = x.shape
        q, k, v = self.qkv(x).split(channels, dim=-1)
        k = self.k_conv(k.transpose(1, 2))[..., :length].transpose(1, 2)
        v = self.v_conv(v.transpose(1, 2))[..., :length].transpose(1, 2)
        q, k, v = (z.view(batch, length, self.n_head, channels // self.n_head).transpose(1, 2) for z in (q, k, v))
        q, k = rope(self.q_norm(q)), rope(self.k_norm(k))
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(out.transpose(1, 2).reshape(batch, length, channels))


class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        h = 64 * math.ceil(8 * d / 3 / 64)
        self.gate, self.up, self.down = nn.Linear(d, h, bias=False), nn.Linear(d, h, bias=False), nn.Linear(h, d, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, d, n_head):
        super().__init__()
        self.n1, self.attn, self.n2, self.mlp = nn.RMSNorm(d), Attention(d, n_head), nn.RMSNorm(d), MLP(d)

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))


def timestep_embedding(step: int, d: int, device):
    half = d // 2
    frequencies = torch.exp(-math.log(10000) * torch.arange(half, device=device) / half)
    angles = step * frequencies
    result = torch.cat([angles.sin(), angles.cos()])
    return F.pad(result, (0, d - result.numel()))


@dataclass
class ModelConfig:
    vocab: int = 143
    d: int = 128
    heads: int = 4
    pre: int = 1
    loop: int = 2
    post: int = 1
    passes: int = 4
    recurrence: str = "original"
    input_scale: float = 1.0
    learn_input_scale: bool = False
    step_scale: float = 0.0

    def validate(self):
        if self.recurrence not in {"original", "direct", "injected", "gated"}:
            raise ValueError(self.recurrence)
        if self.d % self.heads or (self.d // self.heads) % 2 or min(self.pre, self.loop, self.post) < 0 or self.passes < 1:
            raise ValueError("invalid transformer dimensions or depth")


class RecurrentTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab, cfg.d)
        self.pre = nn.ModuleList(Block(cfg.d, cfg.heads) for _ in range(cfg.pre))
        self.loop = nn.ModuleList(Block(cfg.d, cfg.heads) for _ in range(cfg.loop))
        self.post = nn.ModuleList(Block(cfg.d, cfg.heads) for _ in range(cfg.post))
        if cfg.recurrence == "original":
            self.keep = nn.Parameter(torch.ones(cfg.d))
            self.let_in = nn.Parameter(torch.ones(cfg.d))
            self.msg_norm = nn.RMSNorm(cfg.d)
        elif cfg.recurrence == "injected":
            self.state_norm = nn.RMSNorm(cfg.d)
            scale = torch.tensor(cfg.input_scale)
            if cfg.learn_input_scale:
                self.input_scale = nn.Parameter(scale)
            else:
                self.register_buffer("input_scale", scale)
        elif cfg.recurrence == "gated":
            self.gate = nn.Linear(2 * cfg.d, cfg.d)
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(self.gate.bias, 2.0)  # initial state retention ~0.88
        self.norm, self.head = nn.RMSNorm(cfg.d), nn.Linear(cfg.d, cfg.vocab, bias=False)

    def applications(self, passes=None):
        return len(self.pre) + len(self.loop) * (passes or self.cfg.passes) + len(self.post)

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def _decode(self, state):
        x = state
        for block in self.post:
            x = block(x)
        return self.head(self.norm(x))

    def forward(self, input_ids, passes=None, *, return_hidden_states=False,
                return_intermediate_logits=False, return_gate_values=False,
                detach_hidden_states=False):
        passes = self.cfg.passes if passes is None else passes
        if passes < 1:
            raise ValueError("passes must be positive")
        start = self.emb(input_ids)
        for block in self.pre:
            start = block(start)
        state = start
        hidden_states = [] if return_hidden_states else None
        intermediate = [] if return_intermediate_logits else None
        gate_values = [] if return_gate_values else None
        for p in range(passes):
            if self.cfg.recurrence == "original":
                # Exact baseline recurrence, including the first-pass identity.
                z = start if p == 0 else self.keep * start + self.let_in * self.msg_norm(state)
            elif self.cfg.recurrence == "direct":
                z = state
            elif self.cfg.recurrence == "injected":
                z = state if p == 0 else self.state_norm(state + self.input_scale * start)
            else:
                if p == 0:
                    z = start
                else:
                    gate = torch.sigmoid(self.gate(torch.cat([start, state], -1)))
                    z = (1 - gate) * start + gate * state
                    if gate_values is not None:
                        gate_values.append({"pass_index": p + 1, "layer_index": 0,
                                            "values": gate.detach() if detach_hidden_states else gate})
            if self.cfg.step_scale:
                z = z + self.cfg.step_scale * timestep_embedding(p, self.cfg.d, z.device).to(z.dtype)
            for block in self.loop:
                z = block(z)
            state = z
            if hidden_states is not None:
                hidden_states.append(state.detach() if detach_hidden_states else state)
            if intermediate is not None:
                intermediate.append(self._decode(state))
        logits = intermediate[-1] if intermediate is not None else self._decode(state)
        if not (return_hidden_states or return_intermediate_logits or return_gate_values):
            return logits
        return {"logits": logits, "hidden_states": hidden_states,
                "intermediate_logits": intermediate, "gate_values": gate_values,
                "num_passes": passes}


def baseline_configs(vocab):
    return {
        "plain": ModelConfig(vocab=vocab, passes=1, recurrence="original"),
        "original_looped": ModelConfig(vocab=vocab, passes=4, recurrence="original"),
        "direct": ModelConfig(vocab=vocab, passes=4, recurrence="direct"),
        "injected": ModelConfig(vocab=vocab, passes=4, recurrence="injected"),
        "gated": ModelConfig(vocab=vocab, passes=4, recurrence="gated"),
        "deep": ModelConfig(vocab=vocab, pre=1, loop=8, post=1, passes=1, recurrence="original"),
    }
