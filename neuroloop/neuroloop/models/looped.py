"""Plain, looped and MoLT-style transformers sharing one code path.

kind = "plain"   : `n_blocks` distinct blocks, run once (depth is ignored -> 1).
kind = "carry"   : h(r) = F(h(r-1)). Shared blocks, looped. (MoLT's "2-loop residual" baseline.)
kind = "reread"  : h(r) = F(h(r-1) + e) for r > 1. Input re-supplied each loop.
kind = "xkv"     : carry + each block also reads its own previous-loop K/V at j <= t
                   (our own cross-loop sequence-memory variant; not a MoLT variant).
kind = "molt_r"  : MoLT-R style (Zhu et al., arXiv 2611.34923). Loop r > 1 starts from the
                   previous loop's *normalized* output. Joint softmax over
                     - sequence KV: this layer, current loop, j <= t
                     - depth KV at token t: earlier layers of the current loop
                       + all layers of the preceding loop (r - 1), reused, not re-projected.
kind = "umolt"   : U-MoLT (models/umolt.py): a molt_kv encoder + a cross-only decoder.
kind = "molt_kv" : MoLT-KV style. Every loop restarts from the embeddings; the ONLY channel
                   between loops is memory KV. Joint softmax over
                     - prefix KV at j < t: loop 1 -> this layer's current-loop K/V;
                       loop r > 1 -> memory K/V = separate projections (shared across
                       loops) of the previous loop's normalized output z(r-1)
                     - depth KV at token t: current-loop layers 0..l (own layer included).

Details the paper leaves open (documented assumptions): MoLT-R depth KV excludes the
reading layer's own current-loop KV; MoLT-KV memory projections are one Linear per layer;
no GQA / QK-norm / SwiGLU (kept identical across kinds for a controlled comparison).

forward(tokens, depth, capture=dict, patch=fn) exposes every (loop, block, site):
  sites: "k", "v" (local K/V, before attention), "mk", "mv" (MoLT-KV memory, loops r > 1),
         "h" (residual after the block).
  capture[(r, b)] = {site: tensor.detach(), ...}
  patch(r, b, site, tensor) -> tensor  (return the input unchanged to leave it alone)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

KINDS = ("plain", "carry", "reread", "xkv", "molt_r", "molt_kv", "umolt")
LOOPED = KINDS[1:]

PatchFn = Callable[[int, int, str, torch.Tensor], torch.Tensor]


@dataclass
class ModelConfig:
    kind: str = "carry"
    vocab_size: int = 123
    d_model: int = 256
    n_heads: int = 4
    d_ff: int = 1024
    n_blocks: int = 2          # encoder / looped stack depth (L_E for umolt)
    n_dec_blocks: int = 2      # umolt only: cross-only decoder depth (L_D)
    max_len: int = 160
    dropout: float = 0.0
    use_memory: bool = True    # molt_kv / umolt: False = ablation with NO cross-loop channel

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")


def _mask(t: int, strict: bool, device) -> torch.Tensor:
    """Boolean (t, t): True where position i may attend to j (j <= i, or j < i if strict)."""
    return torch.ones(t, t, dtype=torch.bool, device=device).tril(-1 if strict else 0)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig, memory: bool = False) -> None:
        super().__init__()
        self.h = cfg.n_heads
        self.dh = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.out = nn.Linear(cfg.d_model, cfg.d_model)
        self.mem = nn.Linear(cfg.d_model, 2 * cfg.d_model) if memory else None
        self.drop = nn.Dropout(cfg.dropout)

    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.h, self.dh).transpose(1, 2)  # (B, H, T, dh)

    def project(self, x: torch.Tensor):
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        return self.split_heads(q), self.split_heads(k), self.split_heads(v)

    def project_memory(self, z: torch.Tensor):
        mk, mv = self.mem(z).chunk(2, dim=-1)
        return self.split_heads(mk), self.split_heads(mv)

    def mix(self, q, seq_sources, depth_k=None, depth_v=None) -> torch.Tensor:
        """One joint softmax over several key/value sources.

        seq_sources: list of (k, v, strict) with k, v of shape (B, H, T, dh), attended
                     across positions with a causal mask (strict -> j < i).
        depth_k/v:   (B, H, T, S, dh): S extra keys *at the same position* t.
        """
        t = q.shape[-2]
        scale = 1.0 / math.sqrt(self.dh)
        scores, values = [], []
        for k, v, strict in seq_sources:
            s = (q @ k.transpose(-2, -1)) * scale
            scores.append(s.masked_fill(~_mask(t, strict, q.device), float("-inf")))
            values.append(v)
        if depth_k is not None:
            scores.append(torch.einsum("bhtd,bhtsd->bhts", q, depth_k) * scale)
        attn = self.drop(F.softmax(torch.cat(scores, dim=-1), dim=-1))
        out, start = 0.0, 0
        for v in values:
            out = out + attn[..., start : start + t] @ v
            start += t
        if depth_k is not None:
            out = out + torch.einsum("bhts,bhtsd->bhtd", attn[..., start:], depth_v)
        b = q.shape[0]
        return self.out(out.transpose(1, 2).reshape(b, t, self.h * self.dh))

    def attend(self, q, k, v, prev_k=None, prev_v=None) -> torch.Tensor:
        """Causal attention; optionally joint with previous-loop K/V (xkv)."""
        sources = [(k, v, False)]
        if prev_k is not None:
            sources.append((prev_k, prev_v, False))
        return self.mix(q, sources)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, memory: bool = False) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = Attention(cfg, memory=memory)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ff = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_ff),
            nn.GELU(),
            nn.Linear(cfg.d_ff, cfg.d_model),
            nn.Dropout(cfg.dropout),
        )


def _stack(kvs: list[tuple[torch.Tensor, torch.Tensor]]):
    if not kvs:
        return None, None
    return torch.stack([k for k, _ in kvs], dim=3), torch.stack([v for _, v in kvs], dim=3)


class LoopedLM(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = nn.Embedding(cfg.max_len, cfg.d_model)
        memory = cfg.kind == "molt_kv" and cfg.use_memory
        self.blocks = nn.ModuleList(Block(cfg, memory=memory) for _ in range(cfg.n_blocks))
        self.loop_norm = nn.LayerNorm(cfg.d_model) if cfg.kind in ("molt_r", "molt_kv") else None
        self.norm = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.embed.weight  # tied embeddings
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    @property
    def kind(self) -> str:
        return self.cfg.kind

    def effective_depth(self, depth: int) -> int:
        return 1 if self.kind == "plain" else depth

    def readout(self, h: torch.Tensor) -> torch.Tensor:
        """Apply the final norm + LM head to any residual state (per-loop readout)."""
        return self.head(self.norm(h))

    def forward(
        self,
        tokens: torch.Tensor,
        depth: int = 1,
        capture: Optional[dict] = None,
        patch: Optional[PatchFn] = None,
        loop_outputs: Optional[list] = None,
    ) -> torch.Tensor:
        """Return final-loop logits. If `loop_outputs` is a list, the raw residual at the
        end of every loop is appended to it (used by the U-MoLT decoder)."""
        b, t = tokens.shape
        if t > self.cfg.max_len:
            raise ValueError(f"sequence length {t} exceeds max_len {self.cfg.max_len}")
        depth = self.effective_depth(depth)
        if depth < 1:
            raise ValueError("depth must be >= 1")
        P = patch if patch is not None else (lambda r, bi, site, x: x)
        kind = self.kind
        e = self.embed(tokens) + self.pos(torch.arange(t, device=tokens.device))[None]
        h = e
        prev_kv: list = [None] * len(self.blocks)  # xkv: same-layer K/V of loop r-1
        prev_local: list = []                       # molt_r: all layers' K/V of loop r-1
        z_prev = None                               # molt_kv: normalized output of loop r-1
        for r in range(1, depth + 1):
            if r > 1:
                if kind == "reread":
                    h = h + e
                elif kind == "molt_r":
                    h = self.loop_norm(h)
                elif kind == "molt_kv":
                    z_prev = self.loop_norm(h)
                    h = e
            cur_local: list = []
            for bi, block in enumerate(self.blocks):
                att = block.attn
                q, k, v = att.project(block.ln1(h))
                k, v = P(r, bi, "k", k), P(r, bi, "v", v)
                site = {"k": k, "v": v}
                if kind == "molt_r":
                    dk, dv = _stack(cur_local + (prev_local if r > 1 else []))
                    a = att.mix(q, [(k, v, False)], dk, dv)
                elif kind == "molt_kv":
                    if r == 1 or not self.cfg.use_memory:
                        prefix = (k, v)
                    else:
                        mk, mv = att.project_memory(z_prev)
                        mk, mv = P(r, bi, "mk", mk), P(r, bi, "mv", mv)
                        site.update(mk=mk, mv=mv)
                        prefix = (mk, mv)
                    dk, dv = _stack(cur_local + [(k, v)])
                    a = att.mix(q, [(prefix[0], prefix[1], True)], dk, dv)
                elif kind == "xkv" and prev_kv[bi] is not None:
                    a = att.attend(q, k, v, *prev_kv[bi])
                else:
                    a = att.attend(q, k, v)
                h = h + a
                h = h + block.ff(block.ln2(h))
                h = P(r, bi, "h", h)
                site["h"] = h
                cur_local.append((k, v))
                if kind == "xkv":
                    prev_kv[bi] = (k, v)
                if capture is not None:
                    capture[(r, bi)] = {s: x.detach() for s, x in site.items()}
            prev_local = cur_local
            if loop_outputs is not None:
                loop_outputs.append(h)
        return self.readout(h)

    def forward_loops(self, tokens: torch.Tensor, depth: int = 1, capture: Optional[dict] = None,
                      patch: Optional[PatchFn] = None, decode: str = "all") -> list[torch.Tensor]:
        """Per-loop logits: the final norm + head applied to the residual at the end of each
        loop. Lets loop forcing and per-loop read-outs treat every model kind the same way."""
        outs: list = []
        self.forward(tokens, depth, capture=capture, patch=patch, loop_outputs=outs)
        chosen = outs if decode == "all" else outs[-1:]
        return [self.readout(h) for h in chosen]


def build_model(cfg: ModelConfig | dict) -> nn.Module:
    if isinstance(cfg, dict):
        cfg = ModelConfig(**cfg)
    if cfg.kind == "umolt":
        from .umolt import UMoLT

        return UMoLT(cfg)
    if cfg.kind not in ("plain", "carry", "reread", "xkv", "molt_r", "molt_kv"):
        raise ValueError(f"LoopedLM does not implement kind {cfg.kind!r}")
    return LoopedLM(cfg)
