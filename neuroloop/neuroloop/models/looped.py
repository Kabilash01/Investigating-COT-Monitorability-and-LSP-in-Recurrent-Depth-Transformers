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
reading layer's own current-loop KV; MoLT-KV memory projections are one pair per layer.

arch_variant (identical across kinds, never mixed in one comparison; docs/notes/architecture_deviations.md):
  "paper"  : the paper's S-size backbone (pp. 7-8, 11): affine RMSNorm pre-norm and output norm;
             separate Q/K/V projections without biases; per-head affine RMS QK-norm, then RoPE
             (queries and local keys at their own position t, memory and decoder keys at their
             source position j; stored depth keys keep their writer's rotation); SwiGLU;
             grouped-query attention (n_kv_heads); no learned positions.
  "simple" : LayerNorm, learned absolute positions, fused QKV with biases, GELU, no QK-norm /
             RoPE / GQA (the v1.1 smoke models; fallback only).

forward(tokens, depth, capture=dict, patch=fn) exposes every (loop, block, site):
  sites: "k", "v" (local K/V, before attention), "mk", "mv" (MoLT-KV memory, loops r > 1),
         "h" (residual after the block). In "paper", "k" and "mk" are the QK-normalised keys
         BEFORE RoPE (position-free, so probes and patches compare across positions); the
         rotation is applied after the patch. With GQA, k/v/mk/mv have n_kv_heads heads.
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
VARIANTS = ("simple", "paper")
NORM_EPS = 1e-6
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
    # "simple" is the dataclass default only so that v1.1 checkpoints (saved without this
    # field) load unchanged; every main and smoke config sets "paper" (Phase 1.5).
    arch_variant: str = "simple"
    n_kv_heads: Optional[int] = None   # GQA key/value heads ("paper"); None = n_heads
    rope_theta: float = 10000.0        # "paper" only

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")
        if self.arch_variant not in VARIANTS:
            raise ValueError(f"arch_variant must be one of {VARIANTS}, got {self.arch_variant!r}")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_heads % self.kv_heads:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if self.arch_variant == "simple" and self.kv_heads != self.n_heads:
            raise ValueError("GQA (n_kv_heads < n_heads) exists only in arch_variant 'paper'")
        if self.arch_variant == "paper" and (self.d_model // self.n_heads) % 2:
            raise ValueError("RoPE needs an even head width")

    @property
    def kv_heads(self) -> int:
        return self.n_kv_heads or self.n_heads

    @property
    def paper(self) -> bool:
        return self.arch_variant == "paper"


def make_norm(cfg: ModelConfig, dim: Optional[int] = None) -> nn.Module:
    """Affine RMSNorm ("paper", p. 7: "Norm is an affine RMSNorm") or LayerNorm ("simple")."""
    dim = dim or cfg.d_model
    return nn.RMSNorm(dim, eps=NORM_EPS) if cfg.paper else nn.LayerNorm(dim)


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.down(F.silu(self.gate(x)) * self.up(x)))


def make_ff(cfg: ModelConfig) -> nn.Module:
    if cfg.paper:
        return SwiGLU(cfg)
    return nn.Sequential(nn.Linear(cfg.d_model, cfg.d_ff), nn.GELU(),
                         nn.Linear(cfg.d_ff, cfg.d_model), nn.Dropout(cfg.dropout))


def apply_rope(x: torch.Tensor, pos: torch.Tensor, theta: float) -> torch.Tensor:
    """Rotary embedding (rotate-half form) of x (B, H, T, dh) at positions pos (T,)."""
    half = x.shape[-1] // 2
    dt = torch.float64 if x.dtype == torch.float64 else torch.float32
    inv = theta ** (-torch.arange(half, device=x.device, dtype=dt) / half)
    ang = pos.to(dt)[:, None] * inv[None]
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def _mask(t: int, strict: bool, device) -> torch.Tensor:
    """Boolean (t, t): True where position i may attend to j (j <= i, or j < i if strict)."""
    return torch.ones(t, t, dtype=torch.bool, device=device).tril(-1 if strict else 0)


class Attention(nn.Module):
    """Self-attention / MoLA. "simple": fused QKV (+ memory KV) with biases. "paper": separate
    Q, K, V (and memory K, V) projections without biases; a separate per-head affine RMSNorm
    for every query or key projection (p. 8), then RoPE."""

    def __init__(self, cfg: ModelConfig, memory: bool = False) -> None:
        super().__init__()
        self.paper = cfg.paper
        self.theta = cfg.rope_theta
        self.h, self.hkv = cfg.n_heads, cfg.kv_heads
        self.dh = cfg.d_model // cfg.n_heads
        d, dq, dkv = cfg.d_model, cfg.d_model, self.hkv * self.dh
        self.qkv = self.mem = None
        if self.paper:
            self.q = nn.Linear(d, dq, bias=False)
            self.k = nn.Linear(d, dkv, bias=False)
            self.v = nn.Linear(d, dkv, bias=False)
            self.q_norm = nn.RMSNorm(self.dh, eps=NORM_EPS)
            self.k_norm = nn.RMSNorm(self.dh, eps=NORM_EPS)
            self.out = nn.Linear(dq, d, bias=False)
            if memory:
                self.mem_k = nn.Linear(d, dkv, bias=False)
                self.mem_v = nn.Linear(d, dkv, bias=False)
                self.mem_k_norm = nn.RMSNorm(self.dh, eps=NORM_EPS)
        else:
            self.qkv = nn.Linear(d, 3 * d)
            self.out = nn.Linear(d, d)
            self.mem = nn.Linear(d, 2 * d) if memory else None
        self.has_memory = memory
        self.drop = nn.Dropout(cfg.dropout)

    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        b, t, n = x.shape
        return x.view(b, t, n // self.dh, self.dh).transpose(1, 2)  # (B, H, T, dh)

    def rotate(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """RoPE at positions pos ("paper"); identity in "simple"."""
        return apply_rope(x, pos, self.theta) if self.paper else x

    def project(self, x: torch.Tensor, pos: Optional[torch.Tensor] = None):
        """(q, k, v). q is ready to use (normalised and rotated at its own position); k is
        normalised but NOT rotated (the "k" site) -- call rotate(k, pos) after patching."""
        if not self.paper:
            q, k, v = self.qkv(x).chunk(3, dim=-1)
            return self.split_heads(q), self.split_heads(k), self.split_heads(v)
        q = self.rotate(self.q_norm(self.split_heads(self.q(x))), pos)
        k = self.k_norm(self.split_heads(self.k(x)))
        return q, k, self.split_heads(self.v(x))

    def project_memory(self, z: torch.Tensor):
        """Memory (mk, mv) from z(r-1). mk is normalised, not yet rotated (Eq. 4: RoPE_j Norm(z_j W))."""
        if not self.paper:
            mk, mv = self.mem(z).chunk(2, dim=-1)
            return self.split_heads(mk), self.split_heads(mv)
        return self.mem_k_norm(self.split_heads(self.mem_k(z))), self.split_heads(self.mem_v(z))

    def _expand(self, x: torch.Tensor) -> torch.Tensor:
        """GQA: repeat each key/value head for its group of query heads (dim 1)."""
        return x if x.shape[1] == self.h else x.repeat_interleave(self.h // x.shape[1], dim=1)

    def mix(self, q, seq_sources, depth_k=None, depth_v=None) -> torch.Tensor:
        """One joint softmax over several key/value sources.

        seq_sources: list of (k, v, strict) with k, v of shape (B, H, T, dh), attended
                     across positions with a causal mask (strict -> j < i).
        depth_k/v:   (B, H, T, S, dh): S extra keys *at the same position* t.
        """
        t = q.shape[-2]
        scale = 1.0 / math.sqrt(self.dh)
        scores, values = [], []
        seq_sources = [(self._expand(k), self._expand(v), strict) for k, v, strict in seq_sources]
        if depth_k is not None:
            depth_k, depth_v = self._expand(depth_k), self._expand(depth_v)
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
        self.ln1 = make_norm(cfg)
        self.attn = Attention(cfg, memory=memory)
        self.ln2 = make_norm(cfg)
        self.ff = make_ff(cfg)


def _stack(kvs: list[tuple[torch.Tensor, torch.Tensor]]):
    if not kvs:
        return None, None
    return torch.stack([k for k, _ in kvs], dim=3), torch.stack([v for _, v in kvs], dim=3)


class LoopedLM(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = None if cfg.paper else nn.Embedding(cfg.max_len, cfg.d_model)
        memory = cfg.kind == "molt_kv" and cfg.use_memory
        self.blocks = nn.ModuleList(Block(cfg, memory=memory) for _ in range(cfg.n_blocks))
        self.loop_norm = make_norm(cfg) if cfg.kind in ("molt_r", "molt_kv") else None
        self.norm = make_norm(cfg)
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
        pos_offset: int = 0,
    ) -> torch.Tensor:
        """Return final-loop logits. If `loop_outputs` is a list, the raw residual at the
        end of every loop is appended to it (used by the U-MoLT decoder). `pos_offset` shifts
        every position (a test hook: with RoPE the output must not change)."""
        b, t = tokens.shape
        if t + pos_offset > self.cfg.max_len:
            raise ValueError(f"sequence length {t} exceeds max_len {self.cfg.max_len}")
        depth = self.effective_depth(depth)
        if depth < 1:
            raise ValueError("depth must be >= 1")
        P = patch if patch is not None else (lambda r, bi, site, x: x)
        kind = self.kind
        pos = torch.arange(pos_offset, pos_offset + t, device=tokens.device)
        e = self.embed(tokens)
        if self.pos is not None:
            e = e + self.pos(pos)[None]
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
                q, k, v = att.project(block.ln1(h), pos)
                k, v = P(r, bi, "k", k), P(r, bi, "v", v)
                site = {"k": k, "v": v}
                k = att.rotate(k, pos)  # local keys at their own position t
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
                        prefix = (att.rotate(mk, pos), mv)  # rotated at source position j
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
                      patch: Optional[PatchFn] = None, decode: str = "all",
                      pos_offset: int = 0) -> list[torch.Tensor]:
        """Per-loop logits: the final norm + head applied to the residual at the end of each
        loop. Lets loop forcing and per-loop read-outs treat every model kind the same way."""
        outs: list = []
        self.forward(tokens, depth, capture=capture, patch=patch, loop_outputs=outs,
                     pos_offset=pos_offset)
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
