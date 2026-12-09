"""U-MoLT (Zhu et al., "Mixture-of-Loops Transformer", arXiv 2611.34923), reimplemented
from the paper's equations for small from-scratch models. No code is copied from the
authors' repository (it shows no license).

Structure (paper Sec. 3, Eqs. 2-8):
  Encoder  = a MoLT-KV loop stack (L_E = cfg.n_blocks layers), the "molt_kv" kind of
             LoopedLM: every loop restarts from the embeddings; the only channel between
             loops is memory KV projected from the previous loop's normalized output
             z(r-1) at j < t; depth KV at token t from current-loop layers 0..l.
  z(r)     = Norm(X(r, L_E))  (the encoder's loop_norm)
  Decoder  = L_D = cfg.n_dec_blocks causal CROSS-ONLY layers, run separately for each
             supervised loop r: Y(r,0) = X(r, L_E) (raw, unnormalized); layer d attends
             to K/V projected from z(r) at j <= t with its own projections; there is no
             self-attention over decoder states and decoder states never feed back.
  p(r)     = softmax(Norm(Y(r, L_D)) W_vocab): every loop makes its own prediction.

arch_variant "paper" (p. 9): decoder q = RoPE_t Norm(Y W_Q), decoder keys = RoPE_j Norm(z_j W_K),
values = z_j W_V, each decoder layer with its own projections ("re-proj."), affine RMSNorm,
SwiGLU, GQA. "simple" keeps the v1.1 choices (LayerNorm, learned positions, no QK-norm / GQA /
SwiGLU). Both: dense (not sparse) memory placement, N loops = `depth`.
docs/notes/architecture_deviations.md lists every difference from the paper.

Hooks: same `capture` / `patch(r, b, site, tensor)` protocol as LoopedLM.
  encoder blocks: b = 0 .. L_E-1, sites "k", "v", "mk", "mv", "h"
  decoder blocks: b = L_E .. L_E+L_D-1, sites "dk", "dv" (cross K/V from z(r); in "paper"
                  "dk" is normalised, before RoPE), "h"
  loop output:    capture[(r, "z")] = {"z": z(r)}; patch(r, -1, "z", z) changes what
                  loop r's DECODER reads (the next loop's memory is patched via "mk"/"mv").
"""

from __future__ import annotations

from dataclasses import replace
from typing import Optional

import torch
import torch.nn as nn

from .looped import NORM_EPS, Attention, LoopedLM, ModelConfig, PatchFn, make_ff, make_norm


class CrossAttention(Attention):
    """Query from the decoder state, keys/values projected from the encoder output z."""

    def __init__(self, cfg: ModelConfig) -> None:
        nn.Module.__init__(self)
        self.paper = cfg.paper
        self.theta = cfg.rope_theta
        self.h, self.hkv = cfg.n_heads, cfg.kv_heads
        self.dh = cfg.d_model // cfg.n_heads
        d, dkv = cfg.d_model, self.hkv * self.dh
        self.qkv = self.mem = self.kv = None
        self.has_memory = False
        if self.paper:
            self.q = nn.Linear(d, d, bias=False)
            self.k = nn.Linear(d, dkv, bias=False)
            self.v = nn.Linear(d, dkv, bias=False)
            self.q_norm = nn.RMSNorm(self.dh, eps=NORM_EPS)
            self.k_norm = nn.RMSNorm(self.dh, eps=NORM_EPS)
            self.out = nn.Linear(d, d, bias=False)
        else:
            self.q = nn.Linear(d, d)
            self.kv = nn.Linear(d, 2 * d)
            self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(cfg.dropout)

    def project_q(self, y: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        q = self.split_heads(self.q(y))
        return self.rotate(self.q_norm(q), pos) if self.paper else q

    def project_kv(self, z: torch.Tensor):
        """(k, v) from z(r); in "paper" k is normalised, not yet rotated (the "dk" site)."""
        if not self.paper:
            k, v = self.kv(z).chunk(2, dim=-1)
            return self.split_heads(k), self.split_heads(v)
        return self.k_norm(self.split_heads(self.k(z))), self.split_heads(self.v(z))


class DecoderBlock(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.ln1 = make_norm(cfg)
        self.attn = CrossAttention(cfg)
        self.ln2 = make_norm(cfg)
        self.ff = make_ff(cfg)


class UMoLT(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        if cfg.kind != "umolt":
            raise ValueError("UMoLT needs kind='umolt'")
        self.cfg = cfg
        self.encoder = LoopedLM(replace(cfg, kind="molt_kv"))
        self.encoder.norm = nn.Identity()  # the encoder's own readout is never used
        self.decoder = nn.ModuleList(DecoderBlock(cfg) for _ in range(cfg.n_dec_blocks))
        self.norm = make_norm(cfg)
        self.decoder.apply(LoopedLM._init)

    @property
    def kind(self) -> str:
        return "umolt"

    @property
    def n_enc(self) -> int:
        return self.cfg.n_blocks

    def effective_depth(self, depth: int) -> int:
        return depth

    def readout(self, h: torch.Tensor) -> torch.Tensor:
        """Final norm + tied LM head, applied to a decoder state."""
        return self.encoder.head(self.norm(h))

    def decode(self, x_raw: torch.Tensor, r: int, capture: Optional[dict] = None,
               patch: Optional[PatchFn] = None, pos_offset: int = 0) -> torch.Tensor:
        """Run the cross-only decoder on loop r's encoder output; return logits."""
        P = patch if patch is not None else (lambda r_, b, site, x: x)
        t = x_raw.shape[1]
        pos = torch.arange(pos_offset, pos_offset + t, device=x_raw.device)
        z = P(r, -1, "z", self.encoder.loop_norm(x_raw))
        if capture is not None:
            capture[(r, "z")] = {"z": z.detach()}
        y = x_raw
        for d, block in enumerate(self.decoder):
            b = self.n_enc + d
            att = block.attn
            q = att.project_q(block.ln1(y), pos)
            k, v = att.project_kv(z)
            k, v = P(r, b, "dk", k), P(r, b, "dv", v)
            y = y + att.mix(q, [(att.rotate(k, pos), v, False)])  # keys at source position j
            y = y + block.ff(block.ln2(y))
            y = P(r, b, "h", y)
            if capture is not None:
                capture[(r, b)] = {"dk": k.detach(), "dv": v.detach(), "h": y.detach()}
        return self.readout(y)

    def forward_loops(self, tokens: torch.Tensor, depth: int = 1, capture: Optional[dict] = None,
                      patch: Optional[PatchFn] = None, decode: str = "all",
                      pos_offset: int = 0) -> list[torch.Tensor]:
        """Logits for every loop (decode="all") or only the last one (decode="last")."""
        if depth < 1:
            raise ValueError("depth must be >= 1")
        outs: list[torch.Tensor] = []
        self.encoder(tokens, depth, capture=capture, patch=patch, loop_outputs=outs,
                     pos_offset=pos_offset)
        loops = range(1, depth + 1) if decode == "all" else [depth]
        return [self.decode(outs[r - 1], r, capture, patch, pos_offset) for r in loops]

    def forward(self, tokens: torch.Tensor, depth: int = 1, capture: Optional[dict] = None,
                patch: Optional[PatchFn] = None, pos_offset: int = 0) -> torch.Tensor:
        """Final-loop logits (what generation uses)."""
        return self.forward_loops(tokens, depth, capture, patch, decode="last",
                                  pos_offset=pos_offset)[-1]
