# Architecture: paper vs. our implementation (Phase 1.5, 9 Dec 2026)

Paper: Zhu et al., "Mixture-of-Loops Transformer", arXiv 2611.34923 (v1, 25 Nov 2026).
Page numbers below are PDF pages of v1. Text was extracted with `pdftotext` and read before
any GPU training. No code was copied. The authors' repository is github.com/hustvl/MoLT.
It is not read here; its licence is not checked.

`arch_variant: paper` is used for **every** model kind (U-MoLT, U-MoLT without memory, plain6,
carry6, reread6, and the older kinds). It is the setting in every `configs/model_*.yaml` and
`configs/smoke_*.yaml`. `simple` is the v1.1 code (LayerNorm, learned positions, fused QKV with
biases, GELU). It remains only so that v1.1 checkpoints load. The two are never mixed in one
comparison.

"Our choice" marks every decision the paper does not state.

## Components

| Component | What the paper states (page) | What we implement |
|---|---|---|
| Backbone | S-size (~113M): "an OLMo3-style pre-norm Transformer backbone of width 768 with grouped-query attention, QK normalization, and SwiGLU, organized as either a plain 12-layer model or a 6-layer loop stack followed by a 6-layer decoder" (p. 11) | Same components; **much smaller** model (width 256, 3 + 3 layers, about 4.7M parameters) for a synthetic task: our choice, sized in Phase 0 |
| Normalisation | "Norm is an affine RMSNorm" (p. 7); z^r = Norm(X^{r,L}) (Eq. 1, p. 7); prediction from softmax(Norm(H^r) W_vocab) (Eq. 7, p. 9) | Affine `nn.RMSNorm` for block pre-norm, loop output z, and final output norm. eps = 1e-6: our choice |
| QK-norm | "Each query or key projection uses a separate Norm, applied per head, followed by positional rotation RoPE_j" (p. 8); "affine RMS QK normalization independently across the dimensions of each query and key head, followed by RoPE" (p. 8) | Separate per-head affine RMSNorm for local queries, local keys, memory keys and decoder queries and keys; values are not normalised (as in Eqs. 3–4) |
| RoPE | Local keys RoPE_j (Eq. 3); memory keys k_mem = RoPE_j Norm(z_j^{r−1} W_K,mem) (Eq. 4, p. 8); queries RoPE_t (Eq. 5, p. 8); decoder q = RoPE_t Norm(Y W_Q), decoder keys RoPE_j Norm(z_j W_K,enc) (p. 9); "Stored depth keys retain their writer's normalization and rotation" (p. 8) | Exactly this: queries at t, local, memory and decoder keys at their **source position j**, depth keys keep their writer's rotation (all at t). Rotate-half form, theta = 10,000: **our choice** (the theta is not stated). No learned position embedding |
| Feed-forward | SwiGLU (p. 11) | SwiGLU without biases. Hidden size = 8/3 · width rounded up to a multiple of 32 (704 at width 256; 352 at 128): **our choice** (the ratio is not stated); this keeps the FFN parameter count equal to the v1.1 4× GELU FFN |
| GQA | Used at S-size (p. 11); head counts for S-size not stated. The 700M model uses "16 query heads, 8 KV heads" (p. 26) | 4 query heads, 2 KV heads (the 700M ratio 2:1): **our choice** |
| Biases | Not stated | No biases in any Linear of `paper`: **our choice** (OLMo-style) |
| Projections | Separate W_Q, W_K, W_V per layer; separate memory projections W_K,mem, W_V,mem (Eqs. 3–5); each decoder layer projects z with its own KV projections ("re-proj.", pp. 13–14) | Separate Linear layers for each (not fused), so Muon orthogonalises each matrix on its own |
| MoLT-KV memory | Memory KV only at j < t; loop 1 uses current-loop sequence KV at j < t; depth KV = current-loop layers 0..ℓ including own KV (p. 7–8) | Unchanged from v1.1 (already followed the paper); only norm and rotation added |
| Memory placement | Dense (every layer) or sparse (alternating layers) both studied; no consistent winner (pp. 13–14) | Dense: our choice, unchanged from v1.1 |
| Loop forcing | "Two-loop models use equal loop-loss weights, i.e., 1:1" (p. 13); 1:1 vs 1:2 vs 1:4 differ by < 0.01 CE (Table 3, p. 14) | Equal weights over all trained loops (`loop_weights: null`) |
| Loops | Two-loop training, N = 2 (pp. 13, 26) | Train depths 1–4 (Section 3.3 of CLAUDE.md), unchanged |
| Initialisation | Not stated | Normal(0, 0.02) for Linear and Embedding; norm gains 1: our choice, unchanged |
| Tied embeddings | Tied at 700M (p. 26); not stated for S-size | Tied (unchanged) |

## Optimiser (user decision, 8 Dec 2026)

| Item | What the paper states (page) | What we implement |
|---|---|---|
| Optimiser | S-size: "trained on 3B input tokens in BF16 with Muon" (p. 13). Which parameters get Muon is not stated. The 700M runs use AdamW (p. 26) | PyTorch's built-in `torch.optim.Muon` (torch 2.11, on the laptop and the lab machine) for every 2-D weight matrix: attention Q/K/V/out, memory K/V, decoder Q/K/V/out, SwiGLU. AdamW for embeddings (= tied output head), norm gains and any biases. The split is **our choice** (the paper does not state it); it is the same for every model kind |
| Muon learning rate | Not stated | 1e-3, the PyTorch default (user rule: paper if stated, otherwise the PyTorch default) |
| Muon other settings | Not stated | PyTorch defaults: momentum 0.95, Nesterov, 5 Newton–Schulz steps, `adjust_lr_fn` "original"; weight decay 0.1 (= PyTorch default = our `weight_decay`) |
| AdamW | 700M: β1 0.9, β2 0.95, weight decay 0.1 "excluding embeddings", peak lr 3e-4, clipping 1.0 (p. 26) | β 0.9/0.95, lr 3e-4 (main configs), weight decay 0 on everything AdamW holds (embeddings excluded as on p. 26; norm gains and biases by convention), clipping 1.0 |
| Schedule | 700M: 2,000-step warmup, cosine to 1/10 (p. 26) | Linear warmup then cosine to 1/10 of the peak, same multiplier for both optimisers (unchanged) |
| G1 fallback | — | `lr_scale` multiplies both learning rates together |

## Parameter counts (configs as committed; tokenizer vocabulary 125)

| Config | Parameters |
|---|---|
| `model_umolt` | 4,656,832 |
| `model_umolt_nomem` | 4,460,032 |
| `model_plain6`, `model_carry6`, `model_reread6` | 4,459,776 |

The largest is 4.4% above the smallest (limit 5%). The difference is U-MoLT's memory
projections. The v1.1 `simple` U-MoLT had 5,207,296.

## Hook sites under `paper`

`k`, `mk` (encoder) and `dk` (decoder) are the QK-normalised keys **before** RoPE. They have
no position in them, so probes and patches compare across positions; the rotation is applied
after any patch. With GQA, `k`, `v`, `mk`, `mv`, `dk`, `dv` have 2 heads (width 128 when the
heads are joined), not 4.
