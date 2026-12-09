"""Phase 1.5: the paper-faithful variant ("paper") and the Muon/AdamW split.

Checks the CLAUDE.md Phase 1.5 list: RoPE shift invariance, memory (and decoder) keys rotated
at their source position j, QK-norm unit RMS per head before the affine scale, matched
parameter counts of the comparison configs, and the optimiser split. Loop-1 invariance to
memory patches and identical loops without memory run on both variants in test_umolt.py.
"""

import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import yaml

from neuroloop.data.tokenizer import Tokenizer
from neuroloop.models.looped import KINDS, ModelConfig, apply_rope, build_model
from neuroloop.train.trainer import TrainConfig, build_optimizers

ROOT = Path(__file__).resolve().parents[1]
PAPER = dict(vocab_size=50, d_model=32, n_heads=4, n_kv_heads=2, d_ff=64, n_blocks=2, n_dec_blocks=2,
             max_len=64, arch_variant="paper")


def tiny(kind: str, **kw):
    torch.manual_seed(0)
    return build_model(ModelConfig(kind=kind, **{**PAPER, **kw})).double().eval()


def test_rope_scores_depend_only_on_relative_position():
    torch.manual_seed(0)
    q, k = torch.randn(1, 2, 6, 8, dtype=torch.double), torch.randn(1, 2, 6, 8, dtype=torch.double)
    pos = torch.arange(6)

    def scores(shift):
        return apply_rope(q, pos + shift, 1e4) @ apply_rope(k, pos + shift, 1e4).transpose(-2, -1)

    assert torch.allclose(scores(0), scores(37), atol=1e-10)
    # and the rotation is not a no-op: unrotated scores differ
    assert not torch.allclose(scores(0), q @ k.transpose(-2, -1), atol=1e-3)


@pytest.mark.parametrize("kind", KINDS)
def test_model_output_unchanged_when_every_position_shifts(kind):
    """All rotations (queries, local, memory, depth and decoder keys) use consistent positions:
    shifting every position by the same amount leaves every loop's logits unchanged."""
    m = tiny(kind)
    x = torch.randint(0, 50, (2, 14))
    with torch.no_grad():
        a = m.forward_loops(x, 3)
        b = m.forward_loops(x, 3, pos_offset=29)
    for la, lb in zip(a, b):
        assert torch.allclose(la, lb, atol=1e-9)


def _ref_attention(att, q, keys_per_t, vals_per_t):
    """Slow reference: for each query t, one softmax over the keys listed for t."""
    b, h, t, dh = q.shape
    out = torch.zeros_like(q)
    for i in range(t):
        k = att._expand(keys_per_t[i])
        v = att._expand(vals_per_t[i])
        w = F.softmax((q[:, :, i : i + 1] @ k.transpose(-2, -1)) / math.sqrt(dh), dim=-1)
        out[:, :, i : i + 1] = w @ v
    return att.out(out.transpose(1, 2).reshape(b, t, h * dh))


@pytest.mark.parametrize("key_pos", ["source_j", "query_t"])
def test_memory_keys_are_rotated_at_their_source_position(key_pos):
    """Loop 2, encoder layer 0 of MoLT-KV recomputed by hand from captured sites: memory keys
    rotated at j reproduce the model; rotating them at the query position t does not."""
    m = tiny("molt_kv")
    x = torch.randint(0, 50, (1, 9))
    cap = {}
    with torch.no_grad():
        m(x, 2, capture=cap)
        blk, att, t = m.blocks[0], m.blocks[0].attn, x.shape[1]
        pos = torch.arange(t)
        e = m.embed(x)  # every loop restarts from the embeddings
        q, k, v = att.project(blk.ln1(e), pos)
        assert torch.allclose(k, cap[(2, 0)]["k"])
        kr = att.rotate(k, pos)
        mk, mv = cap[(2, 0)]["mk"], cap[(2, 0)]["mv"]
        keys, vals = [], []
        for i in range(t):
            if key_pos == "source_j":
                mki = att.rotate(mk, pos)[:, :, :i]
            else:
                mki = att.rotate(mk, torch.full((t,), i))[:, :, :i]
            keys.append(torch.cat([mki, kr[:, :, i : i + 1]], dim=2))  # memory j < t, own depth KV at t
            vals.append(torch.cat([mv[:, :, :i], v[:, :, i : i + 1]], dim=2))
        h = e + _ref_attention(att, q, keys, vals)
        h = h + blk.ff(blk.ln2(h))
    same = torch.allclose(h, cap[(2, 0)]["h"], atol=1e-10)
    assert same if key_pos == "source_j" else not same


def test_decoder_keys_are_rotated_at_their_source_position():
    m = tiny("umolt")
    x = torch.randint(0, 50, (1, 9))
    cap = {}
    with torch.no_grad():
        m.forward_loops(x, 2, capture=cap)
        blk, att, t = m.decoder[0], m.decoder[0].attn, x.shape[1]
        pos = torch.arange(t)
        y = cap[(2, m.n_enc - 1)]["h"]  # decoder starts from the raw encoder output
        z = cap[(2, "z")]["z"]
        q = att.project_q(blk.ln1(y), pos)
        k, v = att.project_kv(z)
        kr = att.rotate(k, pos)
        ref = y + _ref_attention(att, q, [kr[:, :, : i + 1] for i in range(t)], [v[:, :, : i + 1] for i in range(t)])
        ref = ref + blk.ff(blk.ln2(ref))
    assert torch.allclose(ref, cap[(2, m.n_enc)]["h"], atol=1e-10)


def test_qk_norm_has_unit_rms_per_head_before_the_affine_scale():
    m = tiny("umolt")
    torch.manual_seed(3)
    norms = [mod for name, mod in m.named_modules() if name.endswith(("q_norm", "k_norm", "mem_k_norm"))]
    assert len(norms) == 2 * 2 + 2 + 2 * 2  # encoder q,k (x2 layers), memory k (x2), decoder q,k (x2)
    with torch.no_grad():
        for n in norms:
            n.weight.copy_(torch.rand_like(n.weight) + 0.5)  # a non-trivial affine scale
    cap = {}
    with torch.no_grad():
        m.forward_loops(torch.randint(0, 50, (2, 11)), 2, capture=cap)
    enc, dec = m.encoder.blocks[0].attn, m.decoder[0].attn
    for x, w in [(cap[(2, 0)]["k"], enc.k_norm.weight), (cap[(2, 0)]["mk"], enc.mem_k_norm.weight),
                 (cap[(2, m.n_enc)]["dk"], dec.k_norm.weight)]:
        rms = (x / w).pow(2).mean(-1).sqrt()  # per (batch, head, position)
        # 1e-3: the norm's eps (1e-6) against the small activations of a fresh model gives ~0.9999
        assert torch.allclose(rms, torch.ones_like(rms), atol=1e-3)
        assert not torch.allclose(x.pow(2).mean(-1).sqrt(), torch.ones_like(rms), atol=1e-2)


def test_paper_variant_uses_rmsnorm_swiglu_gqa_and_no_learned_positions():
    m = tiny("umolt")
    assert m.encoder.pos is None
    assert not any(isinstance(mod, torch.nn.LayerNorm) for mod in m.modules())
    blk = m.encoder.blocks[0]
    assert isinstance(blk.ln1, torch.nn.RMSNorm) and hasattr(blk.ff, "gate")
    assert blk.attn.k.out_features == 2 * 8 and blk.attn.q.out_features == 4 * 8  # 2 KV heads, 4 query heads
    assert all(mod.bias is None for mod in m.modules() if isinstance(mod, torch.nn.Linear))


def test_simple_variant_rejects_gqa_and_unknown_variants():
    with pytest.raises(ValueError):
        ModelConfig(n_heads=4, n_kv_heads=2)
    with pytest.raises(ValueError):
        ModelConfig(arch_variant="fancy")
    with pytest.raises(ValueError):
        ModelConfig(arch_variant="paper", n_heads=4, n_kv_heads=3)


MATCHED = ["umolt", "umolt_nomem", "plain6", "carry6", "reread6"]


def _config(name):
    return yaml.safe_load((ROOT / "configs" / f"model_{name}.yaml").read_text())


def test_main_configs_use_the_paper_variant_and_muon():
    for f in sorted((ROOT / "configs").glob("model_*.yaml")) + sorted((ROOT / "configs").glob("smoke_*.yaml")):
        cfg = yaml.safe_load(f.read_text())
        if "model" not in cfg:
            continue
        assert cfg["model"].get("arch_variant") == "paper", f.name
        assert cfg["train"].get("optimizer") == "muon_adamw", f.name


def test_matched_comparison_models_have_parameter_counts_within_5_percent():
    counts = {}
    for name in MATCHED:
        mc = ModelConfig(**{**_config(name)["model"], "vocab_size": Tokenizer().vocab_size})
        counts[name] = sum(p.numel() for p in build_model(mc).parameters())
    lo, hi = min(counts.values()), max(counts.values())
    assert (hi - lo) / lo <= 0.05, counts


def test_muon_gets_exactly_the_2d_weight_matrices():
    m = build_model(ModelConfig(kind="umolt", **{k: v for k, v in PAPER.items()}))
    adamw, muon = build_optimizers(m, TrainConfig(optimizer="muon_adamw", lr=3e-4, muon_lr=1e-3, lr_scale=0.5))
    assert isinstance(muon, torch.optim.Muon) and isinstance(adamw, torch.optim.AdamW)
    in_muon = {id(p) for g in muon.param_groups for p in g["params"]}
    in_adamw = {id(p) for g in adamw.param_groups for p in g["params"]}
    every = {id(p) for p in m.parameters()}
    assert in_muon | in_adamw == every and not in_muon & in_adamw
    names = {id(p): n for n, p in m.named_parameters()}
    for i in in_muon:
        assert "embed" not in names[i] and "norm" not in names[i]
    assert id(m.encoder.embed.weight) in in_adamw  # also the tied output head
    assert all(p.dim() == 2 for g in muon.param_groups for p in g["params"])
    # memory, decoder and FFN matrices go to Muon
    for n in ("encoder.blocks.0.attn.mem_k.weight", "decoder.0.attn.k.weight", "encoder.blocks.0.ff.gate.weight"):
        assert id(dict(m.named_parameters())[n]) in in_muon
    # the G1 fallback scales both learning rates together
    assert adamw.param_groups[0]["lr"] == pytest.approx(1.5e-4)
    assert muon.param_groups[0]["lr"] == pytest.approx(5e-4)
    assert all(g["weight_decay"] == 0.0 for g in adamw.param_groups)


def test_unknown_optimizer_rejected():
    with pytest.raises(ValueError):
        build_optimizers(tiny("carry"), TrainConfig(optimizer="sgd"))
