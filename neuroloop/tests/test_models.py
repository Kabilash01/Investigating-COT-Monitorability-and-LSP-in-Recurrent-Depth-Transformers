import math

import pytest
import torch
import torch.nn.functional as F

from neuroloop.models.looped import KINDS, Attention, ModelConfig, build_model

TINY = dict(vocab_size=50, d_model=32, n_heads=4, d_ff=64, n_blocks=2, max_len=40)


@pytest.fixture(autouse=True, params=["simple", "paper"])
def variant(request, monkeypatch):
    """Every test in this module runs on both architecture variants (Phase 1.5)."""
    monkeypatch.setitem(TINY, "arch_variant", request.param)
    if request.param == "paper":
        monkeypatch.setitem(TINY, "n_kv_heads", 2)  # GQA: 2 query heads per key/value head
    return request.param


def tiny(kind: str, **kw):
    torch.manual_seed(0)
    return build_model(ModelConfig(kind=kind, **{**TINY, **kw})).double().eval()


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("depth", [1, 2, 4])
def test_causality(kind, depth):
    """Changing tokens after position t must not change logits at positions <= t."""
    m = tiny(kind)
    x = torch.randint(0, 50, (2, 20))
    y = x.clone()
    y[:, 11:] = torch.randint(0, 50, (2, 9))
    with torch.no_grad():
        a, b = m(x, depth), m(y, depth)
    assert torch.allclose(a[:, :11], b[:, :11], atol=1e-10)
    assert a.shape == (2, 20, 50)
    assert torch.isfinite(a).all()


def reference_joint_attention(att: Attention, q, k, v, pk, pv):
    """Slow per-query reference: concatenate permitted keys, one softmax."""
    b, h, t, dh = q.shape
    out = torch.zeros_like(q)
    for i in range(t):
        keys = torch.cat([k[:, :, : i + 1], pk[:, :, : i + 1]], dim=2)
        vals = torch.cat([v[:, :, : i + 1], pv[:, :, : i + 1]], dim=2)
        w = F.softmax((q[:, :, i : i + 1] @ keys.transpose(-2, -1)) / math.sqrt(dh), dim=-1)
        out[:, :, i : i + 1] = w @ vals
    return att.out(out.transpose(1, 2).reshape(b, t, h * dh))


def test_cross_loop_attention_matches_reference():
    torch.manual_seed(1)
    cfg = ModelConfig(kind="xkv", **TINY)
    att = Attention(cfg).double()
    q, k, v, pk, pv = (torch.randn(2, 4, 12, 8, dtype=torch.double) for _ in range(5))
    fast = att.attend(q, k, v, pk, pv)
    slow = reference_joint_attention(att, q, k, v, pk, pv)
    assert torch.allclose(fast, slow, atol=1e-10)


def test_joint_softmax_differs_from_two_softmaxes():
    """Guard against the common bug of adding two separately normalised attentions."""
    torch.manual_seed(2)
    att = Attention(ModelConfig(kind="xkv", **TINY)).double()
    q, k, v, pk, pv = (torch.randn(1, 4, 6, 8, dtype=torch.double) for _ in range(5))
    joint = att.attend(q, k, v, pk, pv)
    bias = att.out.bias if att.out.bias is not None else 0.0
    separate = att.attend(q, k, v) + att.attend(q, pk, pv) - bias
    assert not torch.allclose(joint, separate, atol=1e-4)


def test_gradients_reach_previous_loop_kv():
    m = tiny("xkv")
    x = torch.randint(0, 50, (2, 10))
    store = {}

    def keep(r, b, site, x):
        if site == "k" and r == 1 and b == 0:
            x.retain_grad()
            store["k"] = x
        return x

    m.train()
    m(x, depth=2, patch=keep).sum().backward()
    assert store["k"].grad is not None and store["k"].grad.abs().sum() > 0


def test_parameter_count_independent_of_depth():
    m = tiny("carry")
    n = sum(p.numel() for p in m.parameters())
    with torch.no_grad():
        m(torch.randint(0, 50, (1, 8)), depth=8)
    assert n == sum(p.numel() for p in m.parameters())


def test_kinds_differ_at_depth_gt_1_and_agree_at_depth_1():
    x = torch.randint(0, 50, (2, 10))
    with torch.no_grad():
        outs1 = {k: tiny(k)(x, 1) for k in ("carry", "reread", "xkv")}
        outs3 = {k: tiny(k)(x, 3) for k in ("carry", "reread", "xkv")}
    # Same seed => same weights; at depth 1 all looped kinds compute the same function.
    assert torch.allclose(outs1["carry"], outs1["reread"])
    assert torch.allclose(outs1["carry"], outs1["xkv"])
    assert not torch.allclose(outs3["carry"], outs3["reread"])
    assert not torch.allclose(outs3["carry"], outs3["xkv"])


def test_plain_ignores_depth():
    m = tiny("plain", n_blocks=4)
    x = torch.randint(0, 50, (1, 10))
    with torch.no_grad():
        assert torch.equal(m(x, 1), m(x, 8))


def test_capture_sites_and_identity_patch():
    m = tiny("xkv")
    x = torch.randint(0, 50, (2, 10))
    cap = {}
    with torch.no_grad():
        base = m(x, depth=3, capture=cap)
        same = m(x, depth=3, patch=lambda r, b, site, t: t)
    assert set(cap) == {(r, b) for r in (1, 2, 3) for b in (0, 1)}
    assert cap[(2, 1)]["h"].shape == (2, 10, 32)
    assert cap[(2, 1)]["k"].shape == (2, TINY.get("n_kv_heads") or 4, 10, 8)
    assert torch.equal(base, same)


def test_residual_patch_changes_output_and_readout_matches_final():
    m = tiny("carry")
    x = torch.randint(0, 50, (1, 10))
    cap = {}
    with torch.no_grad():
        base = m(x, depth=2, capture=cap)
        assert torch.allclose(m.readout(cap[(2, 1)]["h"]), base)

        def zero_last(r, b, site, h):
            if site == "h" and r == 1 and b == 1:
                h = h.clone()
                h[:, -1] = 0
            return h

        patched = m(x, depth=2, patch=zero_last)
    assert not torch.allclose(base[:, -1], patched[:, -1])
    assert torch.allclose(base[:, :-1], patched[:, :-1])


def test_bad_config_rejected():
    with pytest.raises(ValueError):
        ModelConfig(kind="nope")
    with pytest.raises(ValueError):
        ModelConfig(d_model=30, n_heads=4)


# ---------------------------------------------------------------- MoLT-style variants

def reference_mix(att: Attention, q, k, v, strict, dk, dv):
    """Per-query reference: list every permitted key explicitly, one softmax."""
    b, h, t, dh = q.shape
    out = torch.zeros_like(q)
    for i in range(t):
        stop = i if strict else i + 1
        keys = torch.cat([k[:, :, :stop], dk[:, :, i]], dim=2)
        vals = torch.cat([v[:, :, :stop], dv[:, :, i]], dim=2)
        w = F.softmax((q[:, :, i : i + 1] @ keys.transpose(-2, -1)) / math.sqrt(dh), dim=-1)
        out[:, :, i : i + 1] = w @ vals
    return att.out(out.transpose(1, 2).reshape(b, t, h * dh))


@pytest.mark.parametrize("strict", [False, True])
def test_mola_mix_matches_reference(strict):
    torch.manual_seed(3)
    att = Attention(ModelConfig(kind="molt_kv", **TINY), memory=True).double()
    q, k, v = (torch.randn(2, 4, 9, 8, dtype=torch.double) for _ in range(3))
    dk, dv = (torch.randn(2, 4, 9, 3, 8, dtype=torch.double) for _ in range(2))
    fast = att.mix(q, [(k, v, strict)], dk, dv)
    slow = reference_mix(att, q, k, v, strict, dk, dv)
    assert torch.allclose(fast, slow, atol=1e-10)


def test_molt_kv_memory_sites_only_after_loop_1():
    m = tiny("molt_kv")
    cap = {}
    with torch.no_grad():
        m(torch.randint(0, 50, (2, 10)), depth=3, capture=cap)
    assert "mk" not in cap[(1, 0)] and "mv" not in cap[(1, 1)]
    hkv = TINY.get("n_kv_heads") or 4
    assert cap[(2, 0)]["mk"].shape == (2, hkv, 10, 8)
    assert cap[(3, 1)]["mv"].shape == (2, hkv, 10, 8)


def test_molt_kv_memory_is_the_only_cross_position_channel_after_loop_1():
    """In loop r > 1 a token reads other positions ONLY through memory, so changing
    the current-loop V at position 0 in the last loop cannot affect positions >= 1.
    (V, not K: a uniform shift of every key at a position leaves its softmax unchanged.)"""
    m = tiny("molt_kv")
    x = torch.randint(0, 50, (1, 10))

    def poke(r, b, site, t):
        if r == 2 and site == "v":
            t = t.clone()
            t[:, :, 0] += 5.0
        return t

    with torch.no_grad():
        base, poked = m(x, depth=2), m(x, depth=2, patch=poke)
    assert not torch.allclose(base[:, 0], poked[:, 0])
    assert torch.allclose(base[:, 1:], poked[:, 1:], atol=1e-10)


def test_molt_kv_memory_patch_reaches_later_positions():
    m = tiny("molt_kv")
    x = torch.randint(0, 50, (1, 10))

    def poke_mem(r, b, site, t):
        if r == 2 and site == "mk":
            t = t.clone()
            t[:, :, 0] += 5.0
        return t

    with torch.no_grad():
        base, poked = m(x, depth=2), m(x, depth=2, patch=poke_mem)
    assert torch.allclose(base[:, 0], poked[:, 0], atol=1e-10)  # strict prefix: j < t
    assert not torch.allclose(base[:, 1:], poked[:, 1:])


def test_molt_r_reads_previous_loop_depth_kv():
    """Changing loop-1 K at the LAST position must change loop-2 output there
    (through depth KV and residual) but nothing at earlier positions."""
    m = tiny("molt_r")
    x = torch.randint(0, 50, (1, 10))

    def poke(r, b, site, t):
        if r == 1 and b == 1 and site == "k":
            t = t.clone()
            t[:, :, -1] += 5.0
        return t

    with torch.no_grad():
        base, poked = m(x, depth=2), m(x, depth=2, patch=poke)
    assert torch.allclose(base[:, :-1], poked[:, :-1], atol=1e-10)
    assert not torch.allclose(base[:, -1], poked[:, -1])


def test_memory_projection_receives_gradient():
    m = tiny("molt_kv").train()
    m(torch.randint(0, 50, (2, 10)), depth=2).sum().backward()
    att = m.blocks[0].attn
    mem = att.mem if att.mem is not None else att.mem_k
    assert mem.weight.grad.abs().sum() > 0
    assert m.loop_norm.weight.grad.abs().sum() > 0


def test_loop_norm_only_in_molt_kinds():
    assert tiny("carry").loop_norm is None
    assert tiny("molt_r").loop_norm is not None
    assert tiny("molt_kv").blocks[0].attn.has_memory
    assert tiny("molt_r").blocks[0].attn.mem is None
