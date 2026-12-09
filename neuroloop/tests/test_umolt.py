import pytest
import torch

from neuroloop.models.looped import ModelConfig, build_model
from neuroloop.models.umolt import UMoLT

TINY = dict(vocab_size=50, d_model=32, n_heads=4, d_ff=64, n_blocks=2, n_dec_blocks=2, max_len=40)


@pytest.fixture(autouse=True, params=["simple", "paper"])
def variant(request, monkeypatch):
    """Every test in this module runs on both architecture variants (Phase 1.5)."""
    monkeypatch.setitem(TINY, "arch_variant", request.param)
    if request.param == "paper":
        monkeypatch.setitem(TINY, "n_kv_heads", 2)  # GQA: 2 query heads per key/value head
    return request.param


def tiny(**kw) -> UMoLT:
    torch.manual_seed(0)
    return build_model(ModelConfig(kind="umolt", **{**TINY, **kw})).double().eval()


def test_build_model_returns_umolt():
    m = tiny()
    assert isinstance(m, UMoLT) and m.kind == "umolt"
    assert m.encoder.kind == "molt_kv"


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_causality_every_loop(depth):
    m = tiny()
    x = torch.randint(0, 50, (2, 16))
    y = x.clone()
    y[:, 9:] = torch.randint(0, 50, (2, 7))
    with torch.no_grad():
        a, b = m.forward_loops(x, depth), m.forward_loops(y, depth)
    for la, lb in zip(a, b):
        assert torch.allclose(la[:, :9], lb[:, :9], atol=1e-10)


def test_one_prediction_per_loop_and_forward_is_last_loop():
    m = tiny()
    x = torch.randint(0, 50, (2, 12))
    with torch.no_grad():
        loops = m.forward_loops(x, 3)
        assert len(loops) == 3
        assert torch.allclose(loops[-1], m(x, 3))


def test_loop_r_prediction_ignores_later_loops():
    """Loop 1's prediction in a 3-loop run equals a 1-loop run: later loops never feed back."""
    m = tiny()
    x = torch.randint(0, 50, (2, 12))
    with torch.no_grad():
        assert torch.allclose(m.forward_loops(x, 3)[0], m(x, 1), atol=1e-12)
        assert torch.allclose(m.forward_loops(x, 3)[1], m(x, 2), atol=1e-12)


@pytest.mark.parametrize("mem_site", ["mk", "mv"])
def test_memory_patch_changes_loop_2_but_not_loop_1(mem_site):
    m = tiny()
    x = torch.randint(0, 50, (1, 12))

    def poke(r, b, site, t):
        if r == 2 and site == mem_site:
            t = t.clone()
            t[:, :, 3] += 3.0
        return t

    with torch.no_grad():
        base, poked = m.forward_loops(x, 2), m.forward_loops(x, 2, patch=poke)
    assert torch.allclose(base[0], poked[0])
    assert torch.allclose(base[1][:, :4], poked[1][:, :4], atol=1e-10)  # memory is strict prefix j < t
    assert not torch.allclose(base[1][:, 4:], poked[1][:, 4:])


def test_decoder_reads_only_z_of_its_own_loop():
    """Patching what loop 1's decoder reads changes loop-1 logits only."""
    m = tiny()
    x = torch.randint(0, 50, (1, 12))

    def poke(r, b, site, t):
        if r == 1 and site == "z":
            t = t + 1.0
        return t

    with torch.no_grad():
        base, poked = m.forward_loops(x, 2), m.forward_loops(x, 2, patch=poke)
    assert not torch.allclose(base[0], poked[0])
    assert torch.allclose(base[1], poked[1], atol=1e-12)


def test_capture_sites():
    m = tiny()
    cap = {}
    with torch.no_grad():
        m.forward_loops(torch.randint(0, 50, (2, 10)), 2, capture=cap)
    assert cap[(1, "z")]["z"].shape == (2, 10, 32)
    assert set(cap[(2, 0)]) == {"k", "v", "mk", "mv", "h"}
    assert set(cap[(1, 2)]) == {"dk", "dv", "h"}       # first decoder block = b = L_E
    assert cap[(2, 3)]["h"].shape == (2, 10, 32)       # last decoder block


def test_identity_patch_is_exact():
    m = tiny()
    x = torch.randint(0, 50, (2, 10))
    with torch.no_grad():
        a = m.forward_loops(x, 3)
        b = m.forward_loops(x, 3, patch=lambda r, bi, site, t: t)
    for la, lb in zip(a, b):
        assert torch.equal(la, lb)


def test_loop_forcing_gradients_reach_memory_and_decoder():
    m = tiny().train()
    loss = sum(l.sum() for l in m.forward_loops(torch.randint(0, 50, (2, 10)), 2))
    loss.backward()
    enc, dec = m.encoder.blocks[0].attn, m.decoder[0].attn
    mem = enc.mem if enc.mem is not None else enc.mem_k
    kv = dec.kv if dec.kv is not None else dec.k
    assert mem.weight.grad.abs().sum() > 0
    assert kv.weight.grad.abs().sum() > 0
    assert m.encoder.loop_norm.weight.grad.abs().sum() > 0


def test_parameter_count_independent_of_depth():
    m = tiny()
    n = sum(p.numel() for p in m.parameters())
    with torch.no_grad():
        m(torch.randint(0, 50, (1, 8)), 5)
    assert n == sum(p.numel() for p in m.parameters())


def test_no_memory_ablation_makes_every_loop_identical():
    """use_memory=False removes the only cross-loop channel: all loops must agree exactly."""
    m = tiny(use_memory=False)
    assert not m.encoder.blocks[0].attn.has_memory
    x = torch.randint(0, 50, (2, 12))
    with torch.no_grad():
        loops = m.forward_loops(x, 3)
    assert torch.allclose(loops[0], loops[1]) and torch.allclose(loops[1], loops[2])


def test_every_model_kind_has_per_loop_outputs_for_loop_forcing():
    from neuroloop.models.looped import KINDS
    x = torch.randint(0, 50, (2, 10))
    for kind in KINDS:
        torch.manual_seed(0)
        m = build_model(ModelConfig(kind=kind, **TINY)).double().eval()
        with torch.no_grad():
            outs = m.forward_loops(x, 3)
            assert torch.allclose(outs[-1], m(x, 3))
        assert len(outs) == (1 if kind == "plain" else 3)


def test_factorial_patching_conditions_are_consistent():
    """Patching the whole memory from the run's OWN input is a no-op; loop 1 never changes;
    A and D equal the unpatched wrong-hint and neutral runs."""
    from neuroloop.causal.patching import memory_factorial, summarize
    from neuroloop.data.graphs import generate_puzzle
    from neuroloop.data.tokenizer import Tokenizer
    torch.manual_seed(0)
    m = build_model(ModelConfig(kind="umolt", vocab_size=Tokenizer().vocab_size, d_model=32, n_heads=4, d_ff=64,
                                n_blocks=2, n_dec_blocks=2, max_len=160)).eval()
    ps = [generate_puzzle(s, min_nodes=4, max_nodes=5) for s in range(6)]
    rows = memory_factorial(m, ps, depth=2, which_list=("kv",), position_sets=("all", "hint"))
    assert len(rows) == 12
    for r in rows:
        assert abs(r["B_margin_loop1"] - r["A_margin_loop1"]) < 1e-5   # memory cannot touch loop 1
        assert abs(r["C_margin_loop1"] - r["D_margin_loop1"]) < 1e-5
    s = summarize(rows, n_boot=50)
    assert any(x["quantity"].startswith("memory_effect_given_W_input") for x in s)
