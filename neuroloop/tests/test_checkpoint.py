"""Guardrail 16: runs survive a cut-off session. Laptop CPU only; never uses a real Hugging Face token."""

import json
from dataclasses import replace
import shutil
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch

from neuroloop.chunks import run_chunks
from neuroloop.data.graphs import generate_puzzle
from neuroloop.data.tokenizer import Tokenizer
from neuroloop.hub import FolderBackend, HFBackend, RunSync
from neuroloop.models.looped import ModelConfig, build_model
from neuroloop.tracking import Tracker
from neuroloop.train.checkpoint import (CorruptCheckpoint, latest_valid, load_checkpoint_file,
                                        save_checkpoint_file)
from neuroloop.train.trainer import TrainConfig, train
from neuroloop.utils import set_seed

TOK = Tokenizer()
PUZZLES = [generate_puzzle(s, min_nodes=4, max_nodes=5) for s in range(32)]
CFG = TrainConfig(steps=12, batch_size=8, lr=1e-3, warmup=2, train_depths=[1, 2], eval_depths=[1, 2],
                  eval_every=6, n_eval=4, log_every=1, ckpt_every=4, amp_bf16=False)
# Same seed, same CPU: weights should agree up to floating-point noise; this tolerance is the bar.
ATOL = 1e-6


# (model variant, optimiser): the v1.1 setup and the Phase 1.5 setup (two optimisers to save and restore).
SETUPS = {"simple-adamw": ({}, "adamw"),
          "paper-muon": ({"arch_variant": "paper", "n_heads": 4, "n_kv_heads": 2}, "muon_adamw")}


def fresh_model(init_seed: int = 0, setup: str = "simple-adamw"):
    """A new process builds a new model; a different init seed proves the checkpoint, not luck, restores it."""
    torch.manual_seed(init_seed)
    kw = dict(kind="umolt", vocab_size=TOK.vocab_size, d_model=32, n_heads=2, d_ff=64, n_blocks=1,
              n_dec_blocks=1, max_len=160)
    return build_model(ModelConfig(**{**kw, **SETUPS[setup][0]}))


def run(out: Path, init_seed=0, max_hours=None, sync=None, process_seed=0, setup="simple-adamw"):
    set_seed(process_seed)  # a restarted process starts with fresh global random states
    model = fresh_model(init_seed, setup)
    tracker = Tracker(out, {"name": "t"})
    cfg = replace(CFG, optimizer=SETUPS[setup][1])
    hist = train(model, PUZZLES, PUZZLES, cfg, out, seed=0, tracker=tracker, max_hours=max_hours, sync=sync)
    tracker.close()
    return model, hist


def flat(model):
    return torch.cat([p.detach().flatten() for p in model.parameters()])


def losses(out: Path):
    rows = [json.loads(l) for l in (out / "metrics.jsonl").read_text().splitlines()]
    return [(r["step"], r["loss"]) for r in rows if "loss" in r]


@pytest.mark.parametrize("setup", list(SETUPS))
def test_interrupted_run_matches_uninterrupted(tmp_path, capsys, setup):
    full, _ = run(tmp_path / "full", setup=setup)
    # session limit hit after the first step: save, exit cleanly, then the same command resumes
    _, hist = run(tmp_path / "cut", max_hours=0.0, setup=setup)
    assert hist["stopped_for_session_limit"] and "stopped for session limit" in capsys.readouterr().out
    ckpt = latest_valid(tmp_path / "cut")[0]
    assert ckpt["step"] == 1 and len(ckpt["optimizers"]) == (2 if setup == "paper-muon" else 1)
    resumed, hist2 = run(tmp_path / "cut", init_seed=123, process_seed=7, setup=setup)
    assert not hist2["stopped_for_session_limit"]
    assert (flat(full) - flat(resumed)).abs().max().item() <= ATOL
    a, b = losses(tmp_path / "full"), losses(tmp_path / "cut")
    assert [s for s, _ in a] == [s for s, _ in b]  # no duplicated or missing steps after the restart
    assert max(abs(x - y) for (_, x), (_, y) in zip(a, b)) <= ATOL
    assert (tmp_path / "cut" / "final.pt").exists()


def test_corrupt_or_partial_checkpoint_falls_back_to_previous(tmp_path):
    for step in (4, 8, 12):
        save_checkpoint_file({"step": step}, tmp_path / f"ckpt_step{step:07d}.pt")
    p12 = tmp_path / "ckpt_step0000012.pt"
    p12.write_bytes(p12.read_bytes()[:-5])                      # cut off mid-write
    p8 = tmp_path / "ckpt_step0000008.pt"
    p8.write_bytes(b"x" + p8.read_bytes()[1:])                  # corrupted bytes
    (tmp_path / "ckpt_step0000016.pt.tmp").write_bytes(b"half")  # temp file never renamed: ignored
    with pytest.raises(CorruptCheckpoint):
        load_checkpoint_file(p12)
    ckpt, path = latest_valid(tmp_path)
    assert ckpt["step"] == 4 and path.name == "ckpt_step0000004.pt"


def test_checkpoint_without_hash_is_not_trusted(tmp_path):
    save_checkpoint_file({"step": 4}, tmp_path / "ckpt_step0000004.pt")
    (tmp_path / "ckpt_step0000004.pt.sha256").unlink()
    assert latest_valid(tmp_path) is None
    with pytest.raises(SystemExit):  # a checkpoint exists, so the trainer must not start from step 0
        run(tmp_path)


def test_hub_keeps_two_latest_plus_best_and_final(tmp_path):
    hub = FolderBackend(tmp_path / "hub")
    sync = RunSync(hub, "r-s0")
    for step in (1000, 2000, 3000, 4000):
        p = tmp_path / f"ckpt_step{step:07d}.pt"
        save_checkpoint_file({"step": step}, p)
        sync.upload(p, checkpoint=True)
    for name in ("best.pt", "final.pt"):
        save_checkpoint_file({"step": 0}, tmp_path / name)
        sync.upload(tmp_path / name, checkpoint=True)
    sync.close()
    names = {Path(f).name for f in hub.list("runs/r-s0")}
    assert names == {"ckpt_step0003000.pt", "ckpt_step0004000.pt", "best.pt", "final.pt",
                     "ckpt_step0003000.pt.sha256", "ckpt_step0004000.pt.sha256", "best.pt.sha256", "final.pt.sha256"}
    assert not list(tmp_path.glob("*.upload*"))  # staging copies cleaned up


def test_resume_from_hub_when_local_copy_is_gone(tmp_path):
    hub = FolderBackend(tmp_path / "hub")
    full, _ = run(tmp_path / "full")
    sync = RunSync(hub, "cut-s0")
    run(tmp_path / "cut", max_hours=0.0, sync=sync)  # waits for its uploads before exiting
    sync.close()
    assert any(f.endswith("config.yaml") for f in hub.list("runs/cut-s0"))
    shutil.rmtree(tmp_path / "cut")  # the session ended and the lab disk was wiped
    sync2 = RunSync(hub, "cut-s0")
    resumed, _ = run(tmp_path / "cut", init_seed=5, sync=sync2)
    sync2.close()
    assert (flat(full) - flat(resumed)).abs().max().item() <= ATOL


def test_hub_with_only_corrupt_checkpoints_refuses_to_restart(tmp_path):
    hub = FolderBackend(tmp_path / "hub")
    save_checkpoint_file({"step": 4}, tmp_path / "ckpt_step0000004.pt")
    sync = RunSync(hub, "r-s0")
    sync.upload(tmp_path / "ckpt_step0000004.pt", checkpoint=True)
    sync.wait()
    remote = tmp_path / "hub" / "runs" / "r-s0" / "ckpt_step0000004.pt"
    remote.write_bytes(remote.read_bytes()[:-3])
    with pytest.raises(SystemExit):
        sync.fetch_latest(tmp_path / "dl")
    sync.close()


def test_hf_backend_needs_hf_token_and_never_shows_it(monkeypatch, capsys):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(SystemExit) as e:
        HFBackend("someone/repo", api=MagicMock())
    assert "HF_TOKEN is not set" in str(e.value)
    fake = "fake-value-for-tests-only"
    monkeypatch.setenv("HF_TOKEN", fake)
    api = MagicMock()
    backend = HFBackend("someone/repo", api=api)
    backend.put({"runs/r/ckpt_step0000001.pt": Path(__file__), "runs/r/ckpt_step0000001.pt.sha256": Path(__file__)}, "m")
    assert api.create_commit.call_count == 1  # checkpoint and hash land in one atomic commit
    ops = api.create_commit.call_args.kwargs["operations"]
    assert sorted(o.path_in_repo for o in ops) == ["runs/r/ckpt_step0000001.pt", "runs/r/ckpt_step0000001.pt.sha256"]
    assert api.create_commit.call_args.kwargs["repo_type"] == "model"
    captured = capsys.readouterr()
    assert fake not in captured.out + captured.err


def test_chunks_skip_finished_work(tmp_path):
    calls = []

    def work(items):
        calls.append(list(items))
        return [{"x": i} for i in items]

    rows = run_chunks(list(range(10)), 4, tmp_path, work)
    assert [r["x"] for r in rows] == list(range(10)) and len(calls) == 3
    (tmp_path / "chunk_00001.jsonl").unlink()  # pretend the session ended during chunk 1
    calls.clear()
    assert [r["x"] for r in run_chunks(list(range(10)), 4, tmp_path, work)] == list(range(10))
    assert calls == [[4, 5, 6, 7]]
    with pytest.raises(SystemExit):
        run_chunks(list(range(10)), 5, tmp_path, work)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (laptop RTX 5060 or lab machine)")
def test_rng_state_restores_after_loading_onto_the_gpu(tmp_path):
    import random

    from neuroloop.train.checkpoint import restore_rng, rng_state

    sampler = random.Random(3)
    save_checkpoint_file({"rng": rng_state(sampler)}, tmp_path / "ckpt_step0000001.pt")
    expected = torch.rand(3)
    ckpt = load_checkpoint_file(tmp_path / "ckpt_step0000001.pt", map_location="cuda")
    restore_rng(ckpt["rng"], random.Random(0))
    assert torch.equal(torch.rand(3), expected)


def test_best_and_final_are_weights_only_and_loadable(tmp_path):
    from neuroloop.train.trainer import load_model

    run(tmp_path / "r")
    for name in ("best.pt", "final.pt"):
        ckpt = load_checkpoint_file(tmp_path / "r" / name)
        assert "optimizers" not in ckpt and "rng" not in ckpt and "model" in ckpt
        load_model(tmp_path / "r" / name)
    step = latest_valid(tmp_path / "r")[0]
    assert "optimizers" in step and "rng" in step  # resume state lives in the step checkpoints


def test_squash_waits_for_uploads_then_squashes(tmp_path, monkeypatch):
    hub = FolderBackend(tmp_path / "hub")
    sync = RunSync(hub, "r-s0")
    save_checkpoint_file({"step": 1}, tmp_path / "ckpt_step0000001.pt")
    sync.upload(tmp_path / "ckpt_step0000001.pt", checkpoint=True)
    sync.squash()
    sync.close()
    assert hub.squashes == 1 and any(f.endswith("ckpt_step0000001.pt") for f in hub.list("runs/r-s0"))
    monkeypatch.setenv("HF_TOKEN", "fake-value-for-tests-only")
    api = MagicMock()
    HFBackend("someone/repo", api=api).squash("m")
    api.super_squash_history.assert_called_once_with(repo_id="someone/repo", repo_type="model", commit_message="m")


def test_same_file_queued_twice_uploads_both_times(tmp_path):
    """Bug seen on the lab machine, 9 Dec 2026: at a step that saves both best.pt and a step checkpoint,
    config/metrics/history are queued twice. Both used the same staging copy, so the first upload's
    clean-up deleted the second one's file and the second upload failed (ValueError on the Hub)."""
    import threading
    gate = threading.Event()

    class SlowFolder(FolderBackend):
        def put(self, files, message, delete=()):
            gate.wait(5)  # hold the first upload until the second one is queued
            super().put(files, message, delete)

    hub = SlowFolder(tmp_path / "hub")
    sync = RunSync(hub, "r-s0")
    f = tmp_path / "config.yaml"
    f.write_text("a")
    sync.upload(f)
    f.write_text("b")
    sync.upload(f)
    gate.set()
    sync.wait()  # raises if any upload failed
    assert (tmp_path / "hub" / "runs" / "r-s0" / "config.yaml").read_text() == "b"
    assert not list(tmp_path.glob("*.upload*"))  # staging copies cleaned up
    sync.close()


class _RateLimited(Exception):
    """Stands in for huggingface_hub's HfHubHTTPError with a 429 response."""

    def __init__(self):
        super().__init__("429 Too Many Requests: exceeded the rate limit for repository commit creation")
        self.response = MagicMock(status_code=429)


class _FlakyHub(FolderBackend):
    """Refuses the first `refusals` commits with HTTP 429 (or another error), then behaves like the Hub."""

    def __init__(self, root, refusals, exc=_RateLimited):
        super().__init__(root)
        self.refusals, self.exc, self.calls = refusals, exc, 0

    def put(self, files, message, delete=()):
        self.calls += 1
        if self.calls <= self.refusals:
            raise self.exc()
        super().put(files, message, delete)


def test_rate_limited_commit_is_retried_after_waiting(tmp_path):
    hub, waits = _FlakyHub(tmp_path / "hub", refusals=2), []
    sync = RunSync(hub, "r-s0", waits=(60, 120, 300), sleep=waits.append)
    f = tmp_path / "metrics.jsonl"
    f.write_text("x")
    sync.upload(f)
    sync.close()  # raises if the upload failed
    assert waits == [60, 120] and hub.calls == 3
    assert (tmp_path / "hub" / "runs" / "r-s0" / "metrics.jsonl").read_text() == "x"
    assert not list(tmp_path.glob("*.upload*")) and not (tmp_path / "hub_failed.log").exists()


def test_rate_limit_retries_exhausted_keeps_local_copy_logs_and_raises(tmp_path):
    hub, waits = _FlakyHub(tmp_path / "hub", refusals=99), []
    sync = RunSync(hub, "r-s0", waits=(1, 2), sleep=waits.append)
    f = tmp_path / "train_history.json"
    f.write_text("h")
    sync.upload(f)
    with pytest.raises(RuntimeError, match="local copies kept"):
        sync.wait()
    assert waits == [1, 2] and hub.calls == 3
    kept = list(tmp_path.glob("train_history.json.upload*"))
    assert len(kept) == 1 and kept[0].read_text() == "h"  # nothing dropped silently
    log = (tmp_path / "hub_failed.log").read_text()
    assert "runs/r-s0/train_history.json" in log and str(kept[0]) in log


def test_other_upload_errors_are_not_retried(tmp_path):
    hub, waits = _FlakyHub(tmp_path / "hub", refusals=1, exc=lambda: ValueError("bad path")), []
    sync = RunSync(hub, "r-s0", waits=(60,), sleep=waits.append)
    (tmp_path / "a").write_text("a")
    sync.upload(tmp_path / "a")
    with pytest.raises(RuntimeError, match="ValueError"):
        sync.wait()
    assert waits == [] and hub.calls == 1


def test_one_commit_per_checkpoint_step_with_its_records(tmp_path):
    """Training sends each checkpoint, its hash, the run records and the old-checkpoint deletions together."""

    class Counting(FolderBackend):
        commits = 0

        def put(self, files, message, delete=()):
            Counting.commits += 1
            super().put(files, message, delete)

        def delete(self, remotes, message):
            Counting.commits += 1
            super().delete(remotes, message)

    hub = Counting(tmp_path / "hub")
    sync = RunSync(hub, "r-s0")
    run(tmp_path / "r", sync=sync)
    sync.close()
    saves = len([e for e in json.loads((tmp_path / "r" / "train_history.json").read_text())["evals"]])
    names = {Path(f).name for f in hub.list("runs/r-s0")}
    assert {"config.yaml", "metrics.jsonl", "train_history.json", "best.pt", "final.pt"} <= names
    assert len([n for n in names if n.startswith("ckpt_step") and n.endswith(".pt")]) == 2
    # 12 steps, ckpt_every 4 -> 3 step checkpoints; best.pt and best_loss.pt at most once per eval; final.pt
    assert Counting.commits <= 3 + 2 * saves + 1


def test_rate_limit_detector_on_the_real_hub_error_class():
    httpx = pytest.importorskip("httpx2")
    from huggingface_hub.errors import HfHubHTTPError

    from neuroloop.hub import is_rate_limit

    def err(status):
        req = httpx.Request("POST", "https://huggingface.co/api/models/x/commit/main")
        return HfHubHTTPError(f"{status} error", response=httpx.Response(status, request=req))

    assert is_rate_limit(err(429)) and not is_rate_limit(err(500)) and not is_rate_limit(ValueError("x"))
