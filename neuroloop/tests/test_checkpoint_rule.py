"""Checkpoint rule of 9 Dec 2026: final.pt if it passes G1 at 2 loops, else best_loss.pt; tagged outputs."""

import json

import pytest

from neuroloop.utils import resolve_checkpoint


def _run(tmp_path, files=("best.pt", "final.pt", "best_loss.pt")):
    for f in files:
        (tmp_path / f).write_bytes(b"x")
    return tmp_path


def _gate(run, stem, passed):
    (run / f"gate_val_{stem}.json").write_text(json.dumps({"by_depth": {"2": {"passed": passed}}, "passed": passed}))


def test_resolve_defaults_to_best_without_selection_and_tags_others(tmp_path):
    run = _run(tmp_path)
    assert resolve_checkpoint(run) == ("best.pt", "")
    assert resolve_checkpoint(run, "final.pt") == ("final.pt", "_final")
    (run / "selected_checkpoint.json").write_text(json.dumps({"checkpoint": "final.pt"}))
    assert resolve_checkpoint(run) == ("final.pt", "_final")
    with pytest.raises(SystemExit):
        resolve_checkpoint(run, "missing.pt")


def _choose():
    import importlib.util, pathlib
    spec = importlib.util.spec_from_file_location("sel", pathlib.Path(__file__).parents[1] / "scripts" / "select_checkpoint.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.choose


def test_final_chosen_when_it_passes(tmp_path):
    run = _run(tmp_path)
    _gate(run, "final", True)
    assert _choose()(run)["checkpoint"] == "final.pt"


def test_lowest_loss_chosen_when_final_fails(tmp_path):
    run = _run(tmp_path)
    _gate(run, "final", False)
    _gate(run, "best_loss", True)
    rec = _choose()(run)
    assert rec["checkpoint"] == "best_loss.pt" and rec["tried"][0]["g1_pass_at_2_loops"] is False


def test_nothing_selected_when_no_candidate_passes(tmp_path):
    run = _run(tmp_path)
    _gate(run, "final", False)
    _gate(run, "best_loss", False)
    with pytest.raises(SystemExit, match="no checkpoint passes"):
        _choose()(run)


def test_final_failing_without_best_loss_file_stops(tmp_path):
    run = _run(tmp_path, files=("best.pt", "final.pt"))  # runs trained before the rule have no best_loss.pt
    _gate(run, "final", False)
    with pytest.raises(SystemExit, match="no checkpoint passes"):
        _choose()(run)
