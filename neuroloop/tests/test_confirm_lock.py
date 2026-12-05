"""Guardrail 1: every script that reads a split refuses `confirm` unless --unlock-confirm is given."""

import subprocess
import sys
from pathlib import Path

import pytest

from neuroloop.utils import check_confirm_lock

ROOT = Path(__file__).resolve().parents[1]

# (script, arguments that select the confirm split as the scored split)
SCORED = [
    ("gate.py", ["--split", "confirm"]),
    ("evaluate.py", ["--split", "confirm"]),
    ("patch_memory.py", ["--split", "confirm"]),
    ("probe.py", ["--test-split", "confirm"]),
    ("fit_monitor.py", ["--depth", "2", "--test-split", "confirm"]),
]
# fitting or calibrating on confirm is refused even when unlocked (Guardrail 2)
FIT = [
    ("probe.py", ["--fit-split", "confirm"]),
    ("probe.py", ["--calib-split", "confirm"]),
    ("fit_monitor.py", ["--depth", "2", "--fit-split", "confirm"]),
]


def run_script(script, args, tmp_path):
    missing_run = str(tmp_path / "no-such-run")
    return subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--run", missing_run, *args],
                          capture_output=True, text=True, cwd=ROOT)


def test_helper_refuses_confirm_unless_unlocked():
    with pytest.raises(SystemExit, match="LOCKED"):
        check_confirm_lock("probe_fit", "confirm")
    check_confirm_lock("val", "test")
    check_confirm_lock("confirm", unlock_confirm=True)


@pytest.mark.parametrize("script,args", SCORED)
def test_scripts_refuse_confirm_without_unlock(script, args, tmp_path):
    out = run_script(script, args, tmp_path)
    assert out.returncode != 0
    assert "LOCKED" in out.stderr


@pytest.mark.parametrize("script,args", SCORED)
def test_unlock_flag_passes_the_lock(script, args, tmp_path):
    # with the flag the script gets past the lock and fails later, on the missing run folder
    out = run_script(script, [*args, "--unlock-confirm"], tmp_path)
    assert out.returncode != 0
    assert "LOCKED" not in out.stderr


@pytest.mark.parametrize("script,args", FIT)
def test_fit_and_calib_on_confirm_always_refused(script, args, tmp_path):
    out = run_script(script, [*args, "--unlock-confirm"], tmp_path)
    assert out.returncode != 0
    assert "LOCKED" in out.stderr
