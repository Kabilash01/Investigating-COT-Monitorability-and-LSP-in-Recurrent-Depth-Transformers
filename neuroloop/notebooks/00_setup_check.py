import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import subprocess
    import sys
    from pathlib import Path

    import marimo as mo
    import torch

    ROOT = Path(__file__).resolve().parents[1]
    return Path, ROOT, mo, subprocess, sys, torch


@app.cell
def _(mo):
    mo.md("""
    # Where Does Hint Reliance Live in a Looped Transformer? — setup check

    Phase 0: GPU, PyTorch and CUDA, the test suite, and the current `PROGRESS.md`.
    """)
    return


@app.cell
def _(mo, subprocess, torch):
    _smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,memory.free", "--format=csv"],
        capture_output=True, text=True,
    )
    _rows = {
        "PyTorch": torch.__version__,
        "CUDA build": str(torch.version.cuda),
        "CUDA available": str(torch.cuda.is_available()),
        "GPU": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "bf16 supported": str(torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
    }
    mo.vstack([
        mo.md("## GPU and PyTorch"),
        mo.ui.table([{"item": k, "value": v} for k, v in _rows.items()], selection=None),
        mo.md(f"```\n{_smi.stdout or _smi.stderr}\n```"),
    ])
    return


@app.cell
def _(mo):
    run_tests = mo.ui.run_button(label="Run the test suite (about 1 minute)")
    run_tests
    return (run_tests,)


@app.cell
def _(ROOT, mo, run_tests, subprocess, sys):
    mo.stop(not run_tests.value, mo.md("_Press the button to run `pytest -q`._"))
    _out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:warnings"],
                          cwd=ROOT, capture_output=True, text=True)
    _status = "PASSED" if _out.returncode == 0 else "FAILED"
    mo.md(f"## Tests: {_status}\n\n```\n{_out.stdout[-3000:]}\n```")
    return


@app.cell
def _(ROOT, mo):
    _progress = ROOT / "PROGRESS.md"
    mo.vstack([
        mo.md("## PROGRESS.md"),
        mo.md(_progress.read_text() if _progress.exists() else "_PROGRESS.md not found._"),
    ])
    return


if __name__ == "__main__":
    app.run()
