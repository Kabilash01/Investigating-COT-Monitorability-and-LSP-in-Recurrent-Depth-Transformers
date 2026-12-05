"""Minimal experiment tracker: always writes local files, optionally mirrors to W&B."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .utils import git_commit, save_yaml


class Tracker:
    def __init__(self, out_dir: str | Path, config: dict, use_wandb: bool = False,
                 project: str = "neuroloop", run_name: str | None = None) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.meta = {"git_commit": git_commit(), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
        save_yaml({**config, "_meta": self.meta}, self.out_dir / "config.yaml")
        self._file = open(self.out_dir / "metrics.jsonl", "a", encoding="utf-8")
        self._wandb = None
        if use_wandb:
            try:
                import wandb  # type: ignore

                self._wandb = wandb.init(project=project, name=run_name, config=config, dir=str(self.out_dir))
            except Exception as exc:  # noqa: BLE001 - tracking must never kill a run
                print(f"[tracker] W&B disabled: {exc}")

    def log(self, step: int, metrics: dict[str, Any]) -> None:
        row = {"step": step, "time": time.time(), **metrics}
        self._file.write(json.dumps(row) + "\n")
        self._file.flush()
        if self._wandb is not None:
            self._wandb.log(metrics, step=step)

    def close(self) -> None:
        self._file.close()
        if self._wandb is not None:
            self._wandb.finish()
