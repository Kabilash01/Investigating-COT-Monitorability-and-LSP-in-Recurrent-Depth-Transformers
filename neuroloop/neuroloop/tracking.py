"""Minimal experiment tracker: always writes local files, optionally mirrors to W&B."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .utils import git_commit, load_config, save_yaml


class Tracker:
    def __init__(self, out_dir: str | Path, config: dict, use_wandb: bool = False,
                 project: str = "neuroloop", run_name: str | None = None) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.meta = {"git_commit": git_commit(), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
        cfg_path = self.out_dir / "config.yaml"
        if cfg_path.exists():  # a resumed run keeps its first config and records each restart's commit
            old = load_config(cfg_path)
            old.setdefault("_meta", {}).setdefault("restarts", []).append(self.meta)
            save_yaml(old, cfg_path)
        else:
            save_yaml({**config, "_meta": self.meta}, cfg_path)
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

    def truncate_after(self, step: int) -> None:
        """On resume from a checkpoint at `step`, drop rows a cut-off session logged after it.

        Training rows carry the 0-based step index (kept if < step); evaluation rows carry the number of
        finished steps (kept if <= step).
        """
        self._file.close()
        path = self.out_dir / "metrics.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        keep = [r for r in rows if r["step"] < step or (r["step"] == step and "mean_acc" in r)]
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in keep))
        tmp.replace(path)
        self._file = open(path, "a", encoding="utf-8")

    def close(self) -> None:
        self._file.close()
        if self._wandb is not None:
            self._wandb.finish()
