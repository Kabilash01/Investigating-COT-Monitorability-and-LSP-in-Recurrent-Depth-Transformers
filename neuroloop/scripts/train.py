"""Train one model from a config.

Usage (lab machine; HF_TOKEN must be set):
    python scripts/train.py --config configs/model_umolt.yaml --seed 0
Laptop smoke runs, no Hugging Face:
    python scripts/train.py --config configs/smoke_umolt.yaml --seed 0 --no-hub

The same command resumes: from the newest valid local checkpoint, else from the Hub. After --max-hours
the run saves, uploads, waits for the upload and exits ("stopped for session limit").
"""

from __future__ import annotations

import argparse
from pathlib import Path

from neuroloop.data.graphs import Puzzle
from neuroloop.data.tokenizer import Tokenizer
from neuroloop.hub import DEFAULT_REPO, HFBackend, RunSync
from neuroloop.models.looped import ModelConfig, build_model
from neuroloop.tracking import Tracker
from neuroloop.train.trainer import TrainConfig, train
from neuroloop.train.checkpoint import atomic_write_json, step_checkpoints
from neuroloop.utils import count_parameters, load_config, pick_device, read_jsonl, set_seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-hours", type=float, default=11.0, help="stop cleanly after this long (12-hour lab session)")
    ap.add_argument("--hub-repo", default=DEFAULT_REPO, help="private Hugging Face model repo for run records")
    ap.add_argument("--no-hub", action="store_true", help="laptop smoke runs only: no upload, local resume only")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg["seed"] = args.seed
    set_seed(args.seed)
    device = pick_device(args.device)

    data_dir = Path(cfg["data_dir"])
    train_p = [Puzzle.from_dict(d) for d in read_jsonl(data_dir / "train.jsonl")]
    val_p = [Puzzle.from_dict(d) for d in read_jsonl(data_dir / "val.jsonl")]

    # Phase 1.5: the dataclass defaults ("simple", "adamw") exist only so v1.1 checkpoints load;
    # a training config must name its variant and optimiser, so nothing silently trains the old model.
    for section, key in (("model", "arch_variant"), ("train", "optimizer")):
        if key not in cfg[section]:
            raise SystemExit(f"{args.config}: set {section}.{key} explicitly (paper / muon_adamw since Phase 1.5)")
    model_cfg = ModelConfig(**{**cfg["model"], "vocab_size": Tokenizer().vocab_size})
    model = build_model(model_cfg)
    train_cfg = TrainConfig(**cfg["train"])
    run_name = f"{cfg['name']}-s{args.seed}"
    out_dir = Path(cfg.get("runs_dir", "outputs/runs")) / run_name
    n_params = count_parameters(model)
    print(f"{run_name}: {n_params:,} parameters on {device}")

    if any((out_dir / f).exists() for f in ("best.pt", "final.pt")) and not step_checkpoints(out_dir):
        raise SystemExit(f"{out_dir} holds a finished or older-format run without step checkpoints; "
                         "never overwrite a run folder: use a new run name.")
    sync = None if args.no_hub else RunSync(HFBackend(args.hub_repo), run_name)  # stops here if HF_TOKEN is missing
    tracking = cfg.get("tracking", {})
    tracker = Tracker(out_dir, {**cfg, "n_params": n_params}, use_wandb=tracking.get("wandb", False),
                      project=tracking.get("project", "neuroloop"), run_name=run_name)
    history = train(model, train_p, val_p, train_cfg, out_dir, args.seed, tracker, device, args.max_hours, sync)
    tracker.close()
    atomic_write_json(out_dir / "train_history.json", {**history, "n_params": n_params})
    if sync is not None:
        sync.upload(out_dir / "train_history.json", out_dir / "metrics.jsonl", out_dir / "config.yaml")
        sync.squash()  # deleted checkpoints stop counting against the Hub quota
        sync.close()


if __name__ == "__main__":
    main()
