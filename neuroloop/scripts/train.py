"""Train one model from a config.

Usage:
    python scripts/train.py --config configs/model_carry.yaml --seed 0
    python scripts/train.py --config configs/model_carry.yaml --seed 0 --resume outputs/runs/carry-s0/last.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

from neuroloop.data.graphs import Puzzle
from neuroloop.data.tokenizer import Tokenizer
from neuroloop.models.looped import ModelConfig, build_model
from neuroloop.tracking import Tracker
from neuroloop.train.trainer import TrainConfig, train
from neuroloop.utils import count_parameters, load_config, pick_device, read_jsonl, save_json, set_seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg["seed"] = args.seed
    set_seed(args.seed)
    device = pick_device(args.device)

    data_dir = Path(cfg["data_dir"])
    train_p = [Puzzle.from_dict(d) for d in read_jsonl(data_dir / "train.jsonl")]
    val_p = [Puzzle.from_dict(d) for d in read_jsonl(data_dir / "val.jsonl")]

    model_cfg = ModelConfig(**{**cfg["model"], "vocab_size": Tokenizer().vocab_size})
    model = build_model(model_cfg)
    train_cfg = TrainConfig(**cfg["train"])
    run_name = f"{cfg['name']}-s{args.seed}"
    out_dir = Path(cfg.get("runs_dir", "outputs/runs")) / run_name
    n_params = count_parameters(model)
    print(f"{run_name}: {n_params:,} parameters on {device}")

    tracking = cfg.get("tracking", {})
    tracker = Tracker(out_dir, {**cfg, "n_params": n_params}, use_wandb=tracking.get("wandb", False),
                      project=tracking.get("project", "neuroloop"), run_name=run_name)
    history = train(model, train_p, val_p, train_cfg, out_dir, args.seed, tracker, device, args.resume)
    tracker.close()
    save_json({**history, "n_params": n_params}, out_dir / "train_history.json")


if __name__ == "__main__":
    main()
