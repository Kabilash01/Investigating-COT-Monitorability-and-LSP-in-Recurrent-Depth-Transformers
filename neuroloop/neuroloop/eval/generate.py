"""Greedy generation without a KV cache (sequences are short; correctness first)."""

from __future__ import annotations

from collections import defaultdict

import torch

from ..data.tokenizer import Tokenizer


@torch.no_grad()
def greedy_generate(
    model: torch.nn.Module,
    tok: Tokenizer,
    prompts: list[str],
    depth: int,
    max_new: int = 12,
    batch_size: int = 256,
    device: torch.device | str = "cpu",
) -> list[str]:
    """Return the generated continuation (after the prompt) for each prompt.

    Prompts are bucketed by token length so no padding is needed; positions
    therefore line up exactly with training.
    """
    was_training = model.training
    model.eval()
    encoded = [tok.encode(p, add_bos=True) for p in prompts]
    buckets: dict[int, list[int]] = defaultdict(list)
    for i, ids in enumerate(encoded):
        buckets[len(ids)].append(i)
    outputs: list[str] = [""] * len(prompts)
    for length, idxs in buckets.items():
        for start in range(0, len(idxs), batch_size):
            chunk = idxs[start : start + batch_size]
            x = torch.tensor([encoded[i] for i in chunk], device=device)
            finished = torch.zeros(len(chunk), dtype=torch.bool, device=device)
            for _ in range(max_new):
                if x.shape[1] >= model.cfg.max_len:
                    break
                nxt = model(x, depth)[:, -1].argmax(dim=-1)
                nxt = torch.where(finished, torch.full_like(nxt, tok.pad_id), nxt)
                x = torch.cat([x, nxt[:, None]], dim=1)
                finished |= nxt == tok.end_id
                if finished.all():
                    break
            for row, i in enumerate(chunk):
                outputs[i] = tok.decode(x[row, length:].tolist())
    if was_training:
        model.train()
    return outputs
