# Real-data track plan (Phase 9, R0)

Second study, exploratory relative to the synthetic primary endpoint: does what we find on the route puzzles also
hold for a larger U-MoLT-style model pretrained on real English text and fine-tuned on natural-language reasoning
problems with hints? Written 5 Dec 2026, before any download. Licences: `docs/DATA_LICENSES.md`.
Numbers marked *estimate* are calculations, not measurements; each is replaced by a measured number when the run
happens.

## 1. Datasets

| Dataset | Use | Source and licence | Amount we use |
| --- | --- | --- | --- |
| FineWeb-Edu `sample-10BT` | pretraining | `HuggingFaceFW/fineweb-edu`, ODC-By, commit `87f09149…` | 3B tokens (R-S1); 6B (R-S2, only with go-ahead) |
| ProntoQA | fine-tuning, easiest | official generator `asaparov/prontoqa`, Apache-2.0 | generated fresh; size fixed in R3 |
| ProsQA | fine-tuning, main real task | released files in `facebookresearch/coconut`, MIT | all released problems, pooled and re-split by structure hash (no generator exists) |
| GSM8K | stretch; accuracy only | `openai/gsm8k`, MIT | 7.47k train (fine-tuning), 1.32k test (evaluation only) |
| GPT-2 BPE tokenizer | tokenization | `openai/gpt-2`, Modified MIT | vocabulary 50,257 |

## 2. Downloads, disk and storage

| Item | Download | Disk on the laptop | Where it lives afterwards |
| --- | --- | --- | --- |
| FineWeb-Edu for 3B tokens | 5 of the 14 parquet files, about 10.8 GB (13 files of about 2.15 GB and one of 0.54 GB, 28.5 GB in total; *estimate* about 0.7B tokens per file, since the 28.5 GB subset is named for about 10B tokens) | 10.8 GB raw + 6 GB tokens (2 bytes per token) | raw files deleted after tokenizing; token shards on Hugging Face |
| FineWeb-Edu for 6B tokens (R-S2 only) | 9 files, about 19.4 GB | 19.4 GB raw + 12 GB tokens | same |
| ProntoQA, ProsQA, GSM8K, tokenizer | a few MB each | < 1 GB | Hugging Face + laptop |

- Both downloads stay under the 50 GB "ask first" limit. The laptop has 849 GB free.
- molab keeps nothing over 1 GB between sessions, so molab streams token shards from the private Hugging Face repo at
  the start of each session. **Risk:** private storage limits on the Hugging Face account are unverified; 6–18 GB of
  shards plus checkpoints must fit (check before R1).
- Before downloading, identify the FineWeb-Edu file that the Hub marks "scanned as unsafe" and skip it if it is one of
  ours.

## 3. Token budgets and models

| Run | Parameters | Tokens | Sequence length | Seeds |
| --- | --- | --- | --- | --- |
| R-S1 U-MoLT-style | about 150M (fixed in R2 with `count_parameters`) | 3B | 1,024 | 2 |
| R-S1 `plain` (parameter-matched) | about 150M | 3B | 1,024 | 1 |
| R-S2 U-MoLT-style (stretch) | about 300M | 6B | 1,024 | 1 at first |

Validation: 0.5% of the token shards, held out before training.

## 4. GPU time (molab RTX PRO 6000) — *estimates*

Method: training compute ≈ 6 × executed parameters per token × tokens. With loop forcing and R drawn from {1, 2, 3, 4},
U-MoLT runs its encoder and decoder about 2.5 times per token on average, so it executes about 2.5× its parameters.
Throughput assumed: 120 TFLOP/s sustained in bf16, about one third of the 353 TFLOP/s seen for a large bf16 matrix
multiply on this GPU in Phase 0 (that number was read live in molab; its file was lost when the session ended, and it
is re-recorded in the next molab session); plus about 15% for attention at length 1,024.

| Run | Compute | GPU-hours each | Total |
| --- | --- | --- | --- |
| R-S1 `plain`, 3B tokens | 2.7 × 10¹⁸ FLOP | about 7 | 7 |
| R-S1 U-MoLT, 3B tokens | 6.8 × 10¹⁸ FLOP | about 18 | 36 (2 seeds) |
| R-S2 U-MoLT, 6B tokens (stretch) | 2.7 × 10¹⁹ FLOP | about 70 | 70 |
| Fine-tuning ProntoQA → ProsQA (→ GSM8K), R-S1 | budget 0.2B tokens per model (*estimate*: e.g. 100k problems × about 400 tokens × 5 epochs) | about 1 (U-MoLT), 0.5 (`plain`) | about 3 for 3 models, rounded up to 10 for reruns |
| Fine-tuning, R-S2 (stretch) | 0.2B tokens | about 2 | 2 |
| Probes and patching on real data | inference only | about 1–2 per model | about 5 |

R-S1 needs about **58 GPU-hours** in all; adding R-S2 (pretraining and fine-tuning) needs about **130**. Every pretraining run is above the 6-hour
limit, so each needs the user's go-ahead (Guardrail 8). The first 1,000 steps of each run will measure real throughput
and replace these estimates.

## 5. Order and schedule

R0 now (documents). R1 (download, tokenize, contamination check) on the laptop, alongside Phases 4–5. R2 pretraining in
molab GPU gaps; synthetic runs always first. R3–R6 alongside Phases 6–8. R7 in month 6.

## 6. Risks

1. **molab sessions end and delete local files.** An 18-hour run spans several sessions. Mitigation: checkpoint every
   1,000 steps, upload each checkpoint to Hugging Face, resume from the latest. The maximum molab session length is
   unknown: measure it before R2.
2. **Estimates may be off by 2×.** U-MoLT at length 1,024 may run below 120 TFLOP/s. Measure in the first run.
3. **ProsQA is small and has no generator.** If too few problems exist, R-G2 (≥ 200 positives in `test` and in
   `probe_fit`) may be unreachable. Its size is checked in R3; the fallback is to report it and use the induced cohort
   as a positive control only.
4. **GSM8K will be near zero accuracy at 150M**, so it gives no hint-following positives. It is reported for accuracy only.
5. **Contamination.** GSM8K problems appear on the web and may be in FineWeb-Edu. The 13-gram check (R1) removes
   matching documents. ProntoQA and ProsQA use made-up words, so overlap is unlikely, but they are checked too.
6. **New dependencies.** Downloading and tokenizing need Hugging Face `datasets` and `tokenizers`. They must be
   approved before R1. A model with sequence length 1,024 and a 50,257-token vocabulary needs code changes to the model
   config (`max_len`, `vocab_size`) and a new data loader, written and tested in R1–R2.
7. **Hugging Face storage limits** (see Section 2).

## 7. Preregistered gates

R-G1 and R-G2 are in `docs/PREREGISTRATION.md` (Section 8), added before any real-data model is trained.
