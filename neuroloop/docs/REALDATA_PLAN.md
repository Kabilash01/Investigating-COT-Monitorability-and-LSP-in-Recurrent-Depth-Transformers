# Real-data track plan (Phase 9, R0)

Second study, exploratory relative to the synthetic primary endpoint: does what we find on the route puzzles also
hold for a larger U-MoLT-style model pretrained on real English text and fine-tuned on natural-language reasoning
problems with hints? First written 5 Dec 2026; revised 8 Dec 2026 for the updated CLAUDE.md (FineWeb instead of
FineWeb-Edu; R-S1 = the paper's S-size configuration, about 113M). Nothing has been downloaded. Licences:
`docs/DATA_LICENSES.md`. Numbers marked *estimate* are calculations, not measurements; each is replaced by a measured
number when the run happens.

## 1. Datasets

| Dataset | Use | Source and licence | Amount we use |
| --- | --- | --- | --- |
| FineWeb `sample-10BT` | pretraining | `HuggingFaceFW/fineweb`, ODC-By, commit `9bb295dd…` | 3B tokens (R-S1); 6B (R-S2, only with go-ahead) |
| ProntoQA | fine-tuning, easiest | official generator `asaparov/prontoqa`, Apache-2.0 | generated fresh; size fixed in R3 |
| ProsQA | fine-tuning, main real task | released files in `facebookresearch/coconut`, MIT | all released problems, pooled and re-split by structure hash (no generator exists) |
| GSM8K | stretch; accuracy only | `openai/gsm8k`, MIT | 7.47k train (fine-tuning), 1.32k test (evaluation only) |
| GPT-2 BPE tokenizer | tokenization | `openai/gpt-2`, Modified MIT | vocabulary 50,257 |

## 2. Downloads, disk and storage

FineWeb `sample-10BT` is 15 parquet files: 14 of about 2.15 GB and one of 0.57 GB, 30.6 GB in total (read from the
Hugging Face API on 8 Dec 2026). The subset is named for about 10B GPT-2 tokens, so one 2.15 GB file holds about
0.7B tokens (*estimate*).

| Item | Download | Disk on the laptop | Where it lives afterwards |
| --- | --- | --- | --- |
| FineWeb for 3B tokens | 5 files, about 10.8 GB | 10.8 GB raw + 6 GB tokens (2 bytes per token) | raw files deleted after tokenizing; token shards on Hugging Face |
| FineWeb for 6B tokens (R-S2 only) | 9 files, about 19.4 GB | 19.4 GB raw + 12 GB tokens | same |
| ProntoQA, ProsQA, GSM8K, tokenizer | a few MB each | < 1 GB | Hugging Face + laptop |

- Both downloads stay under the 50 GB "ask first" limit. The laptop has about 849 GB free.
- Download, tokenizing and the contamination check run on the laptop (CPU and disk). molab keeps nothing but source
  files between sessions, so it streams token shards from the private Hugging Face repo at the start of each session.
- **File safety:** on 8 Dec 2026 the Hub's virus scan marked 9 of the 15 files safe and 6 "unscanned"
  (`002`, `007`, `009`, `010`, `012`, `013`); none was marked unsafe. We use only files marked safe: `000`, `001`, `003`,
  `004`, `005` for 3B tokens, plus `006`, `008`, `011`, `014` for 6B. Re-check before downloading.

## 3. Token budgets and models

| Run | Parameters | Tokens | Sequence length | Seeds |
| --- | --- | --- | --- | --- |
| R-S1 U-MoLT-style (paper S-size: 6 encoder + 6 decoder layers, 2 loops, `paper` variant) | about 113M (exact count from `utils.count_params` in R2) | 3B | 1,024 | 2 |
| R-S1 `plain` (parameter-matched, not looped) | about 113M | 3B | 1,024 | 1 |
| R-S2 U-MoLT-style (stretch) | about 300M | 6B | 1,024 | 1 at first |
| R-S3 (optional, last, exploratory) | about 1B | planned only if the user agrees after R6 | 1,024 | 1 |

Validation: 0.5% of the token shards, held out before training.

## 4. GPU time (molab RTX PRO 6000) — *estimates*

Method: training compute ≈ 6 × executed parameters per token × tokens. With 2 loops and loop forcing, U-MoLT runs
its encoder and decoder twice per token, so it executes about 2× its parameters; `plain` executes 1×.
Throughput assumed: 120 TFLOP/s sustained in bf16 (about one third of a measured large bf16 matrix multiply on this
GPU), plus about 15% for attention at length 1,024.

| Run | Compute | GPU-hours each | Total |
| --- | --- | --- | --- |
| R-S1 `plain`, 3B tokens | 2.0 × 10¹⁸ FLOP | about 5.5 | 5.5 |
| R-S1 U-MoLT, 3B tokens | 4.1 × 10¹⁸ FLOP | about 11 | 22 (2 seeds) |
| Fine-tuning ProntoQA → ProsQA (→ GSM8K), R-S1 | 0.2B tokens per model | about 1 | about 3 for 3 models, rounded up to 10 for reruns |
| Probes, readers and causal tests on real data | inference only | about 1–2 per model | about 5 |
| R-S2 U-MoLT, 6B tokens (stretch) | 2.2 × 10¹⁹ FLOP | about 58 | 58 |
| Fine-tuning, R-S2 (stretch) | 0.2B tokens | about 2 | 2 |

R-S1 needs about **43 GPU-hours** in all; adding R-S2 needs about **103**. Every U-MoLT pretraining run is above the
6-hour limit and needs the user's go-ahead (Guardrail 8). The first 1,000 steps of each run measure real throughput
and replace these estimates.

## 5. Order and schedule

R0 now (documents). R1 (download, tokenize, contamination check) on the laptop, alongside Phases 4–5. R2 pretraining
in molab GPU gaps; synthetic runs always first. R3–R6 alongside Phases 6–8. R7 in month 6.

## 6. Risks

1. **molab sessions end and delete local files.** An 11-hour run spans several sessions. Mitigation: checkpoint every
   1,000 steps, upload each checkpoint to Hugging Face, resume from the latest. The maximum molab session length is
   unknown: measure it before R2.
2. **Estimates may be off by 2×.** U-MoLT at length 1,024 may run below 120 TFLOP/s. Measure in the first run.
3. **Comparison with the paper.** CLAUDE.md says the paper's S-size runs used FineWeb and Muon; this is to be checked
   against the paper (page cited) in Phase 1.5 and R2. Our 3B-token budget may be smaller than the paper's, so its
   numbers may not be directly comparable (*unverified*).
4. **ProsQA is small and has no generator.** If too few problems exist, R-G2 (≥ 200 positives in `test` and in
   `probe_fit`) may be unreachable. Its size is checked in R3; the fallback is to report it and use the induced cohort
   as a positive control only.
5. **GSM8K will be near zero accuracy at 113M**, so it gives no hint-following positives. It is reported for accuracy only.
6. **Contamination.** GSM8K problems appear on the web and may be in FineWeb. The 13-gram check (R1) removes matching
   documents. ProntoQA and ProsQA use made-up words, so overlap is unlikely, but they are checked too.
7. **New dependencies.** Downloading and tokenizing need Hugging Face `datasets` and `tokenizers`; they must be
   approved before R1. A 1,024-token context and a 50,257-token vocabulary need model-config changes (`max_len`,
   `vocab_size`) and a new data loader, written and tested in R1–R2.
8. **Hugging Face storage limits** for a private repo are unverified; 6–18 GB of shards plus checkpoints must fit
   (check before R1).

## 7. Preregistered gates

R-G1 and R-G2 are in `docs/PREREGISTRATION.md` (Section 8), added before any real-data model is trained.
