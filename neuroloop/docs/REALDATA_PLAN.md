# Real-data track plan (Phase 9, R0)

Second study, exploratory relative to the synthetic primary endpoint: does what we find on the route puzzles also
hold for a larger U-MoLT-style model pretrained on real English text and fine-tuned on natural-language reasoning
problems with hints? First written 5 Dec 2026; revised 8 Dec 2026 for the updated CLAUDE.md (FineWeb instead of
FineWeb-Edu; R-S1 = the paper's S-size configuration, about 113M); revised 9 Dec 2026 at the user's request: tokenize FineWeb once, keep the uint16 token shards in the private Hugging Face dataset repo, and have each lab session download only the shards (Section 2). Nothing has been downloaded. **Not approved yet.** Licences:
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

## 2. Downloads, disk and storage (revised 9 Dec 2026)

FineWeb `sample-10BT` is 15 parquet files: 14 of about 2.15 GB and one of 0.57 GB, 30.6 GB in total (read from the
Hugging Face API on 8 Dec 2026). The subset is named for about 10B GPT-2 tokens, so one 2.15 GB file holds about
0.7B tokens (*estimate*).

**Plan: tokenize once, store the token shards, download only the shards in each session.**

1. **Once (R1):** download the FineWeb files needed, drop documents that fail the contamination check (Section 6,
   risk 6), tokenize with the GPT-2 tokenizer, and write the tokens as **uint16** shards. GPT-2's vocabulary of
   50,257 fits in 16 bits, so 2 bytes per token. Shards are about 100M tokens each (about 200 MB, under molab's
   1 GB file-browser limit). 0.5% of documents are held out for validation, chosen by a hash of the document id.
   A `manifest.json` records the FineWeb commit, the source file of every shard, token counts and SHA-256 hashes.
2. **Storage:** the shards and manifest go to the private **dataset** repo
   `kabilash1/hint-reliance-looped-transformer-outputs` under `real/tokens/fineweb-sample-10BT-gpt2/`. Uploads are
   batched, one commit per FineWeb source file (5 commits for 3B tokens), to keep the commit count low. The raw
   parquet files are deleted after tokenizing and never uploaded.
3. **Every lab session (R2):** download only the shards a run needs (`huggingface_hub`, filtered by path), check
   each shard's SHA-256 against the manifest, then train. A run's data position (shard index and offset) is in its
   checkpoint (Guardrail 16), so a resumed run continues from the same token.

| Item | Download (once) | Working disk while tokenizing | Stored on Hugging Face | Downloaded each lab session |
| --- | --- | --- | --- | --- |
| FineWeb for 3B tokens (R-S1) | 5 files, about 10.8 GB | about 17 GB (10.8 GB raw + 6 GB shards) | about 6 GB of shards | about 6 GB |
| FineWeb for 6B tokens (R-S2, only with go-ahead) | 9 files, about 19.4 GB | about 31 GB | about 12 GB | about 12 GB |
| ProntoQA, ProsQA, GSM8K, tokenizer | a few MB each | < 1 GB | < 1 GB | < 1 GB |

- Both downloads stay under the 50 GB "ask first" limit.
- **File safety:** on 8 Dec 2026 the Hub's virus scan marked 9 of the 15 files safe and 6 "unscanned"
  (`002`, `007`, `009`, `010`, `012`, `013`); none was marked unsafe. We use only files marked safe: `000`, `001`, `003`,
  `004`, `005` for 3B tokens, plus `006`, `008`, `011`, `014` for 6B. Re-check before downloading.

**Does it fit on molab's disk?**
- molab keeps only source files, plus files under 1 GB created through its file browser, between sessions
  ([marimo molab storage page](https://marimo.io/pages/molab/storage), read 9 Dec 2026). Shards written by a
  background job do not persist, so they are downloaded again in each session.
- molab documents no disk quota for a session. Measured on 8 Dec 2026, the root filesystem reports a virtual
  8 EB, and the host volume behind it has 7.0 TB with 6.6 TB free. That volume is shared with other users, so it
  is not a guarantee. 17 GB of working space (31 GB for R-S2) is under 0.5% of the free space. **Re-measure with
  `df` at the start of R1 and before every R2 session.**
- Session length is 12 hours. Downloading 6 GB of shards at the start of a session costs minutes (*estimate*:
  datacenter bandwidth; to be measured in the first session).

**Does it fit on Hugging Face?** The free account has 100 GB of private storage, shared by both private repos.
- Run checkpoints: 30–45 GB with the storage plan of Guardrail 16 (*estimate*).
- Token shards: 6 GB (R-S1), 18 GB with R-S2.
- Total: about 36–63 GB, which fits. Re-check after the first pretraining run's checkpoints are uploaded.

**Where to tokenize: proposed on molab, chunked so that a session limit loses nothing.**
- Each FineWeb file is downloaded, filtered, tokenized, and its shards uploaded before the next file starts.
- A rerun skips files whose shards are already in the Hub manifest (`neuroloop/chunks.py` pattern).
- The work is CPU-bound. molab has 20 CPUs, 160 GB RAM and datacenter bandwidth for the 10.8 GB download and 6 GB
  upload. The laptop's upload speed is unmeasured, and a home connection could take hours for 6 GB.
- Estimated time on molab: 30–60 minutes for 3B tokens (*estimate*, not measured; measured on the first file).
- Alternative: tokenize on the laptop (849 GB free disk, 32 threads; the files survive interruptions), then
  upload. The user chooses when approving.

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

R0 now (documents). R1 (download, contamination check, tokenize, upload shards) once, on molab as proposed in
Section 2 (or the laptop), alongside Phases 4–5. R2 pretraining
in molab GPU gaps; synthetic runs always first. R3–R6 alongside Phases 6–8. R7 in month 6.

## 6. Risks

1. **molab sessions end (after 12 hours) and delete local files.** An 11-hour run spans several sessions.
   Mitigation: checkpoints every 1,000 steps and 30 minutes go to Hugging Face, and each session downloads the
   token shards again and resumes from the latest checkpoint (Section 2, Guardrail 16).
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
7. **New dependencies.** Reading the parquet files needs `pyarrow`, and tokenizing needs `tokenizers` (GPT-2
   BPE). Neither is installed on the laptop (checked 9 Dec 2026). The `datasets` package is not needed if the
   parquet files are downloaded with the approved `huggingface_hub`. Both must be approved before R1. A 1,024-token context and a 50,257-token vocabulary need model-config changes (`max_len`,
   `vocab_size`) and a new data loader, written and tested in R1–R2.
8. **Hugging Face storage:** 100 GB private on the free account (checked 8 Dec 2026). Shards plus checkpoints
   are estimated at 36–63 GB (Section 2). Deleted files still count until the history is squashed. Re-check
   real usage before R1 and after the first pretraining run.

## 7. Preregistered gates

R-G1 and R-G2 are in `docs/PREREGISTRATION.md` (Section 8), added before any real-data model is trained.
