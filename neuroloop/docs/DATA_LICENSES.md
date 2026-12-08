# Data and tokenizer licences (real-data track, Phase 9 R0)

Checked at each source on 5–6 Dec 2026 (FineWeb on 8 Dec 2026) (commits read with `git ls-remote` and the Hugging Face API on 6 Dec), by reading the pages listed. Nothing has been downloaded.
"Unverified" means the source did not state it or the page could not be read in full.

| Item | Licence as stated | Where it is stated | Version / commit seen | Size | Notes |
| --- | --- | --- | --- | --- | --- |
| FineWeb, `sample-10BT` (`HuggingFaceFW/fineweb`) | ODC-By (`odc-by` licence field) | https://huggingface.co/datasets/HuggingFaceFW/fineweb | commit `9bb295ddab0e05d785b879661af7260fed5140fc` (read 8 Dec 2026) | 15 parquet files: 14 of about 2.15 GB and one of 0.57 GB, 30,639,384,917 bytes in total | Replaces FineWeb-Edu (CLAUDE.md, 8 Dec 2026). Licence text and any extra terms of use (e.g. Common Crawl terms of use for the underlying pages) were not read in full: **unverified**. Virus scan on 8 Dec 2026: 9 files safe, 6 unscanned, none unsafe; only safe files are used. Token count of the subset is not stated in the file list (the name implies about 10B GPT-2 tokens: **unverified**). |
| ProntoQA (official generator `asaparov/prontoqa`) | Apache License 2.0 | https://github.com/asaparov/prontoqa/blob/main/LICENSE | commit `0a6412b6fddf46324a1cb96e066dd7b3d89b87d6` (HEAD on 6 Dec 2026) | generator code only | Pin this commit in R3. |
| ProsQA (from the Coconut repository `facebookresearch/coconut`) | MIT, "Copyright (c) Meta Platforms, Inc. and affiliates" | https://github.com/facebookresearch/coconut (LICENSE file, README) | commit `27273cb8cca4bb763c041a63b036d0c3b7cbbb48` (HEAD on 6 Dec 2026) | `data/prosqa_*.json` (file names and split sizes **unverified**) | LICENSE file confirmed MIT by the phase-verifier on 6 Dec 2026. The repository has no ProsQA generator, so the released files are used and re-split (CLAUDE.md Phase 9). |
| GSM8K (`openai/grade-school-math`, `openai/gsm8k`) | MIT, "Copyright (c) 2021 OpenAI" | https://github.com/openai/grade-school-math/blob/master/LICENSE; Hugging Face licence field `mit` | GitHub commit `3101c7d5072418e28b9008a6636bde82a006892c`; Hugging Face revision `740312add88f781978c0658806c59bc2815b9866` (last modified 23 Mar 2026); GitHub repository archived 8 Apr 2026 | train 7.47k, test 1.32k problems (Hugging Face `main` config) | Download size (about 5.9 MB) is **unverified**. |
| GPT-2 BPE tokenizer (`openai/gpt-2`, `openai-community/gpt2`) | "Modified MIT License" on GitHub; `mit` on the Hugging Face model card | https://github.com/openai/gpt-2/blob/master/LICENSE; https://huggingface.co/openai-community/gpt2 | GitHub commit `9b63575ef42771a015060c964af2c3da4cf7c8ab`; Hugging Face revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`; GitHub repository archived 8 Apr 2026 | vocabulary files only (a few MB) | The two sources differ; we follow the stricter GitHub text. Its added request is to state clearly when content was created using GPT-2; we use only the tokenizer, and we will name it in every write-up. Whether the tokenizer files carry a separate licence is **unverified**. |

## Obligations for our use

- **FineWeb (ODC-By):** attribute the dataset in every report and thesis that uses it; do not redistribute the raw text. Our token shards stay in the private Hugging Face repo.
- **ProntoQA (Apache-2.0), ProsQA and GSM8K (MIT):** keep the licence notices with any copy; cite the papers.
- **GPT-2 tokenizer:** credit OpenAI's GPT-2 tokenizer in the write-up.
