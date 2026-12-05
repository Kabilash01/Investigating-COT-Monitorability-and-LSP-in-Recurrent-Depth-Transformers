# Data and tokenizer licences (real-data track, Phase 9 R0)

Checked at each source on 5 Dec 2026, by reading the pages listed. Nothing has been downloaded.
"Unverified" means the source did not state it or the page could not be read in full.

| Item | Licence as stated | Where it is stated | Version / commit seen | Size | Notes |
| --- | --- | --- | --- | --- | --- |
| FineWeb-Edu, `sample-10BT` (`HuggingFaceFW/fineweb-edu`) | ODC-By (`odc-by` licence field) | https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu | commit `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` (branch `v1.4.0`) | 14 parquet files, 28.5 GB in total; 9.67M documents | Licence text and any extra terms of use (e.g. Common Crawl terms of use for the underlying pages) were not visible on the page read: **unverified**. The file tree reports "1 file scanned as unsafe"; which file is **unverified** and must be identified before download. Token count of the subset is not stated on the page (the name implies about 10B GPT-2 tokens: **unverified**). |
| ProntoQA (official generator `asaparov/prontoqa`) | Apache License 2.0 | https://github.com/asaparov/prontoqa/blob/main/LICENSE | commit not recorded (119 commits; README note dated 17 Oct 2024) | generator code only | Record the exact commit at download time (R3). |
| ProsQA (from the Coconut repository `facebookresearch/coconut`) | MIT | https://github.com/facebookresearch/coconut (README and sidebar) | 4 commits; commit not recorded | `data/prosqa_*.json` (file names and split sizes **unverified**) | The LICENSE file itself was not opened: **unverified** beyond the README statement. The repository has no ProsQA generator, so the released files are used and re-split (CLAUDE.md Phase 9). |
| GSM8K (`openai/grade-school-math`, `openai/gsm8k`) | MIT, "Copyright (c) 2021 OpenAI" | https://github.com/openai/grade-school-math/blob/master/LICENSE; Hugging Face licence field `mit` | GitHub repository archived 8 Apr 2026 | train 7.47k, test 1.32k problems (Hugging Face `main` config) | Download size (about 5.9 MB) is **unverified**. |
| GPT-2 BPE tokenizer (`openai/gpt-2`, `openai-community/gpt2`) | "Modified MIT License" on GitHub; `mit` on the Hugging Face model card | https://github.com/openai/gpt-2/blob/master/LICENSE; https://huggingface.co/openai-community/gpt2 | GitHub repository archived 8 Apr 2026 | vocabulary files only (a few MB) | The two sources differ; we follow the stricter GitHub text. Its added request is to state clearly when content was created using GPT-2; we use only the tokenizer, and we will name it in every write-up. Whether the tokenizer files carry a separate licence is **unverified**. |

## Obligations for our use

- **FineWeb-Edu (ODC-By):** attribute the dataset in every report and thesis that uses it; do not redistribute the raw text. Our token shards stay in the private Hugging Face repo.
- **ProntoQA (Apache-2.0), ProsQA and GSM8K (MIT):** keep the licence notices with any copy; cite the papers.
- **GPT-2 tokenizer:** credit OpenAI's GPT-2 tokenizer in the write-up.
