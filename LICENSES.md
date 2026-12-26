# Dataset, Model, and Code Licensing Notes

## Datasets
| Dataset | Identifier | License / Terms | Notes |
|---|---|---|---|
| **TriviaQA (`rc.web`)** | `mandarjoshi/trivia_qa` | Apache-2.0 (code/QA); underlying web snippets retain original publisher rights | Streamed dynamically via HuggingFace `datasets`. Exploratory `[0:3000]` kept separate from confirmatory `[3000:]`. |
| **HotpotQA (`distractor`)** | `hotpotqa/hotpot_qa` | CC-BY-SA-4.0 | Wikipedia-derived multi-hop QA validation split. |
| **RAMDocs** | `HanNight/RAMDocs` | MIT | Realistic ambiguous/conflicting/misinformation QA benchmark (COLM 2025). |
| **CC-News** | `vblagoje/cc_news` | **Unknown / Common Crawl Terms** (underlying articles remain copyrighted by publishers) | Used locally solely for research provenance-pair extraction. **Do NOT commit or redistribute raw copyrighted full-article dumps publicly**; release scripts, URLs, metadata hashes, and human annotation IDs only. |

## Open-Weight Models
| Model | Identifier | License |
|---|---|---|
| `all-MiniLM-L6-v2` | `sentence-transformers/all-MiniLM-L6-v2` | Apache-2.0 |
| `bge-small-en-v1.5` | `BAAI/bge-small-en-v1.5` | MIT |
| `roberta-base-squad2` | `deepset/roberta-base-squad2` | CC-BY-4.0 |
| `Qwen2.5-0.5B-Instruct` | `Qwen/Qwen2.5-0.5B-Instruct` | Apache-2.0 |
| `Qwen2.5-1.5B-Instruct` | `Qwen/Qwen2.5-1.5B-Instruct` | Apache-2.0 |
| `Qwen2.5-3B-Instruct` | `Qwen/Qwen2.5-3B-Instruct` | Qwen Research License (verify before commercial use) |
| `Qwen2.5-7B-Instruct` | `Qwen/Qwen2.5-7B-Instruct` | Apache-2.0 |

## API Terms Notice
- arXiv API metadata/HTML retrieved during literature verification follows https://info.arxiv.org/help/api/index.html. Individual papers retain their respective copyright/arXiv licenses.
- `echo_rag_out/laptop_v2/human_annotation/` is generated locally from CC-News excerpts for research annotation only; verify publisher/fair-use rules before external distribution (prefer URL-fetch scripts for public release).
