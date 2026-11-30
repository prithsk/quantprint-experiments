# Text agreement with each local setup

Reference folder data-llama3.1-8b-l40s. Each cell: share of prompts whose reply agrees with that setup's batch-1 greedy reply over the whole length, then the median characters in common.

| Source | prompts | BF16 | FP16 | FP8 | INT8 W8A16 | INT4 AWQ | BF16, FP8 KV cache | best |
|---|---|---|---|---|---|---|---|---|
| CoreWeave | 119 | 13%, 62 | 13%, 65 | 10%, 62 | 12%, 65 | 4%, 51 | 12%, 62 | BF16 |
| local bf16 batch 1 rep 1 | 120 | 100%, 288 | 72%, 250 | 28%, 112 | 46%, 152 | 7%, 64 | 43%, 154 | BF16 |
| local bf16 batch 1 rep 2 | 120 | 100%, 288 | 72%, 250 | 28%, 112 | 46%, 152 | 7%, 64 | 43%, 154 | BF16 |
| local bf16 batch 8 rep 0 | 120 | 80%, 270 | 63%, 226 | 28%, 104 | 42%, 140 | 7%, 62 | 44%, 144 | BF16 |
| local bf16 batch 8 rep 1 | 120 | 80%, 269 | 64%, 232 | 28%, 103 | 42%, 142 | 8%, 62 | 43%, 142 | BF16 |
| local bf16 batch 8 rep 2 | 120 | 78%, 269 | 64%, 235 | 28%, 104 | 41%, 140 | 7%, 62 | 45%, 148 | BF16 |
| local bf16 batch 64 rep 0 | 120 | 75%, 250 | 70%, 250 | 28%, 109 | 42%, 146 | 7%, 64 | 43%, 154 | BF16 |
| local bf16 batch 64 rep 1 | 120 | 75%, 263 | 66%, 238 | 28%, 115 | 42%, 160 | 7%, 66 | 41%, 144 | BF16 |
| local bf16 batch 64 rep 2 | 120 | 76%, 250 | 68%, 241 | 24%, 112 | 46%, 162 | 7%, 66 | 44%, 154 | BF16 |