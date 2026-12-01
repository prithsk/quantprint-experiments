# Text agreement with each local setup

Reference folder data-muse-glimmer-30b. Each cell: share of prompts whose reply agrees with that setup's batch-1 greedy reply over the whole length, then the median characters in common.

| Source | prompts | BF16 | FP16 | best |
|---|---|---|---|---|
| Together | 10 | 0%, 0 | 0%, 0 | BF16 |
| local bf16 batch 1 rep 1 | 120 | 100%, 302 | 70%, 280 | BF16 |
| local bf16 batch 1 rep 2 | 120 | 100%, 302 | 70%, 280 | BF16 |
| local bf16 batch 8 rep 0 | 120 | 72%, 282 | 75%, 288 | FP16 |
| local bf16 batch 8 rep 1 | 120 | 73%, 286 | 75%, 287 | FP16 |
| local bf16 batch 8 rep 2 | 120 | 72%, 286 | 73%, 284 | FP16 |
| local bf16 batch 64 rep 0 | 120 | 72%, 286 | 72%, 280 | BF16 |
| local bf16 batch 64 rep 1 | 120 | 62%, 272 | 69%, 279 | FP16 |
| local bf16 batch 64 rep 2 | 120 | 70%, 286 | 72%, 284 | FP16 |