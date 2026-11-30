# Provider audit

Direction rule with a Bonferroni threshold, 1% overall. Confidence is the share of 1000 bootstrap resamples of prompts that give the same verdict.

| Provider | Declared | Detected | Confidence | Prompts scored | Token match |
|---|---|---|---|---|---|
| CoreWeave | bf16 | BF16 | 87% | 57 | 37% |

CoreWeave: FP16 mean 0.075 vs threshold 0.710, FP8 mean 0.106 vs threshold 0.316, INT8 W8A16 mean 0.232 vs threshold 0.361, INT4 AWQ mean 0.060 vs threshold 0.159, BF16, FP8 KV cache mean 0.102 vs threshold 0.349. Other bootstrap verdicts: INT4 AWQ 10%, INT8 W8A16 3%, FP8 0%