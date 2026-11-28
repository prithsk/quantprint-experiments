# QuantPrint results: 45 runs, 120 probe prompts

## RQ1: shift from each precision against the noise floor

| Comparison | Mean abs shift, nats | AUC against noise |
|---|---|---|
| Same precision, repeat at batch 1 | 0.00000 | --- |
| Same precision, batch 1 vs 8 | 0.00733 | --- |
| Same precision, batch 1 vs 64 | 0.00709 | --- |
| BF16 vs FP16 (control) | 0.00712 | 0.622 |
| BF16 vs FP8 | 0.02658 | 0.964 |
| BF16 vs INT8 W8A16 | 0.01774 | 0.918 |
| BF16 vs INT8 weight-only | 0.00335 | 0.380 |
| BF16 vs INT4 AWQ | 0.06204 | 0.969 |
| BF16 vs BF16, FP8 KV cache | 0.01689 | 0.917 |

## Systematic or random: agreement of per-token shifts across two runs at different batch sizes, the fair test

| Precision | Runs compared | Same sign | Correlation | Tokens compared |
|---|---|---|---|---|
| bf16 (noise) | batch 1 rep 2 vs batch 64 rep 0 | no shift | no shift | 0 |
| FP16 | batch 1 rep 2 vs batch 64 rep 0 | 97.1% | 0.988 | 4,694 |
| FP8 | batch 1 rep 2 vs batch 64 rep 0 | 67.6% | 0.536 | 2,406 |
| INT8 W8A16 | batch 1 rep 2 vs batch 64 rep 0 | 99.0% | 0.998 | 4,022 |
| INT8 weight-only | batch 1 rep 2 vs batch 64 rep 0 | 75.0% | 0.944 | 4 |
| INT4 AWQ | batch 1 rep 2 vs batch 64 rep 0 | 99.8% | 1.000 | 1,904 |
| BF16, FP8 KV cache | batch 1 rep 2 vs batch 64 rep 0 | 78.4% | 0.715 | 3,184 |

## Systematic or random: agreement of per-token shifts across two runs at the same batch size

| Precision | Runs compared | Same sign | Correlation | Tokens compared |
|---|---|---|---|---|
| bf16 (noise) | batch 64 rep 0 vs batch 64 rep 1 | 72.9% | 0.584 | 3,878 |
| FP16 | batch 64 rep 0 vs batch 64 rep 1 | 97.0% | 0.990 | 4,700 |
| FP8 | batch 64 rep 0 vs batch 64 rep 1 | 88.5% | 0.837 | 2,966 |
| INT8 W8A16 | batch 64 rep 0 vs batch 64 rep 1 | 99.0% | 0.998 | 4,025 |
| INT8 weight-only | batch 64 rep 0 vs batch 64 rep 1 | 76.8% | 0.630 | 4,201 |
| INT4 AWQ | batch 64 rep 0 vs batch 64 rep 1 | 99.8% | 1.000 | 1,893 |
| BF16, FP8 KV cache | batch 64 rep 0 vs batch 64 rep 1 | 80.9% | 0.771 | 3,484 |

## Detection power at a 1% false positive rate, by number of probe prompts

| Precision | 5 prompts | 10 prompts | 20 prompts | 50 prompts | 100 prompts | 200 prompts |
|---|---|---|---|---|---|---|
| FP16 | 0% | 3% | 10% | 31% | 86% | 100% |
| FP8 | 100% | 100% | 100% | 100% | 100% | 100% |
| INT8 W8A16 | 93% | 100% | 100% | 100% | 100% | 100% |
| INT8 weight-only | 0% | 0% | 0% | 0% | 0% | 0% |
| INT4 AWQ | 100% | 100% | 100% | 100% | 100% | 100% |
| BF16, FP8 KV cache | 94% | 100% | 100% | 100% | 100% | 100% |

## Direction detector: correlation with each precision's fingerprint, power at 1% false positives

| Precision | Mean score, same precision | Mean score, BF16 noise | 5 prompts | 10 prompts | 20 prompts | 50 prompts |
|---|---|---|---|---|---|---|
| FP16 | 0.989 | 0.639 | 100% | 100% | 100% | 100% |
| FP8 | 0.478 | 0.183 | 39% | 57% | 90% | 100% |
| INT8 W8A16 | 0.998 | 0.223 | 100% | 100% | 100% | 100% |
| INT4 AWQ | 1.000 | -0.012 | 100% | 100% | 100% | 100% |
| BF16, FP8 KV cache | 0.685 | 0.204 | 81% | 98% | 100% | 100% |

## RQ2: attribution accuracy on a held-out batch size

| Probe prompts per decision | 1 | 5 | 10 | 20 | 50 |
|---|---|---|---|---|---|
| Accuracy | 43.1% | 61.0% | 64.7% | 67.8% | 69.2% |

Confusion matrix at 50 prompts per decision, rows true and columns predicted:

| | BF16 | FP16 | FP8 | INT4 AWQ | INT8 W8A16 | INT8 weight-only | BF16, FP8 KV cache |
|---|---|---|---|---|---|---|---|
| BF16 | 197 | 613 | 0 | 0 | 0 | 390 | 0 |
| FP16 | 36 | 864 | 0 | 0 | 0 | 0 | 0 |
| FP8 | 0 | 0 | 882 | 0 | 7 | 0 | 11 |
| INT4 AWQ | 0 | 0 | 0 | 900 | 0 | 0 | 0 |
| INT8 W8A16 | 0 | 0 | 0 | 0 | 888 | 0 | 12 |
| INT8 weight-only | 314 | 586 | 0 | 0 | 0 | 0 | 0 |
| BF16, FP8 KV cache | 0 | 0 | 0 | 0 | 61 | 0 | 839 |
