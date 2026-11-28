# QuantPrint results: 39 runs, 120 probe prompts

## RQ1: shift from each precision against the noise floor

| Comparison | Mean abs shift, nats | AUC against noise |
|---|---|---|
| Same precision, repeat at batch 1 | 0.00000 | --- |
| Same precision, batch 1 vs 8 | 0.00573 | --- |
| Same precision, batch 1 vs 64 | 0.00608 | --- |
| BF16 vs FP16 (control) | 0.00607 | 0.649 |
| BF16 vs FP8 | 0.03103 | 0.989 |
| BF16 vs INT8 weight-only | 0.00590 | 0.623 |
| BF16 vs BF16, FP8 KV cache | 0.01800 | 0.967 |
| BF16 vs INT4 W4A16 | nan | nan |

## Systematic or random: agreement of per-token shifts across two runs at different batch sizes, the fair test

| Precision | Runs compared | Same sign | Correlation | Tokens compared |
|---|---|---|---|---|
| bf16 (noise) | batch 1 rep 2 vs batch 64 rep 0 | no shift | no shift | 0 |
| FP16 | batch 1 rep 2 vs batch 64 rep 0 | 96.5% | 0.987 | 5,836 |
| FP8 | batch 1 rep 2 vs batch 64 rep 0 | 71.4% | 0.596 | 2,820 |
| INT8 weight-only | batch 1 rep 2 vs batch 64 rep 0 | 66.2% | 0.504 | 4,735 |
| BF16, FP8 KV cache | batch 1 rep 2 vs batch 64 rep 0 | 78.0% | 0.762 | 3,847 |
| INT4 W4A16 | batch 1 rep 2 vs batch 64 rep 0 | no shift | no shift | 0 |

## Systematic or random: agreement of per-token shifts across two runs at the same batch size

| Precision | Runs compared | Same sign | Correlation | Tokens compared |
|---|---|---|---|---|
| bf16 (noise) | batch 64 rep 0 vs batch 64 rep 1 | 80.0% | 0.681 | 5,044 |
| FP16 | batch 64 rep 0 vs batch 64 rep 1 | 97.5% | 0.989 | 5,799 |
| FP8 | batch 64 rep 0 vs batch 64 rep 1 | 97.0% | 0.961 | 3,426 |
| INT8 weight-only | batch 64 rep 0 vs batch 64 rep 1 | 80.9% | 0.697 | 5,161 |
| BF16, FP8 KV cache | batch 64 rep 0 vs batch 64 rep 1 | 88.0% | 0.841 | 4,255 |
| INT4 W4A16 | batch 64 rep 0 vs batch 64 rep 1 | no shift | no shift | 0 |

## Detection power at a 1% false positive rate, by number of probe prompts

| Precision | 5 prompts | 10 prompts | 20 prompts | 50 prompts | 100 prompts | 200 prompts |
|---|---|---|---|---|---|---|
| FP16 | 1% | 2% | 12% | 74% | 94% | 100% |
| FP8 | 100% | 100% | 100% | 100% | 100% | 100% |
| INT8 weight-only | 2% | 4% | 10% | 51% | 73% | 100% |
| BF16, FP8 KV cache | 100% | 100% | 100% | 100% | 100% | 100% |

## Direction detector: correlation with each precision's fingerprint, power at 1% false positives

| Precision | Mean score, same precision | Mean score, BF16 noise | 5 prompts | 10 prompts | 20 prompts | 50 prompts |
|---|---|---|---|---|---|---|
| FP16 | 0.985 | 0.562 | 100% | 100% | 100% | 100% |
| FP8 | 0.538 | 0.038 | 75% | 95% | 100% | 100% |
| INT8 weight-only | 0.465 | 0.436 | 2% | 2% | 4% | 5% |
| BF16, FP8 KV cache | 0.720 | 0.159 | 92% | 100% | 100% | 100% |

## RQ2: attribution accuracy on a held-out batch size

| Probe prompts per decision | 1 | 5 | 10 | 20 | 50 |
|---|---|---|---|---|---|
| Accuracy | 43.2% | 58.5% | 61.3% | 63.4% | 63.4% |

Confusion matrix at 50 prompts per decision, rows true and columns predicted:

| | BF16 | FP16 | FP8 | INT8 weight-only | BF16, FP8 KV cache |
|---|---|---|---|---|---|
| BF16 | 127 | 333 | 0 | 740 | 0 |
| FP16 | 1 | 898 | 0 | 1 | 0 |
| FP8 | 0 | 0 | 900 | 0 | 0 |
| INT8 weight-only | 663 | 17 | 0 | 220 | 0 |
| BF16, FP8 KV cache | 0 | 0 | 3 | 0 | 897 |
