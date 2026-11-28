# QuantPrint results: 33 runs, 120 probe prompts

## RQ1: shift from each precision against the noise floor

| Comparison | Mean abs shift, nats | AUC against noise |
|---|---|---|
| Same precision, repeat at batch 1 | 0.00000 | --- |
| Same precision, batch 1 vs 8 | 0.01028 | --- |
| Same precision, batch 1 vs 64 | 0.00988 | --- |
| BF16 vs FP16 (control) | 0.00980 | 0.608 |
| BF16 vs FP8 | 0.03194 | 0.942 |
| BF16 vs INT8 GPTQ | 0.01136 | 0.709 |
| BF16 vs BF16, FP8 KV cache | 0.02823 | 0.925 |

## Systematic or random: agreement of per-token shifts across two runs at different batch sizes, the fair test

| Precision | Runs compared | Same sign | Correlation | Tokens compared |
|---|---|---|---|---|
| bf16 (noise) | batch 1 rep 2 vs batch 64 rep 0 | no shift | no shift | 0 |
| FP16 | batch 1 rep 2 vs batch 64 rep 0 | 96.9% | 0.988 | 4,254 |
| FP8 | batch 1 rep 2 vs batch 64 rep 0 | 66.9% | 0.524 | 2,421 |
| INT8 GPTQ | batch 1 rep 2 vs batch 64 rep 0 | 97.3% | 0.991 | 4,302 |
| BF16, FP8 KV cache | batch 1 rep 2 vs batch 64 rep 0 | 84.4% | 0.831 | 2,437 |

## Systematic or random: agreement of per-token shifts across two runs at the same batch size

| Precision | Runs compared | Same sign | Correlation | Tokens compared |
|---|---|---|---|---|
| bf16 (noise) | batch 64 rep 0 vs batch 64 rep 1 | 74.0% | 0.582 | 3,786 |
| FP16 | batch 64 rep 0 vs batch 64 rep 1 | 96.2% | 0.988 | 4,319 |
| FP8 | batch 64 rep 0 vs batch 64 rep 1 | 89.2% | 0.854 | 2,827 |
| INT8 GPTQ | batch 64 rep 0 vs batch 64 rep 1 | 97.5% | 0.992 | 4,319 |
| BF16, FP8 KV cache | batch 64 rep 0 vs batch 64 rep 1 | 88.1% | 0.874 | 2,800 |

## Detection power at a 1% false positive rate, by number of probe prompts

| Precision | 5 prompts | 10 prompts | 20 prompts | 50 prompts | 100 prompts | 200 prompts |
|---|---|---|---|---|---|---|
| FP16 | 1% | 0% | 7% | 20% | 49% | 95% |
| FP8 | 99% | 100% | 100% | 100% | 100% | 100% |
| INT8 GPTQ | 10% | 25% | 67% | 99% | 100% | 100% |
| BF16, FP8 KV cache | 98% | 100% | 100% | 100% | 100% | 100% |

## Direction detector: correlation with each precision's fingerprint, power at 1% false positives

| Precision | Mean score, same precision | Mean score, BF16 noise | 5 prompts | 10 prompts | 20 prompts | 50 prompts |
|---|---|---|---|---|---|---|
| FP16 | 0.980 | 0.595 | 100% | 100% | 100% | 100% |
| FP8 | 0.490 | 0.112 | 51% | 84% | 99% | 100% |
| INT8 GPTQ | 0.989 | 0.502 | 100% | 100% | 100% | 100% |
| BF16, FP8 KV cache | 0.837 | 0.185 | 99% | 100% | 100% | 100% |

## RQ2: attribution accuracy on a held-out batch size

| Probe prompts per decision | 1 | 5 | 10 | 20 | 50 |
|---|---|---|---|---|---|
| Accuracy | 46.4% | 67.0% | 75.7% | 82.4% | 87.4% |

Confusion matrix at 50 prompts per decision, rows true and columns predicted:

| | BF16 | FP16 | FP8 | INT8 GPTQ | BF16, FP8 KV cache |
|---|---|---|---|---|---|
| BF16 | 749 | 377 | 0 | 74 | 0 |
| FP16 | 16 | 873 | 0 | 11 | 0 |
| FP8 | 0 | 0 | 871 | 0 | 29 |
| INT8 GPTQ | 9 | 17 | 0 | 874 | 0 |
| BF16, FP8 KV cache | 0 | 0 | 71 | 0 | 829 |
