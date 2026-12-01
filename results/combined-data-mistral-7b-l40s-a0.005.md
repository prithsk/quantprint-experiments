# Combined rule on data-mistral-7b-l40s

alpha 0% overall: magnitude 0.25%, direction 0.062% for each of 4 fingerprints (FP16, FP8, INT8 weight-only, BF16, FP8 KV cache). Thresholds from 6 BF16 runs at batch 8 and 64; the honest row holds out one run at a time.

| Setup | rule | 5 prompts | 10 prompts | 20 prompts | 50 prompts |
|---|---|---|---|---|---|
| BF16, held out (false positives) | combined | 0.7% | 0.8% | 0.5% | 0.6% |
| BF16, held out (false positives) | direction part | 0.7% | 0.6% | 0.2% | 0.2% |
| BF16, held out (false positives) | magnitude part | 0.2% | 0.4% | 0.3% | 0.6% |
| FP16 | combined | 100.0% | 100.0% | 100.0% | 100.0% |
| FP16 | direction part | 100.0% | 100.0% | 100.0% | 100.0% |
| FP16 | magnitude part | 0.0% | 0.3% | 0.0% | 2.3% |
| FP8 | combined | 100.0% | 100.0% | 100.0% | 100.0% |
| FP8 | direction part | 45.3% | 87.6% | 99.8% | 100.0% |
| FP8 | magnitude part | 100.0% | 100.0% | 100.0% | 100.0% |
| INT8 weight-only | combined | 1.2% | 0.8% | 0.0% | 0.2% |
| INT8 weight-only | direction part | 0.3% | 0.3% | 0.9% | 0.1% |
| INT8 weight-only | magnitude part | 0.3% | 0.4% | 0.1% | 0.0% |
| BF16, FP8 KV cache | combined | 99.7% | 100.0% | 100.0% | 100.0% |
| BF16, FP8 KV cache | direction part | 80.6% | 100.0% | 100.0% | 100.0% |
| BF16, FP8 KV cache | magnitude part | 99.4% | 100.0% | 100.0% | 100.0% |