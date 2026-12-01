# Combined rule on data-llama3.1-8b-l40s

alpha 0% overall: magnitude 0.25%, direction 0.050% for each of 5 fingerprints (FP16, FP8, INT8 W8A16, INT4 AWQ, BF16, FP8 KV cache). Thresholds from 6 BF16 runs at batch 8 and 64; the honest row holds out one run at a time.

| Setup | rule | 5 prompts | 10 prompts | 20 prompts | 50 prompts |
|---|---|---|---|---|---|
| BF16, held out (false positives) | combined | 0.7% | 1.1% | 0.8% | 0.1% |
| BF16, held out (false positives) | direction part | 0.5% | 0.4% | 0.4% | 0.1% |
| BF16, held out (false positives) | magnitude part | 0.2% | 0.4% | 0.2% | 0.0% |
| FP16 | combined | 100.0% | 100.0% | 100.0% | 100.0% |
| FP16 | direction part | 100.0% | 100.0% | 100.0% | 100.0% |
| FP16 | magnitude part | 0.0% | 0.0% | 0.0% | 0.0% |
| FP8 | combined | 99.7% | 100.0% | 100.0% | 100.0% |
| FP8 | direction part | 4.7% | 27.0% | 67.4% | 100.0% |
| FP8 | magnitude part | 99.9% | 100.0% | 100.0% | 100.0% |
| INT8 W8A16 | combined | 100.0% | 100.0% | 100.0% | 100.0% |
| INT8 W8A16 | direction part | 100.0% | 100.0% | 100.0% | 100.0% |
| INT8 W8A16 | magnitude part | 88.9% | 99.8% | 100.0% | 100.0% |
| INT4 AWQ | combined | 100.0% | 100.0% | 100.0% | 100.0% |
| INT4 AWQ | direction part | 100.0% | 100.0% | 100.0% | 100.0% |
| INT4 AWQ | magnitude part | 100.0% | 100.0% | 100.0% | 100.0% |
| BF16, FP8 KV cache | combined | 94.2% | 100.0% | 100.0% | 100.0% |
| BF16, FP8 KV cache | direction part | 63.2% | 92.8% | 100.0% | 100.0% |
| BF16, FP8 KV cache | magnitude part | 85.9% | 99.9% | 100.0% | 100.0% |