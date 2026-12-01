# Combined rule on data-qwen2.5-14b-l40s

alpha 1% overall: magnitude 0.50%, direction 0.083% for each of 6 fingerprints (FP16, FP8, INT8 GPTQ, INT4 GPTQ, INT4 AWQ, BF16, FP8 KV cache). Thresholds from 6 BF16 runs at batch 8 and 64; the honest row holds out one run at a time.

| Setup | rule | 5 prompts | 10 prompts | 20 prompts | 50 prompts |
|---|---|---|---|---|---|
| BF16, held out (false positives) | combined | 1.6% | 1.9% | 2.5% | 0.4% |
| BF16, held out (false positives) | direction part | 1.1% | 1.4% | 0.9% | 0.3% |
| BF16, held out (false positives) | magnitude part | 0.4% | 0.6% | 0.2% | 0.0% |
| FP16 | combined | 100.0% | 100.0% | 100.0% | 100.0% |
| FP16 | direction part | 99.9% | 100.0% | 100.0% | 100.0% |
| FP16 | magnitude part | 0.0% | 0.0% | 0.0% | 0.0% |
| FP8 | combined | 99.9% | 100.0% | 100.0% | 100.0% |
| FP8 | direction part | 31.7% | 73.1% | 95.1% | 100.0% |
| FP8 | magnitude part | 100.0% | 100.0% | 100.0% | 100.0% |
| INT8 GPTQ | combined | 100.0% | 100.0% | 100.0% | 100.0% |
| INT8 GPTQ | direction part | 100.0% | 100.0% | 100.0% | 100.0% |
| INT8 GPTQ | magnitude part | 1.8% | 4.8% | 10.9% | 0.0% |
| INT4 GPTQ | combined | 100.0% | 100.0% | 100.0% | 100.0% |
| INT4 GPTQ | direction part | 100.0% | 100.0% | 100.0% | 100.0% |
| INT4 GPTQ | magnitude part | 99.3% | 100.0% | 100.0% | 100.0% |
| INT4 AWQ | combined | 100.0% | 100.0% | 100.0% | 100.0% |
| INT4 AWQ | direction part | 100.0% | 100.0% | 100.0% | 100.0% |
| INT4 AWQ | magnitude part | 100.0% | 100.0% | 100.0% | 100.0% |
| BF16, FP8 KV cache | combined | 99.7% | 100.0% | 100.0% | 100.0% |
| BF16, FP8 KV cache | direction part | 95.2% | 100.0% | 100.0% | 100.0% |
| BF16, FP8 KV cache | magnitude part | 95.0% | 99.8% | 100.0% | 100.0% |
