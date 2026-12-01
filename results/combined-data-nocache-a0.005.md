# Combined rule on data-nocache

alpha 0% overall: magnitude 0.25%, direction 0.050% for each of 5 fingerprints (FP16, FP8, INT8 GPTQ, INT4 GPTQ, INT4 AWQ). Thresholds from 4 BF16 runs at batch 8 and 64; the honest row holds out one run at a time.

| Setup | rule | 5 prompts | 10 prompts | 20 prompts | 50 prompts |
|---|---|---|---|---|---|
| BF16, held out (false positives) | combined | 1.2% | 1.2% | 0.5% | 1.1% |
| BF16, held out (false positives) | direction part | 0.6% | 1.1% | 0.6% | 0.8% |
| BF16, held out (false positives) | magnitude part | 0.2% | 0.2% | 0.1% | 0.6% |
| FP16 | combined | 100.0% | 100.0% | 100.0% | 100.0% |
| FP16 | direction part | 100.0% | 100.0% | 100.0% | 100.0% |
| FP16 | magnitude part | 0.2% | 0.0% | 0.0% | 0.0% |
| FP8 | combined | 99.3% | 100.0% | 100.0% | 100.0% |
| FP8 | direction part | 20.8% | 36.8% | 89.7% | 100.0% |
| FP8 | magnitude part | 98.5% | 100.0% | 100.0% | 100.0% |
| INT8 GPTQ | combined | 100.0% | 100.0% | 100.0% | 100.0% |
| INT8 GPTQ | direction part | 100.0% | 100.0% | 100.0% | 100.0% |
| INT8 GPTQ | magnitude part | 0.3% | 4.2% | 2.8% | 45.3% |
| INT4 GPTQ | combined | 100.0% | 100.0% | 100.0% | 100.0% |
| INT4 GPTQ | direction part | 100.0% | 100.0% | 100.0% | 100.0% |
| INT4 GPTQ | magnitude part | 99.8% | 100.0% | 100.0% | 100.0% |
| INT4 AWQ | combined | 100.0% | 100.0% | 100.0% | 100.0% |
| INT4 AWQ | direction part | 100.0% | 100.0% | 100.0% | 100.0% |
| INT4 AWQ | magnitude part | 99.7% | 100.0% | 100.0% | 100.0% |