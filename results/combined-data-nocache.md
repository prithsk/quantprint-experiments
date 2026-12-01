# Combined rule on data-nocache

alpha 1% overall: magnitude 0.50%, direction 0.100% for each of 5 fingerprints (FP16, FP8, INT8 GPTQ, INT4 GPTQ, INT4 AWQ). Thresholds from 4 BF16 runs at batch 8 and 64; the honest row holds out one run at a time.

| Setup | rule | 5 prompts | 10 prompts | 20 prompts | 50 prompts |
|---|---|---|---|---|---|
| BF16, held out (false positives) | combined | 1.4% | 1.5% | 1.6% | 1.4% |
| BF16, held out (false positives) | direction part | 0.8% | 1.4% | 1.1% | 0.8% |
| BF16, held out (false positives) | magnitude part | 0.6% | 0.2% | 0.1% | 0.7% |
| FP16 | combined | 100.0% | 100.0% | 100.0% | 100.0% |
| FP16 | direction part | 100.0% | 100.0% | 100.0% | 100.0% |
| FP16 | magnitude part | 0.2% | 0.0% | 0.0% | 0.0% |
| FP8 | combined | 100.0% | 100.0% | 100.0% | 100.0% |
| FP8 | direction part | 22.5% | 44.7% | 90.2% | 100.0% |
| FP8 | magnitude part | 100.0% | 100.0% | 100.0% | 100.0% |
| INT8 GPTQ | combined | 100.0% | 100.0% | 100.0% | 100.0% |
| INT8 GPTQ | direction part | 100.0% | 100.0% | 100.0% | 100.0% |
| INT8 GPTQ | magnitude part | 2.8% | 5.5% | 7.8% | 51.3% |
| INT4 GPTQ | combined | 100.0% | 100.0% | 100.0% | 100.0% |
| INT4 GPTQ | direction part | 100.0% | 100.0% | 100.0% | 100.0% |
| INT4 GPTQ | magnitude part | 99.8% | 100.0% | 100.0% | 100.0% |
| INT4 AWQ | combined | 100.0% | 100.0% | 100.0% | 100.0% |
| INT4 AWQ | direction part | 100.0% | 100.0% | 100.0% | 100.0% |
| INT4 AWQ | magnitude part | 99.8% | 100.0% | 100.0% | 100.0% |
