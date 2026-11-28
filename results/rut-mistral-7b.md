# RUT and QuantPrint on mistral-7b

RUT: 300 prompts with 100 reference responses each. A BF16 target row is a false positive rate, and every other row is detection power.

## alpha = 5%

| Setup | Test | 5 prompts | 10 prompts | 20 prompts | 50 prompts | 100 prompts |
|---|---|---|---|---|---|---|
| BF16 | RUT | 4% | 6% | 5% | 3% | 2% |
| FP16 | RUT | 7% | 7% | 6% | 4% | 3% |
| FP16 | QuantPrint direction | 100% | 100% | 100% | 100% | 100% |
| FP8 | RUT | 6% | 8% | 8% | 16% | 24% |
| FP8 | QuantPrint direction | 90% | 99% | 100% | 100% | 100% |
| INT8 weight-only | RUT | 4% | 3% | 4% | 4% | 4% |
| INT8 weight-only | QuantPrint direction | 10% | 10% | 10% | 22% | 25% |
| BF16, FP8 KV cache | RUT | 6% | 7% | 7% | 9% | 14% |
| BF16, FP8 KV cache | QuantPrint direction | 98% | 100% | 100% | 100% | 100% |

## alpha = 1%

| Setup | Test | 5 prompts | 10 prompts | 20 prompts | 50 prompts | 100 prompts |
|---|---|---|---|---|---|---|
| BF16 | RUT | 1% | 1% | 0% | 1% | 0% |
| FP16 | RUT | 1% | 2% | 1% | 0% | 0% |
| FP16 | QuantPrint direction | 100% | 100% | 100% | 100% | 100% |
| FP8 | RUT | 1% | 1% | 2% | 6% | 5% |
| FP8 | QuantPrint direction | 78% | 96% | 100% | 100% | 100% |
| INT8 weight-only | RUT | 1% | 0% | 1% | 0% | 0% |
| INT8 weight-only | QuantPrint direction | 4% | 2% | 3% | 6% | 11% |
| BF16, FP8 KV cache | RUT | 2% | 2% | 2% | 3% | 2% |
| BF16, FP8 KV cache | QuantPrint direction | 94% | 100% | 100% | 100% | 100% |
