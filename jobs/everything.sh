#!/usr/bin/env bash
# Every remaining experiment in one pod with two 80 GB GPUs, best 2x H100 SXM. About 7 to 8 hours.
#   1. jobs/review.sh: Llama transfer to this GPU and to SGLang, sampled decoding, the Gao et al. baseline
#   2. jobs/trtllm.sh: TensorRT-LLM as a third engine
#   3. jobs/sglang.sh on this H100: Qwen 7B under SGLang with FP8, which the first SGLang run could not load
#   4. jobs/family.sh llama3.1-70b: the 70B model in BF16, FP16, FP8, INT8 W8A16, INT8 W8A8, INT4 and an FP8 KV cache
# Needs a volume of 300 GB or more, since the 70B BF16 weights alone take about 140 GB.
#   bash run_gpu.sh jobs/everything.sh
set -e
N=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
FREE=$(df -BG --output=avail /workspace 2>/dev/null | tail -1 | tr -dc 0-9)
[ "$N" -ge 2 ] && [ "$MEM" -ge 79000 ] || { echo "STOP: the 70B model needs two 80 GB GPUs; this pod has $N GPU(s) with $MEM MB"; exit 1; }
[ "${FREE:-0}" -ge 280 ] || echo "WARNING: /workspace has ${FREE}G free; the 70B step needs about 300G"
python upload_results.py --check || { echo "STOP: fix the token, then start again. No GPU work was done."; exit 1; }
save() { tar czf /workspace/logs.tar.gz -C "$(pwd)" logs 2>/dev/null; python upload_results.py || true; }
step() { echo; echo "=================== $* ==================="; if "$@"; then echo "OK: $*"; else echo "FAILED: $* (continuing)"; fi; save; }
step env AUTO_TERMINATE=0 bash jobs/review.sh
step bash jobs/trtllm.sh
step env OUT=data-sglang-h100 bash jobs/sglang.sh
rm -rf ~/.cache/huggingface/hub/models--* 2>/dev/null || true
step env GPU_MEM=0.92 bash jobs/family.sh llama3.1-70b
rm -rf ~/.cache/huggingface/hub/models--* 2>/dev/null || true
echo; echo "Results in /workspace:"; ls -la /workspace/results-*.tar.gz 2>/dev/null
save
if python upload_results.py; then
  echo "All results uploaded."
  if [ "${AUTO_TERMINATE:-1}" = 1 ] && [ -n "$RUNPOD_POD_ID" ] && command -v runpodctl >/dev/null; then
    echo "Terminating this pod in 2 minutes so it stops billing. To cancel, run: touch /workspace/KEEP_POD"
    sleep 120; [ -f /workspace/KEEP_POD ] || runpodctl remove pod "$RUNPOD_POD_ID"
  fi
else
  echo "SOME UPLOADS FAILED: the pod stays on. Download /workspace/results-*.tar.gz from Jupyter, then terminate the pod."
fi
