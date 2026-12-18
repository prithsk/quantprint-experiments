#!/usr/bin/env bash
# The experiments that answer the main reviewer questions, on one H100 80 GB. About 2.5 to 3 hours.
#   1. jobs/review.sh: Llama transfer to this GPU and to SGLang, sampled decoding, the Gao et al. baseline
#   2. jobs/sglang.sh on this H100: Qwen 7B under SGLang with FP8, which the first SGLang run could not load
# It skips TensorRT-LLM and the 70B model, which need a second GPU and most of the cost of jobs/everything.sh.
# Needs a volume of 150 GB or more.
#   bash run_gpu.sh jobs/lean.sh
set -e
NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
case "$NAME" in
  *H100*|*H200*) ;;
  *) echo "STOP: this job needs an H100 or H200 for FP8; this pod has $NAME"; exit 1;;
esac
FREE=$(df -BG --output=avail /workspace 2>/dev/null | tail -1 | tr -dc 0-9)
[ "${FREE:-0}" -ge 120 ] || echo "WARNING: /workspace has ${FREE}G free; this job needs about 150G"
python upload_results.py --check || { echo "STOP: fix the token, then start again. No GPU work was done."; exit 1; }
save() { tar czf /workspace/logs.tar.gz -C "$(pwd)" logs 2>/dev/null; python upload_results.py || true; }
step() { echo; echo "=================== $* ==================="; if "$@"; then echo "OK: $*"; else echo "FAILED: $* (continuing)"; fi; save; }
step env AUTO_TERMINATE=0 bash jobs/review.sh
rm -rf ~/.cache/huggingface/hub/models--* 2>/dev/null || true
step env OUT=data-sglang-h100 bash jobs/sglang.sh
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
