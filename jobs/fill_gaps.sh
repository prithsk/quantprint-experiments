#!/usr/bin/env bash
# Collect the INT4 setups the L40S run missed: Qwen2.5-14B INT4 GPTQ and AWQ, Llama 3.1 8B INT4 W4A16 and Mistral 7B
# INT4 W4A16. Finished setups from GitHub are skipped. About 1.5 hours. Use an L40S again so the data joins the same folders.
#   bash run_gpu.sh jobs/fill_gaps.sh
set -e
python upload_results.py --check || { echo "STOP: fix the token, then start again. No GPU work was done."; exit 1; }
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "$GPU" | grep -q "L40S" || echo "NOTE: $GPU is not an L40S, so each family also recollects BF16 and its other setups in a new folder (longer run)."
TAG=$(echo "$GPU" | grep -oE "H100|H200|B200|L40S|L40|4090|5090|L4|6000 Ada|PRO 6000" | head -1 | tr -d ' ' | tr 'A-Z' 'a-z')
[ -n "$TAG" ] || { echo "STOP: $GPU has no native FP8"; exit 1; }
export DATA_SUFFIX=-$TAG
[ -L ~/.cache/huggingface ] || { [ -d /workspace/.cache/huggingface ] && { rm -rf ~/.cache/huggingface; mkdir -p ~/.cache; ln -s /workspace/.cache/huggingface ~/.cache/huggingface; }; } || true
for d in data-*$DATA_SUFFIX; do [ -d "$d" ] && for j in $d/*.jsonl; do [ -s "$j" ] && touch "${j%.jsonl}.done"; done; done
clean() { rm -rf ~/.cache/huggingface/hub/models--* 2>/dev/null; echo "cleared model cache"; }
save() { tar czf /workspace/logs.tar.gz -C "$(pwd)" logs 2>/dev/null; python upload_results.py || true; }
step() { echo; echo "=================== $* ==================="; if bash "$@"; then echo "OK: $*"; else echo "FAILED: $* (continuing)"; fi; save; }
for F in qwen2.5-14b llama3.1-8b mistral-7b; do step jobs/family.sh $F; clean; done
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
