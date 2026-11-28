#!/usr/bin/env bash
# Every GPU experiment, one after another, on one 80 GB H100 or A100. About 5 hours. A failed step is logged and the
# rest still run. Model files are deleted between families so the disk never fills.
#   bash run_gpu.sh jobs/all.sh
# Muse Glimmer serves as both the second model family and the larger model. To add more families at the end, set
# EXTRA_FAMILIES first, for example: export EXTRA_FAMILIES="llama3.1-8b qwen2.5-32b"
python upload_results.py --check || { echo "STOP: fix the token, then start again. No GPU work was done."; exit 1; }
clean() { rm -rf ~/.cache/huggingface/hub/models--* 2>/dev/null; echo "cleared model cache"; }
save() { tar czf /workspace/logs.tar.gz -C "$(pwd)" logs 2>/dev/null; python upload_results.py || true; }
step() { echo; echo "=================== $* ==================="; if bash "$@"; then echo "OK: $*"; else echo "FAILED: $* (continuing)"; fi; save; }
step jobs/h100_quant.sh
step jobs/rut.sh qwen2.5-7b;          clean
step jobs/family.sh muse-glimmer-30b;  clean
step jobs/family.sh mistral-7b
step jobs/rut.sh mistral-7b;          clean
step jobs/sglang.sh;                  clean
for f in ${EXTRA_FAMILIES:-}; do step jobs/family.sh $f; clean; done
echo; echo "Results in /workspace:"; ls -la /workspace/results-*.tar.gz 2>/dev/null
save
if python upload_results.py; then
  echo "All results uploaded."
  if [ "${AUTO_TERMINATE:-1}" = 1 ] && [ -n "$RUNPOD_POD_ID" ] && command -v runpodctl >/dev/null; then
    echo "Terminating this pod in 2 minutes so it stops billing. Press Ctrl+C in this log view to keep watching; to cancel, run: touch /workspace/KEEP_POD"
    sleep 120; [ -f /workspace/KEEP_POD ] || runpodctl remove pod "$RUNPOD_POD_ID"
  fi
else
  echo "SOME UPLOADS FAILED: the pod stays on. Download /workspace/results-*.tar.gz from Jupyter, then terminate the pod."
fi
