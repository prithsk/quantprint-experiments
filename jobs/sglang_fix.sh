#!/usr/bin/env bash
# Reruns the two SGLang steps of jobs/lean.sh, which failed on the first H200 pod: SGLang tried to start DeepGEMM, and
# DeepGEMM needs NVCC 12.9 or newer, which the RunPod image does not have. DeepGEMM serves block-scaled FP8 checkpoints,
# and these runs use BF16, FP16, GPTQ, AWQ and online FP8, so SGLang should pick other kernels for each of them. Each
# server log records the kernels it chose. About 1.5 hours on one H100 or H200.
#   1. Llama 3.1 8B BF16 under SGLang, scored against the L40S fingerprints (transfer to a second engine)
#   2. jobs/sglang.sh: Qwen 7B under SGLang in each precision, with FP8 on this GPU
#   bash run_gpu.sh jobs/sglang_fix.sh
set -e
export SGLANG_ENABLE_JIT_DEEPGEMM=0
NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
case "$NAME" in
  *H100*) TAG=h100;; *H200*) TAG=h200;;
  *) echo "STOP: this job needs an H100 or H200 for FP8; this pod has $NAME"; exit 1;;
esac
python upload_results.py --check || { echo "STOP: fix the token, then start again. No GPU work was done."; exit 1; }
mkdir -p logs results
save() { tar czf /workspace/logs.tar.gz -C "$(pwd)" logs 2>/dev/null; python upload_results.py || true; }
step() { echo; echo "=================== $* ==================="; if "$@"; then echo "OK: $*"; else echo "FAILED: $* (continuing)"; fi; save; }

llama_sglang() {
  [ -x ~/venv-sglang/bin/python ] || uv venv -q --seed ~/venv-sglang
  echo "Installing SGLang, about 5 minutes the first time..."
  uv pip install -q --python ~/venv-sglang/bin/python "sglang[all]" datasets numpy scikit-learn
  SG=~/venv-sglang/bin/python; D=data-llama3.1-8b-sglang; mkdir -p $D
  MODEL=$(python -c "import families; print(families.configs('llama3.1-8b')['bf16']['model'])")
  $SG -m sglang.launch_server --model-path $MODEL --dtype bfloat16 --port 30000 --disable-radix-cache --mem-fraction-static 0.8 > logs/sglang-llama.log 2>&1 & PID=$!
  for i in $(seq 1 180); do curl -sf http://127.0.0.1:30000/health >/dev/null && break; sleep 5; done
  curl -sf http://127.0.0.1:30000/health >/dev/null || { echo "SGLang did not start; its log ends:"; tail -15 logs/sglang-llama.log; kill $PID 2>/dev/null; return 1; }
  rm -f $D/bf16.jsonl
  $SG sglang_collect.py --family llama3.1-8b --config bf16 --out $D --batches 1,64 --repeats 2 --probes 120 || true
  kill $PID; wait $PID 2>/dev/null || true; sleep 5
  [ -s $D/bf16.jsonl ] || return 1
  python other_setup.py --ref data-llama3.1-8b-l40s --other $D | tee results/transfer-$D.txt
  tar czf /workspace/results-review-llama-sglang.tar.gz $D results/*$D* logs/sglang-llama.log && echo "Saved /workspace/results-review-llama-sglang.tar.gz"
}

step llama_sglang
rm -rf ~/.cache/huggingface/hub/models--* 2>/dev/null || true
step env OUT=data-sglang-$TAG bash jobs/sglang.sh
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
