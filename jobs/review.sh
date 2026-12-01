#!/usr/bin/env bash
# Experiments that answer the main reviewer questions, on one GPU with 40 GB or more (best an A100, since the Llama
# fingerprints come from an L40S and a different GPU makes the transfer test meaningful). About 1.5 hours.
#   1. Llama 3.1 8B BF16 on this GPU with vLLM, scored against the L40S fingerprints (transfer for the audited model)
#   2. Llama 3.1 8B BF16 under SGLang, scored the same way (transfer to a second engine)
#   3. Qwen2.5-7B with sampled decoding at temperature 0.7 and a fixed seed per prompt (QuantPrint beyond greedy)
#   4. Samples for the model equality test of Gao et al., Qwen2.5-7B at temperature 1 (a second baseline)
#   bash run_gpu.sh jobs/review.sh
set -e
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
[ "$MEM" -ge 40000 ] || { echo "STOP: $GPU has less than 40 GB"; exit 1; }
TAG=$(echo "$GPU" | grep -oE "A100|H100|H200|L40S|L40|A6000|6000 Ada|PRO 6000" | head -1 | tr -d ' ' | tr 'A-Z' 'a-z'); TAG=${TAG:-gpu}
FP8=$(python -c "import torch; print(1 if torch.cuda.get_device_capability() >= (8, 9) else 0)")
echo "GPU $GPU (tag $TAG, native FP8: $FP8)"
[ "$TAG" = l40s ] && echo "NOTE: the Llama fingerprints come from an L40S, so step 1 tests a second run, not a second GPU."
[ -L ~/.cache/huggingface ] || { [ -d /workspace/.cache/huggingface ] && { rm -rf ~/.cache/huggingface; mkdir -p ~/.cache; ln -s /workspace/.cache/huggingface ~/.cache/huggingface; }; } || true
python upload_results.py --check || { echo "STOP: fix the token, then start again. No GPU work was done."; exit 1; }
mkdir -p logs results
clean() { rm -rf ~/.cache/huggingface/hub/models--* 2>/dev/null; echo "cleared model cache"; }
save() { tar czf /workspace/logs.tar.gz -C "$(pwd)" logs 2>/dev/null; python upload_results.py || true; }
step() { echo; echo "=================== $* ==================="; if "$@"; then echo "OK: $*"; else echo "FAILED: $* (continuing)"; fi; save; }

llama_vllm() {
  D=data-llama3.1-8b-$TAG; mkdir -p $D
  [ -f $D/bf16.done ] || { rm -f $D/bf16.jsonl; python collect.py --family llama3.1-8b --config bf16 --batches 1,8,64 --repeats 2 --probes 120 --out $D 2>&1 | grep -E "probes in|wrote|rror"; [ -s $D/bf16.jsonl ] && touch $D/bf16.done; }
  python other_setup.py --ref data-llama3.1-8b-l40s --other $D | tee results/transfer-$D.txt
  tar czf /workspace/results-review-llama-$TAG.tar.gz $D results/*$D* && echo "Saved /workspace/results-review-llama-$TAG.tar.gz"
}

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

qwen_sampled() {
  D=data-qwen2.5-7b-t07-$TAG; mkdir -p $D
  CFGS="bf16 fp16 int8-gptq int4-gptq int4-awq"; [ "$FP8" = 1 ] && CFGS="$CFGS fp8"
  for c in $CFGS; do
    [ -f $D/$c.done ] && continue; rm -f $D/$c.jsonl
    B=1,64; [ $c = bf16 ] && B=1,8,64
    python collect.py --family qwen2.5-7b --config $c --batches $B --repeats 2 --probes 120 --temperature 0.7 --out $D 2>&1 | grep -E "probes in|wrote|rror" || true
    [ -s $D/$c.jsonl ] && touch $D/$c.done
  done
  python analyze.py --data $D > results/report-$D.md 2>&1; sed -n '/## Direction detector/,/## RQ2/p' results/report-$D.md
  python magnitude_thresholds.py --data $D > results/magnitude-$D.txt 2>&1 || true
  python combined.py --data $D || true
  tar czf /workspace/results-review-sampled-$TAG.tar.gz $D results/*$D* && echo "Saved /workspace/results-review-sampled-$TAG.tar.gz"
}

gao() {
  D=data-gao-qwen2.5-7b; mkdir -p $D
  python gao_sample.py --config bf16 --set reference --m 60 --out $D
  python gao_sample.py --config bf16 --set honest --m 30 --out $D
  T="fp16 int8-gptq int4-gptq int4-awq"; [ "$FP8" = 1 ] && T="$T fp8"
  for c in $T; do python gao_sample.py --config $c --set target --m 30 --out $D || echo "SKIP: $c"; done
  python gao_test.py --data $D
  tar czf /workspace/results-review-gao.tar.gz $D results/gao-$D.* && echo "Saved /workspace/results-review-gao.tar.gz"
}

step llama_vllm
step llama_sglang
clean
step qwen_sampled
step gao
clean
echo; echo "Results in /workspace:"; ls -la /workspace/results-review-*.tar.gz 2>/dev/null
save
if python upload_results.py; then
  echo "All results uploaded."
  if [ "${AUTO_TERMINATE:-1}" = 1 ] && [ -n "$RUNPOD_POD_ID" ] && command -v runpodctl >/dev/null; then
    echo "Terminating this pod in 2 minutes so it stops billing. To cancel, run: touch /workspace/KEEP_POD"
    sleep 120; [ -f /workspace/KEEP_POD ] || runpodctl remove pod "$RUNPOD_POD_ID"
  fi
else
  echo "SOME UPLOADS FAILED: the pod stays on. Download /workspace/results-review-*.tar.gz from Jupyter, then terminate the pod."
fi
