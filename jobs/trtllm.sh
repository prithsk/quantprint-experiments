#!/usr/bin/env bash
# QuantPrint on a third engine, TensorRT-LLM: BF16 and FP16 for Qwen2.5-7B and Llama 3.1 8B, scored against the vLLM
# fingerprints. TensorRT-LLM gets its own Python environment, so it never fights vLLM over package versions.
set -e
mkdir -p logs results
[ -x ~/venv-trt/bin/python ] || uv venv -q --seed --python 3.12 ~/venv-trt
echo "Installing TensorRT-LLM, about 10 minutes the first time..."
uv pip install -q --python ~/venv-trt/bin/python --extra-index-url https://pypi.nvidia.com tensorrt_llm datasets numpy
TRT=~/venv-trt/bin/python
$TRT -c "import tensorrt_llm; print('TensorRT-LLM', tensorrt_llm.__version__)" || {
  echo "STOP: TensorRT-LLM did not install in this pod. Start a pod from the NGC image nvcr.io/nvidia/tensorrt-llm/release"
  echo "and run: pip install datasets huggingface_hub scikit-learn && bash jobs/trtllm.sh"; exit 1; }
run() {  # family, ref folder
  F=$1; REF=$2; D=data-trtllm-$F; mkdir -p $D
  for c in bf16 fp16; do
    [ -f $D/$c.done ] && continue
    B=1,64; [ $c = bf16 ] && B=1,8,64
    $TRT trtllm_collect.py --family $F --config $c --batches $B --repeats 2 --probes 120 --out $D 2>&1 | grep -E "probes in|wrote|rror|Paste|STOP" || true
    [ -s $D/$c.jsonl ] && touch $D/$c.done
  done
  [ -s $D/bf16.jsonl ] || { echo "SKIP: no TensorRT-LLM data for $F"; return 0; }
  python other_setup.py --ref $REF --other $D | tee results/transfer-$D.txt
  tar czf /workspace/results-trtllm-$F.tar.gz $D results/*$D* && echo "Saved /workspace/results-trtllm-$F.tar.gz"
}
run qwen2.5-7b data-nocache
run llama3.1-8b data-llama3.1-8b-l40s
