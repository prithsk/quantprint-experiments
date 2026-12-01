"""Model families and their serving setups. Each setup is one vLLM configuration of the same model.
  bf16 is always the reference, and fp16 is a control that changes arithmetic without quantizing.
  vLLM 0.33 dropped bitsandbytes, so Muse and Mistral use vLLM's own INT8 weight-only mode and INT4 GPTQ checkpoints
  that quantize.py builds locally with llm-compressor into ckpt/. Those setups compute in BF16.
  kv-fp8 keeps BF16 weights and stores the attention cache in FP8, a common provider optimization.
Run check_models.py on the GPU machine first: it confirms every repository exists and that your token can reach it.
"""
FAMILIES = {
    "qwen2.5-7b": {
        "bf16":      dict(model="Qwen/Qwen2.5-7B-Instruct", quantization=None, dtype="bfloat16"),
        "fp16":      dict(model="Qwen/Qwen2.5-7B-Instruct", quantization=None, dtype="float16"),
        "fp8":       dict(model="Qwen/Qwen2.5-7B-Instruct", quantization="fp8", dtype="bfloat16"),
        "int8-gptq": dict(model="Qwen/Qwen2.5-7B-Instruct-GPTQ-Int8", quantization=None, dtype="float16"),
        "int4-gptq": dict(model="Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4", quantization=None, dtype="float16"),
        "int4-awq":  dict(model="Qwen/Qwen2.5-7B-Instruct-AWQ", quantization=None, dtype="float16"),
    },
    # Meta's checkpoint is gated: accept the license on Hugging Face and set HF_TOKEN.
    "llama3.1-8b": {
        "bf16":       dict(model="meta-llama/Meta-Llama-3.1-8B-Instruct", quantization=None, dtype="bfloat16"),
        "fp16":       dict(model="meta-llama/Meta-Llama-3.1-8B-Instruct", quantization=None, dtype="float16"),
        "fp8":        dict(model="meta-llama/Meta-Llama-3.1-8B-Instruct", quantization="fp8", dtype="bfloat16"),
        "int8-w8a16": dict(model="RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w8a16", quantization=None, dtype="float16"),
        "int4-w4a16": dict(model="RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w4a16", quantization=None, dtype="float16"),
        "int4-awq":   dict(model="hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4", quantization=None, dtype="float16"),
        "int8-wo":    dict(model="meta-llama/Meta-Llama-3.1-8B-Instruct", quantization="int8_per_channel_weight_only", dtype="bfloat16"),
        "kv-fp8":     dict(model="meta-llama/Meta-Llama-3.1-8B-Instruct", quantization=None, dtype="bfloat16", kv_cache_dtype="fp8"),
    },
    # The model that Zhu et al. test RUT on. Gated: accept the terms on Hugging Face and set HF_TOKEN.
    "mistral-7b": {
        "bf16":     dict(model="mistralai/Mistral-7B-Instruct-v0.3", quantization=None, dtype="bfloat16"),
        "fp16":     dict(model="mistralai/Mistral-7B-Instruct-v0.3", quantization=None, dtype="float16"),
        "fp8":      dict(model="mistralai/Mistral-7B-Instruct-v0.3", quantization="fp8", dtype="bfloat16"),
        "int8-wo":  dict(model="mistralai/Mistral-7B-Instruct-v0.3", quantization="int8_per_channel_weight_only", dtype="bfloat16"),
        "int4-w4a16": dict(model="RedHatAI/Mistral-7B-Instruct-v0.3-GPTQ-4bit", quantization=None, dtype="float16"),
        "kv-fp8":   dict(model="mistralai/Mistral-7B-Instruct-v0.3", quantization=None, dtype="bfloat16", kv_cache_dtype="fp8"),
    },
    # Meta's Muse Glimmer, released openly under Apache 2.0, so no license approval is needed. About 30B parameters with a
    # vision encoder; BF16 needs over 55 GB, so use an 80 GB GPU. Meta's own quantized builds are GGUF and ExecuTorch,
    # which vLLM providers do not serve, so the quantized setups here are vLLM's own FP8 and bitsandbytes 4-bit.
    "muse-glimmer-30b": {
        "bf16":     dict(model="meta-models/Muse-Glimmer-30B", quantization=None, dtype="bfloat16"),
        "fp16":     dict(model="meta-models/Muse-Glimmer-30B", quantization=None, dtype="float16"),
        "fp8":      dict(model="meta-models/Muse-Glimmer-30B", quantization="fp8", dtype="bfloat16"),
        "int8-wo":  dict(model="meta-models/Muse-Glimmer-30B", quantization="int8_per_channel_weight_only", dtype="bfloat16"),
        "int4-llmc": dict(model="ckpt/muse-glimmer-30b-w4a16", quantization=None, dtype="bfloat16"),
        "kv-fp8":   dict(model="meta-models/Muse-Glimmer-30B", quantization=None, dtype="bfloat16", kv_cache_dtype="fp8"),
    },
    # A mid-size model with Qwen's official GPTQ and AWQ checkpoints. BF16 needs about 30 GB, so use a 48 GB GPU or larger.
    "qwen2.5-14b": {
        "bf16":      dict(model="Qwen/Qwen2.5-14B-Instruct", quantization=None, dtype="bfloat16"),
        "fp16":      dict(model="Qwen/Qwen2.5-14B-Instruct", quantization=None, dtype="float16"),
        "fp8":       dict(model="Qwen/Qwen2.5-14B-Instruct", quantization="fp8", dtype="bfloat16"),
        "int8-gptq": dict(model="Qwen/Qwen2.5-14B-Instruct-GPTQ-Int8", quantization=None, dtype="float16"),
        "int4-gptq": dict(model="Qwen/Qwen2.5-14B-Instruct-GPTQ-Int4", quantization=None, dtype="float16"),
        "int4-awq":  dict(model="Qwen/Qwen2.5-14B-Instruct-AWQ", quantization=None, dtype="float16"),
        "kv-fp8":    dict(model="Qwen/Qwen2.5-14B-Instruct", quantization=None, dtype="bfloat16", kv_cache_dtype="fp8"),
    },
    # The 70B model, on two 80 GB GPUs with tensor parallelism. Meta's checkpoint is gated: accept the 70B license on
    # Hugging Face as well, since each Llama repository has its own approval. INT8 W8A8 computes its matrix products in
    # INT8, a different arithmetic from every other setup here.
    "llama3.1-70b": {
        "bf16":       dict(model="meta-llama/Meta-Llama-3.1-70B-Instruct", quantization=None, dtype="bfloat16", tp=2),
        "fp16":       dict(model="meta-llama/Meta-Llama-3.1-70B-Instruct", quantization=None, dtype="float16", tp=2),
        "fp8":        dict(model="meta-llama/Meta-Llama-3.1-70B-Instruct", quantization="fp8", dtype="bfloat16", tp=2),
        "int8-w8a16": dict(model="neuralmagic/Meta-Llama-3.1-70B-Instruct-quantized.w8a16", quantization=None, dtype="float16", tp=2),
        "int8-w8a8":  dict(model="RedHatAI/Meta-Llama-3.1-70B-Instruct-quantized.w8a8", quantization=None, dtype="bfloat16", tp=2),
        "int4-w4a16": dict(model="RedHatAI/Meta-Llama-3.1-70B-Instruct-quantized.w4a16", quantization=None, dtype="float16", tp=2),
        "int4-awq":   dict(model="hugging-quants/Meta-Llama-3.1-70B-Instruct-AWQ-INT4", quantization=None, dtype="float16", tp=2),
        "kv-fp8":     dict(model="meta-llama/Meta-Llama-3.1-70B-Instruct", quantization=None, dtype="bfloat16", kv_cache_dtype="fp8", tp=2),
    },
    # A larger model. BF16 needs about 66 GB, so use an 80 GB A100 or H100.
    "qwen2.5-32b": {
        "bf16":      dict(model="Qwen/Qwen2.5-32B-Instruct", quantization=None, dtype="bfloat16"),
        "fp8":       dict(model="Qwen/Qwen2.5-32B-Instruct", quantization="fp8", dtype="bfloat16"),
        "int8-gptq": dict(model="Qwen/Qwen2.5-32B-Instruct-GPTQ-Int8", quantization=None, dtype="float16"),
        "int4-gptq": dict(model="Qwen/Qwen2.5-32B-Instruct-GPTQ-Int4", quantization=None, dtype="float16"),
        "int4-awq":  dict(model="Qwen/Qwen2.5-32B-Instruct-AWQ", quantization=None, dtype="float16"),
    },
}
NAMES = {"bf16": "BF16", "fp16": "FP16", "fp8": "FP8", "int8-gptq": "INT8 GPTQ", "int8-w8a16": "INT8 W8A16", "int8-wo": "INT8 weight-only", "int8-w8a8": "INT8 W8A8",
         "int4-gptq": "INT4 GPTQ", "int4-awq": "INT4 AWQ", "int4-llmc": "INT4 GPTQ, llm-compressor", "int4-bnb": "INT4 bitsandbytes", "kv-fp8": "BF16, FP8 KV cache", "int4-w4a16": "INT4 W4A16"}
ORDER = list(NAMES)

def configs(family):
    if family not in FAMILIES:
        raise SystemExit(f"unknown family {family}; choose from {', '.join(FAMILIES)}")
    return FAMILIES[family]

def data_dir(family):
    """Qwen 7B keeps its original folder so every published number still reproduces. DATA_SUFFIX keeps runs from another
    GPU in their own folder, for example data-mistral-7b-h100."""
    import os
    return "data-nocache" if family == "qwen2.5-7b" else f"data-{family}{os.environ.get('DATA_SUFFIX', '')}"
