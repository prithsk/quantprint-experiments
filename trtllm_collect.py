"""Collect greedy log-probabilities with TensorRT-LLM (LLM API, PyTorch backend), in the same record format as
collect.py, so other_setup.py can score TensorRT-LLM runs against the vLLM fingerprints. Block reuse, the TensorRT-LLM
name for prefix caching, is off, as in every vLLM run.
  python trtllm_collect.py --family qwen2.5-7b --config fp16 --out data-trtllm-qwen2.5-7b
"""
import argparse, json, pathlib, random, sys, time
ROOT = pathlib.Path(__file__).parent
sys.path.insert(0, str(ROOT))
import families, collect

def chosen_and_topk(pos, tid, k):
    """One position of TensorRT-LLM logprobs -> chosen log-probability and top-k, or a clear stop if the format differs."""
    if isinstance(pos, dict):
        val = lambda x: float(getattr(x, "logprob", x))
        if tid not in pos:
            raise SystemExit(f"chosen token {tid} missing from its own logprobs. Paste this to Claude:\n{str(pos)[:800]}")
        top = sorted(([int(t), val(x)] for t, x in pos.items()), key=lambda z: -z[1])[:k]
        return val(pos[tid]), top
    if isinstance(pos, (float, int)):
        return float(pos), []
    raise SystemExit(f"Unexpected TensorRT-LLM logprobs format ({type(pos).__name__}). Paste this to Claude:\n{str(pos)[:800]}")

def main(a):
    from tensorrt_llm import LLM, SamplingParams
    from tensorrt_llm.llmapi import KvCacheConfig
    import tensorrt_llm
    cfg = families.configs(a.family)[a.config]
    if cfg["quantization"] or cfg.get("kv_cache_dtype"):
        raise SystemExit("trtllm_collect.py runs unquantized setups only (bf16, fp16)")
    llm = LLM(model=cfg["model"], dtype=cfg["dtype"], kv_cache_config=KvCacheConfig(enable_block_reuse=False, free_gpu_memory_fraction=0.8))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    probes, fillers = collect.prompts(a.probes, 2000)
    chat = lambda p: tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
    probes_c, fillers_c = [chat(p) for p in probes], [chat(p) for p in fillers]
    sp = SamplingParams(max_tokens=a.tokens, temperature=0.0, logprobs=a.k)
    out = ROOT / a.out; out.mkdir(exist_ok=True)
    (out / f"{a.config}.meta.json").write_text(json.dumps({"engine": "tensorrt-llm", "version": tensorrt_llm.__version__,
        "config": a.config, "model": cfg["model"], "dtype": cfg["dtype"], "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=2))
    path = out / f"{a.config}.jsonl"; checked = False
    with open(path, "w") as fh:
        for b in [int(x) for x in a.batches.split(",")]:
            for rep in range(a.repeats):
                rng = random.Random(1000 * b + rep); order = list(range(len(probes_c))); rng.shuffle(order)
                per_call = min(b, 8); t0 = time.time()
                for i in range(0, len(order), per_call):
                    ids = order[i:i + per_call]
                    batch = [probes_c[j] for j in ids] + rng.sample(fillers_c, b - len(ids))
                    positions = list(range(len(batch))); rng.shuffle(positions); batch = [batch[p] for p in positions]
                    res = llm.generate(batch, sp, use_tqdm=False)
                    for pos, r in zip(positions, res):
                        if pos >= len(ids): continue
                        o = r.outputs[0]; toks = list(o.token_ids); lp, topk = [], []
                        for t, d in zip(toks, o.logprobs or []):
                            c, top = chosen_and_topk(d, t, a.k); lp.append(c); topk.append(top)
                        if not checked:
                            if not lp:
                                raise SystemExit("TensorRT-LLM returned no logprobs. Paste the log above to Claude.")
                            if all(x == 0.0 for x in lp):
                                raise SystemExit("every logprob is 0.0, so these are post-sampling values, not model log-probabilities. Paste this to Claude.")
                            checked = True
                        fh.write(json.dumps({"config": a.config, "batch": b, "rep": rep, "pid": ids[pos], "tokens": toks,
                                             "text": [tok.decode([t]) for t in toks], "lp": lp, "topk": topk}) + "\n")
                print(f"{a.config} batch {b} repeat {rep}: {len(order)} probes in {time.time() - t0:.0f} s", flush=True)
    print(f"wrote {path}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="qwen2.5-7b"); ap.add_argument("--config", required=True)
    ap.add_argument("--batches", default="1,64"); ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--probes", type=int, default=120); ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--k", type=int, default=5); ap.add_argument("--out", required=True)
    main(ap.parse_args())
