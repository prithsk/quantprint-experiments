"""Samples for the model equality test of Gao et al. (ICLR 2025): many sampled completions per prompt, from one setup.
  python gao_sample.py --config bf16 --set reference --m 50
  python gao_sample.py --config bf16 --set honest --m 10      # a second BF16 sample, for the false positive rate
  python gao_sample.py --config int4-awq --set target --m 10
Each set uses its own seed, so two BF16 sets are independent draws from the same model.
"""
import argparse, json, pathlib, sys, time
ROOT = pathlib.Path(__file__).parent
sys.path.insert(0, str(ROOT))
import families, collect

SEEDS = {"reference": 11, "honest": 22, "target": 33}

def main(a):
    from vllm import SamplingParams
    cfg = families.configs(a.family)[a.config]
    llm = collect.load_llm(cfg, a.gpu_mem)
    tok = llm.get_tokenizer()
    probes, _ = collect.prompts(a.prompts, 0)
    chats = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in probes]
    out = ROOT / a.out; out.mkdir(exist_ok=True)
    path = out / f"{a.set}-{a.config}.jsonl"
    t0 = time.time()
    sps = [SamplingParams(temperature=a.temperature, max_tokens=a.tokens, n=a.m, seed=SEEDS[a.set] * 100000 + pid) for pid in range(len(chats))]
    res = llm.generate(chats, sps, use_tqdm=False)
    with open(path, "w") as fh:
        for pid, r in enumerate(res):
            for idx, o in enumerate(r.outputs):
                fh.write(json.dumps({"config": a.config, "set": a.set, "pid": pid, "idx": idx, "tokens": list(o.token_ids)}) + "\n")
    print(f"{a.set} {a.config}: {len(chats)} prompts x {a.m} samples in {time.time() - t0:.0f} s -> {path}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="qwen2.5-7b"); ap.add_argument("--config", required=True)
    ap.add_argument("--set", required=True, choices=list(SEEDS)); ap.add_argument("--m", type=int, default=10)
    ap.add_argument("--prompts", type=int, default=50); ap.add_argument("--tokens", type=int, default=30)
    ap.add_argument("--temperature", type=float, default=1.0); ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--out", default="data-gao-qwen2.5-7b")
    main(ap.parse_args())
