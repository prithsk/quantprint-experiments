"""Text agreement: how far each provider's full reply agrees with each local setup's greedy reply, in characters.
This needs no log-probabilities, so it still works when a provider drops them or its reply leaves the reference early.
It is weaker evidence than the direction rule: a serving stack on other GPUs can disagree with every local setup.
  python audit_text.py --ref data-llama3.1-8b-l40s --audit data-audit-llama-3.1-8b-instruct
"""
import argparse, glob, json, pathlib, statistics, sys
ROOT = pathlib.Path(__file__).parent
sys.path.insert(0, str(ROOT)); import analyze as A, families

def lcp(x, y):
    n = 0
    while n < min(len(x), len(y)) and x[n] == y[n]:
        n += 1
    return n

def agree(reply, local):
    """Characters in common from the start, and whether the two agree over the whole length both cover."""
    n = lcp(reply, local)
    return n, n >= min(len(reply), len(local)) - 1

def main(a):
    runs = A.load(sorted(glob.glob(str(ROOT / a.ref / "*.jsonl"))))
    local = {k: {p: "".join(r["text"]) for p, r in v.items()} for k, v in runs.items()}
    setups = sorted({k[0] for k in local}, key=lambda c: families.ORDER.index(c) if c in families.ORDER else 99)
    api = A.load(sorted(glob.glob(str(ROOT / a.audit / "api_*.jsonl"))))
    replies = {k[0].removeprefix("api:"): {p: r["reply"] for p, r in v.items() if r.get("reply")} for k, v in api.items()}
    replies = {k: v for k, v in replies.items() if v}
    if not replies:
        raise SystemExit(f"no reply text in {a.audit}: rerun audit_openrouter.py, which now saves it")
    # Local baseline: honest BF16 runs at other batch sizes against the batch-1 reference, so the reader can see how
    # much agreement plain batching noise leaves.
    sources = dict(replies)
    for k, v in local.items():
        if k[0] == "bf16" and k != A.REF:
            sources[f"local bf16 batch {k[1]} rep {k[2]}"] = v
    lines = ["# Text agreement with each local setup", "", f"Reference folder {a.ref}. Each cell: share of prompts whose reply "
             "agrees with that setup's batch-1 greedy reply over the whole length, then the median characters in common.", "",
             "| Source | prompts | " + " | ".join(families.NAMES.get(c, c) for c in setups) + " | best |", "|---|---|" + "---|" * (len(setups) + 1)]
    out = {}
    for name, rep in sources.items():
        row, best = [], None
        for c in setups:
            key = (c, 1, 0)
            if key not in local:
                row.append("---"); continue
            got = [agree(t, local[key][p]) for p, t in rep.items() if p in local[key]]
            full = sum(g[1] for g in got) / max(1, len(got)); med = statistics.median(g[0] for g in got) if got else 0
            row.append(f"{full:.0%}, {med:.0f}"); out.setdefault(name, {})[c] = dict(full=full, median_chars=med, prompts=len(got))
            if best is None or full > out[name][best]["full"]:
                best = c
        lines.append(f"| {name} | {len(rep)} | " + " | ".join(row) + f" | {families.NAMES.get(best, best)} |")
    report = "\n".join(lines)
    print(report)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "audit_text.md").write_text(report); (ROOT / "results" / "audit_text.json").write_text(json.dumps(out, indent=1))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="data-nocache"); ap.add_argument("--audit", default="data-audit")
    main(ap.parse_args())
