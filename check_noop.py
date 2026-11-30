"""Find setups that silently ran as plain BF16: their batch-1 log-probabilities equal the BF16 reference's exactly.
vLLM can accept a quantization option and then not apply it, and such a run would look like an undetectable setup.
  python check_noop.py            # every data-* folder
Exits 1 if any setup matches BF16 on more than half of its prompts.
"""
import glob, json, pathlib, sys
ROOT = pathlib.Path(__file__).parent

def first(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        if r["batch"] == 1 and r["rep"] == 0:
            out[r["pid"]] = r["lp"][:5]
    return out

bad = []
for d in sorted(ROOT.glob("data-*")):
    if not (d / "bf16.jsonl").exists():
        continue
    ref = first(d / "bf16.jsonl")
    for f in sorted(d.glob("*.jsonl")):
        if f.stem == "bf16":
            continue
        got = first(f); same = [got[p] == ref[p] for p in got if p in ref]
        share = sum(same) / len(same) if same else 0.0
        if share > 0.5:
            bad.append(f"{d.name}/{f.name}"); print(f"NO-OP  {d.name}/{f.name}: equal to BF16 on {share:.0%} of prompts")
print("no silent no-op setups" if not bad else f"{len(bad)} setup(s) ran as plain BF16: leave them out of every table")
sys.exit(1 if bad else 0)
