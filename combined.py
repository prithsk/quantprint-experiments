"""One decision rule with one error rate: call a run quantized if the direction score passes for any fingerprint or the
magnitude test passes. alpha is split in half between the two tests, and the direction half is split again over the k
fingerprints (Bonferroni), so the overall false positive rate stays at or below alpha.
Thresholds come from BF16 runs at batch 8 and 64. The false positive row holds out one of those runs at a time,
calibrates on the rest and scores the held-out run, so the thresholds never see the run they judge.
  python combined.py --data data-nocache
"""
import argparse, glob, json, pathlib, random, statistics, sys
import numpy as np
ROOT = pathlib.Path(__file__).parent
sys.path.insert(0, str(ROOT)); import analyze as A, families
from other_setup import corr_scores

def main(a):
    rng = random.Random(0); ns = [int(x) for x in a.ns.split(",")]
    runs = A.load(sorted(glob.glob(str(ROOT / a.data / "*.jsonl")))); ref = runs[A.REF]
    cfgs = [c for c in families.ORDER if c != "bf16" and (c, 1, 0) in runs]
    # Leave out a fingerprint that shares no prefix with the reference (see robustness.py).
    cfgs = [c for c in cfgs if sum(len(A.compare(r, ref[p])[0]) >= 5 for p, r in runs[(c, 1, 0)].items() if p in ref) >= 10]
    fps = {c: runs[(c, 1, 0)] for c in cfgs}; k = len(cfgs)
    honest = [key for key in runs if key[0] == "bf16" and key[1] != 1]
    def scores(key):
        d = {c: corr_scores(runs[key], fps[c], ref) for c in cfgs}
        m = A.per_prompt_S(runs[key], ref)
        pids = [p for p in m if all(p in d[c] for c in cfgs)]
        return pids, d, m
    cache = {key: scores(key) for key in runs if key != A.REF}
    def thresholds(calib):
        pool_dir = {c: [cache[key][1][c][p] for key in calib for p in cache[key][0]] for c in cfgs}
        pool_mag = [cache[key][2][p] for key in calib for p in cache[key][0]]
        def thr(pool, n, alpha, stat):
            return sorted(stat(rng.sample(pool, n)) for _ in range(2000))[int((1 - alpha) * 2000) - 1]
        return {n: ({c: thr(pool_dir[c], n, a.alpha / 2 / k, statistics.mean) for c in cfgs},
                    thr(pool_mag, n, a.alpha / 2, statistics.median)) for n in ns}
    def rate(keys, n, T, which="both"):
        hits = tot = 0
        for key in keys:
            pids, d, m = cache[key]
            if len(pids) < n: continue
            for _ in range(a.trials):
                pick = rng.sample(pids, n); td, tm = T[n]
                fd = any(statistics.mean(d[c][p] for p in pick) > td[c] for c in cfgs)
                fm = statistics.median(m[p] for p in pick) > tm
                hits += {"both": fd or fm, "dir": fd, "mag": fm}[which]; tot += 1
        return hits, tot
    T_all = thresholds(honest)
    T_out = {h: thresholds([key for key in honest if key != h]) for h in honest}
    def pct(ht): return 100 * ht[0] / ht[1] if ht[1] else float("nan")
    def fp_rate(n, which):
        got = [rate([h], n, T_out[h], which) for h in honest]
        return pct((sum(g[0] for g in got), sum(g[1] for g in got)))
    lines = [f"# Combined rule on {a.data}", "", f"alpha {a.alpha:.0%} overall: magnitude {a.alpha / 2:.2%}, direction "
             f"{a.alpha / 2 / k:.3%} for each of {k} fingerprints ({', '.join(families.NAMES.get(c, c) for c in cfgs)}). "
             f"Thresholds from {len(honest)} BF16 runs at batch 8 and 64; the honest row holds out one run at a time.", "",
             "| Setup | rule | " + " | ".join(f"{n} prompts" for n in ns) + " |", "|---|---|" + "---|" * len(ns)]
    out = {}
    for which in ("both", "dir", "mag"):
        r = [fp_rate(n, which) for n in ns]; out[f"BF16 held out/{which}"] = r
        label = {"both": "combined", "dir": "direction part", "mag": "magnitude part"}[which]
        lines.append(f"| BF16, held out (false positives) | {label} | " + " | ".join(f"{x:.1f}%" for x in r) + " |")
    for c in cfgs:
        keys = [key for key in runs if key[0] == c and key[1] == 64]
        for which in ("both", "dir", "mag"):
            r = [pct(rate(keys, n, T_all, which)) for n in ns]; out[f"{c}/{which}"] = r
            label = {"both": "combined", "dir": "direction part", "mag": "magnitude part"}[which]
            lines.append(f"| {families.NAMES.get(c, c)} | {label} | " + " | ".join(f"{x:.1f}%" for x in r) + " |")
    report = "\n".join(lines); print(report)
    (ROOT / "results").mkdir(exist_ok=True)
    tag = "" if a.alpha == 0.01 else f"-a{a.alpha:g}"
    (ROOT / "results" / f"combined-{a.data}{tag}.md").write_text(report); (ROOT / "results" / f"combined-{a.data}{tag}.json").write_text(json.dumps(out, indent=1))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data-nocache"); ap.add_argument("--ns", default="5,10,20,50")
    ap.add_argument("--alpha", type=float, default=0.01); ap.add_argument("--trials", type=int, default=300)
    main(ap.parse_args())
