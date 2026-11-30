"""Score each audited provider with the direction rule. Run audit_openrouter.py first.
  python audit_score.py --ref data-nocache --audit data-audit
A provider with too few scorable prompts gets no verdict. A prompt is scorable when the provider's first five or more
tokens match the reference. A different chat template, system prompt or decoding setting changes the first tokens of
nearly every response, while quantization still leaves many scorable prompts, so token match alone would wrongly
excuse heavily quantized providers.
"""
import argparse, collections, glob, json, pathlib, random, statistics, sys
import numpy as np
ROOT = pathlib.Path(__file__).parent
sys.path.insert(0, str(ROOT)); import analyze as A, families
from other_setup import corr_scores, tau

def label(scores, cfgs, taus, pids):
    m = {c: statistics.mean(scores[c][p] for p in pids) for c in cfgs}
    over = [c for c in cfgs if m[c] > taus[c]]
    return (max(over, key=lambda c: m[c]) if over else "bf16"), m

def trim(rec, s):
    """Drop the first s tokens of a record, so an API response whose log-probabilities start late lines up."""
    if s == 0:
        return rec
    out = dict(rec)
    for key in ("text", "lp", "topk", "tokens"):
        if out.get(key):
            out[key] = out[key][s:]
    return out

def offset(api_rec, ref_rec, max_shift=6, width=3):
    """Some providers return log-probabilities that skip the first few tokens of the response. Find how many tokens
    the reference must skip so the API's first tokens match it; None when no small offset matches."""
    a = api_rec["text"][:width]
    if not a:
        return None
    for s in range(max_shift + 1):
        if ref_rec["text"][s:s + width] == a:
            return s
    return None

def exact_offset(api_rec, ref_rec):
    """With the full reply text saved, the skipped tokens are the reply text that comes before the first token with a
    log-probability. Count how many reference tokens spell exactly that text. None when the reply already differs from
    the reference inside the skipped part. Older records without the reply text fall back to offset()."""
    reply = api_rec.get("reply")
    if reply is None:
        return offset(api_rec, ref_rec)
    reply, joined = reply.rstrip(), "".join(api_rec["text"]).rstrip()
    if not joined or not reply.endswith(joined):
        return offset(api_rec, ref_rec)
    prefix, acc = reply[:len(reply) - len(joined)], ""
    for s, t in enumerate(ref_rec["text"]):
        if acc == prefix:
            return s
        if len(acc) > len(prefix) or not prefix.startswith(acc):
            return None
        acc += t
    return len(ref_rec["text"]) if acc == prefix else None

def main(a):
    rng = random.Random(0)
    runs = A.load(sorted(glob.glob(str(ROOT / a.ref / "*.jsonl")))); ref = runs[A.REF]
    cfgs = [c for c in families.ORDER if c != "bf16" and (c, 1, 0) in runs]
    fps = {c: runs[(c, 1, 0)] for c in cfgs}
    noise = [k for k in runs if k[0] == "bf16" and k != A.REF and k[1] != 1]
    neg = {c: [s for k in noise for s in corr_scores(runs[k], fps[c], ref).values()] for c in cfgs}
    api = A.load(sorted(glob.glob(str(ROOT / a.audit / "api_*.jsonl"))))
    if not api:
        raise SystemExit(f"no api_*.jsonl files in {a.audit}: run audit_openrouter.py first")
    rows, out, detail = [], {}, []
    for k, recs in sorted(api.items()):
        provider = k[0].removeprefix("api:"); declared = next(iter(recs.values())).get("declared", "unknown")
        shifts = {p: exact_offset(r, ref[p]) for p, r in recs.items() if p in ref}
        recs = {p: r for p, r in recs.items() if shifts.get(p) is not None}
        ref_p = {p: trim(ref[p], shifts[p]) for p in recs}
        fps_p = {c: {p: trim(fps[c][p], shifts[p]) for p in recs if p in fps[c]} for c in cfgs}
        moved = collections.Counter(shifts.values())
        print(f"{provider}: token offset per prompt " + ", ".join(f"{k}: {v}" for k, v in sorted(moved.items(), key=lambda x: (x[0] is None, x[0] or 0))))
        match = statistics.mean(A.compare(r, ref_p[p])[3] for p, r in recs.items()) if recs else 0.0
        scores = {c: corr_scores(recs, fps_p[c], ref_p) for c in cfgs}
        pids = [p for p in scores[cfgs[0]] if all(p in scores[c] for c in cfgs)]
        if len(pids) < a.min_prompts:
            rows.append(f"| {provider} | {declared} | no verdict | --- | {len(pids)} | {match:.0%} |")
            out[provider] = dict(declared=declared, detected=None, match=match, prompts=len(pids)); continue
        taus = {c: tau(neg[c], min(len(pids), len(neg[c])), a.alpha / len(cfgs), rng) for c in cfgs}
        got, means = label(scores, cfgs, taus, pids)
        boot = [label(scores, cfgs, taus, [rng.choice(pids) for _ in pids])[0] for _ in range(1000)]
        conf = boot.count(got) / len(boot)
        rows.append(f"| {provider} | {declared} | {families.NAMES.get(got, got)} | {conf:.0%} | {len(pids)} | {match:.0%} |")
        others = collections.Counter(b for b in boot if b != got)
        detail.append(f"{provider}: " + ", ".join(f"{families.NAMES.get(c, c)} mean {means[c]:.3f} vs threshold {taus[c]:.3f}" for c in cfgs)
                      + ". Other bootstrap verdicts: " + (", ".join(f"{families.NAMES.get(c, c)} {n / len(boot):.0%}" for c, n in others.most_common()) or "none"))
        out[provider] = dict(declared=declared, detected=got, confidence=conf, match=match, prompts=len(pids), mean_scores=means,
                             thresholds=taus, other_verdicts={c: n / len(boot) for c, n in others.items()})
    report = "\n".join(["# Provider audit", "", f"Direction rule with a Bonferroni threshold, {a.alpha:.0%} overall. Confidence is the share of "
                        "1000 bootstrap resamples of prompts that give the same verdict.", "",
                        "| Provider | Declared | Detected | Confidence | Prompts scored | Token match |", "|---|---|---|---|---|---|"] + rows
                       + ([""] + detail if detail else []))
    print(report)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "audit.md").write_text(report); (ROOT / "results" / "audit.json").write_text(json.dumps(out, indent=1, default=str))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="data-nocache"); ap.add_argument("--audit", default="data-audit")
    ap.add_argument("--alpha", type=float, default=0.01); ap.add_argument("--min-prompts", type=int, default=10)
    main(ap.parse_args())
