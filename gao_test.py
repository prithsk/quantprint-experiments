"""The model equality test of Gao et al. (ICLR 2025) on samples from gao_sample.py.
The statistic is their MMD with the Hamming kernel, copied from their MIT-licensed package model-equality-testing
(tests.py, functions _mmd and mmd_hamming), with the kernel set to zero between completions of different prompts.
The p-value comes from a permutation test, the default of run_two_sample_test in their package: the API and reference
completions of each prompt are pooled and relabeled at random, which needs no model of the reference pool. A BF16
'honest' set gives the false positive rate, and each other setup gives power.
  python gao_test.py --data data-gao-qwen2.5-7b
"""
import argparse, glob, json, pathlib, random, sys
import numpy as np
ROOT = pathlib.Path(__file__).parent
sys.path.insert(0, str(ROOT)); import families

PAD = -1

def mmd_hamming(X, Y):
    """Gao et al., tests.py: _mmd with get_hamming_kernel. Column 0 holds the prompt id; the rest are tokens."""
    px, py = X[:, 0], Y[:, 0]
    mXY = px[:, None] != py[None, :]; mXX = px[:, None] != px[None, :]; mYY = py[:, None] != py[None, :]
    A, B = X[:, 1:], Y[:, 1:]
    KXX = np.sum(A[:, None, :] == A[None, :, :], axis=-1).astype(float)
    KXY = np.sum(A[:, None, :] == B[None, :, :], axis=-1).astype(float)
    KYY = np.sum(B[:, None, :] == B[None, :, :], axis=-1).astype(float)
    nXX, nXY, nYY = KXX.size, KXY.size, KYY.size
    KXY[mXY] = 0; nXY -= mXY.sum(); KXX[mXX] = 0; nXX -= mXX.sum(); KYY[mYY] = 0; nYY -= mYY.sum()
    dX = np.sqrt(np.diag(KXX)); dY = np.sqrt(np.diag(KYY)); dX[dX == 0] = 1; dY[dY == 0] = 1
    KXX /= np.outer(dX, dX); KYY /= np.outer(dY, dY); KXY /= np.outer(dX, dY)
    np.fill_diagonal(KXX, 0); nXX -= len(KXX); np.fill_diagonal(KYY, 0); nYY -= len(KYY)
    return np.sum(KXX) / nXX - 2 * np.sum(KXY) / nXY + np.sum(KYY) / nYY

def perm_pvalue(X, Y, b, rng):
    """Permutation p-value for mmd_hamming, relabeling rows inside each prompt so every permuted sample keeps the same
    prompts. The kernel matrix of the pooled rows is computed once and reused for every permutation."""
    Z = np.vstack([X, Y]); n = len(X); pz = Z[:, 0]; T = Z[:, 1:]
    K = np.sum(T[:, None, :] == T[None, :, :], axis=-1).astype(float)
    d = np.sqrt(np.diag(K)); d[d == 0] = 1; K /= np.outer(d, d)
    same = pz[:, None] == pz[None, :]; np.fill_diagonal(same, False)
    def stat(lab):
        x, y = lab, ~lab
        wxx = same & x[:, None] & x[None, :]; wyy = same & y[:, None] & y[None, :]; wxy = same & x[:, None] & y[None, :]
        return K[wxx].mean() - 2 * K[wxy].mean() + K[wyy].mean()
    lab = np.zeros(len(Z), bool); lab[:n] = True
    obs = stat(lab); groups = [np.where(pz == q)[0] for q in np.unique(pz)]; hits = 0
    for _ in range(b):
        new = np.zeros(len(Z), bool)
        for g in groups:
            k = int(lab[g].sum()); new[rng.sample(list(g), k)] = True
        hits += stat(new) >= obs
    return (hits + 1) / (b + 1)

def load(path, L):
    pool = {}
    for line in open(path):
        r = json.loads(line); t = r["tokens"][:L]
        pool.setdefault(r["pid"], []).append(t + [PAD] * (L - len(t)))
    return pool

def draw(pool, pids, s, rng):
    """s completions for each prompt in pids, without replacement inside a prompt."""
    rows = []
    for p in pids:
        for t in rng.sample(pool[p], s):
            rows.append([p] + t)
    return np.array(rows)

def main(a):
    rng = random.Random(0); L = a.tokens
    ref = load(ROOT / a.data / "reference-bf16.jsonl", L)
    sets = {pathlib.Path(f).stem: load(f, L) for f in sorted(glob.glob(str(ROOT / a.data / "*.jsonl"))) if "reference-" not in f}
    budgets = [tuple(int(x) for x in b.split("x")) for b in a.budgets.split(",")]   # prompts x samples per prompt
    lines = [f"# Model equality test (MMD, Hamming kernel) on {a.data}", "",
             f"Temperature-1 samples of {L} tokens. alpha {a.alpha:.0%}. Each budget is prompts x samples per prompt, so its "
             "query count is the product. BF16 honest is the false positive rate; every other row is power.", "",
             "| Set | " + " | ".join(f"{p}x{s} ({p * s} queries)" for p, s in budgets) + " |", "|---|" + "---|" * len(budgets)]
    out = {}
    pids_all = sorted(ref)
    nprng = random.Random(1)
    for p, s in budgets:
        for name, pool in sets.items():
            hits = 0
            for _ in range(a.trials):
                pids = rng.sample([q for q in pids_all if q in pool], p)
                hits += perm_pvalue(draw(pool, pids, s, rng), draw(ref, pids, s, rng), a.perms, nprng) <= a.alpha
            out.setdefault(name, []).append(100 * hits / a.trials)
    order = sorted(out, key=lambda n: (0 if n.startswith("honest") else 1, n))
    for name in order:
        label = "BF16 honest" if name.startswith("honest") else families.NAMES.get(name.split("-", 1)[1], name)
        lines.append(f"| {label} | " + " | ".join(f"{x:.0f}%" for x in out[name]) + " |")
    report = "\n".join(lines); print(report)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"gao-{a.data}.md").write_text(report); (ROOT / "results" / f"gao-{a.data}.json").write_text(json.dumps(out, indent=1))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data-gao-qwen2.5-7b")
    ap.add_argument("--budgets", default="5x10,10x10,25x10"); ap.add_argument("--tokens", type=int, default=30)
    ap.add_argument("--alpha", type=float, default=0.05); ap.add_argument("--perms", type=int, default=200)
    ap.add_argument("--trials", type=int, default=200)
    main(ap.parse_args())
