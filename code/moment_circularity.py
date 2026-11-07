#!/usr/bin/env python
"""
moment_circularity.py -- Reviewer 2 comment 8 (further model families).

MOMENT is a masked-encoder foundation model whose pretraining objective is masked
reconstruction, so its input_mask IS a trained native-missingness channel: the
property the Corollary names.  Testing it adds a second masked-encoder family
beside Moirai.

Run in the `moment` env.  Only the reconstruction head is pretrained (the
forecasting head is randomly initialised and barely responds to masking), so the
read-out is the reconstruction at a held-out query position one step beyond the
context -- a one-step prediction that uses only pretrained weights.

input_mask is per-timestep, not per-channel, so the test is univariate: the
players are the six lag blocks of the target.  With six players the Shapley
values are enumerated EXACTLY over all 64 coalitions, so no estimation error
enters the comparison.

The DGP is inlined (identical to xtsfm_core.generate_series) because xtsfm_core
imports uni2ts, which is not installed in this env.
"""
import argparse, json, os, time
import numpy as np, torch
from itertools import combinations
from momentfm import MOMENTPipeline

T_CTX, PATCH, NBLOCK, COV = 48, 8, 6, 4
L = 512                      # MOMENT input length
N = NBLOCK                   # univariate: players are the target's lag blocks
ANCHOR = 48                  # always-observed context that no player covers
NCTX = ANCHOR + T_CTX        # total observed context
CTX0 = L - 1 - NCTX          # context occupies [CTX0, CTX0+NCTX)
PLAY0 = CTX0 + ANCHOR        # players cover [PLAY0, PLAY0+T_CTX)
QPOS = L - 1                 # query position, always masked


def set_anchor(k):
    """Resize the always-observed anchor at runtime.

    The anchor exists only to keep the instance normalisation well defined, but
    it also WEAKENS the native operator: with k observed points surviving even
    when every player block is masked, masking is a milder intervention than it
    would otherwise be.  Sweeping k tests whether a null coalition-specific
    effect is a property of the model or an artefact of this fix.  k must stay
    large enough that the observed std is not degenerate.
    """
    global ANCHOR, NCTX, CTX0, PLAY0
    ANCHOR = int(k)
    NCTX = ANCHOR + T_CTX
    CTX0 = L - 1 - NCTX
    PLAY0 = CTX0 + ANCHOR
    if ANCHOR < 2:
        raise ValueError("anchor must be >= 2 or the normalisation degenerates")

# MOMENT instance-normalises over the positions that input_mask marks observed.
# Masking every player block would leave zero observed positions and produce
# NaN, so ANCHOR context points are kept observed and outside the player grid.


def gen_y(seed, n=None):
    """Target channel of xtsfm_core.generate_series, same recursion, n points."""
    n = NCTX if n is None else int(n)
    rng = np.random.default_rng(seed)
    t = np.arange(n); season = np.sin(2 * np.pi * t / 52.0)
    X = np.zeros((n, COV))
    for j in range(COV):
        X[:, j] = np.cumsum(rng.normal(0, 1, n)) * 0.3 + rng.normal(0, 0.5, n)
        X[:, j] = (X[:, j] - X[:, j].mean()) / (X[:, j].std() + 1e-8)
    y = np.zeros(n)
    for i in range(n):
        ar = 0.4 * y[i - 1] if i >= 1 else 0.0
        d1 = 1.7 * X[i - 2, 0] if i >= 2 else 0.0
        d2 = 1.4 * X[i - 10, 1] if i >= 10 else 0.0
        y[i] = ar + d1 + d2 + 0.6 * season[i] + rng.normal(0, 0.3)
    return (y - y.mean()) / (y.std() + 1e-8)


def ts_of(p):
    """Absolute positions of player p; offsets are relative to PLAY0."""
    return np.arange(ANCHOR + p * PATCH, ANCHOR + (p + 1) * PATCH)


def build(y, removed_sets, op):
    """removed_sets: list of boolean arrays over the N players."""
    M = len(removed_sets)
    x = np.zeros((M, 1, L), dtype=np.float32)
    im = np.zeros((M, L), dtype=np.float32)
    for m, rem in enumerate(removed_sets):
        col = y.astype(float).copy()          # length NCTX
        obs = np.ones(NCTX, bool)
        rt = np.concatenate([ts_of(p) for p in np.where(rem)[0]]) \
            if rem.any() else np.array([], int)
        rt = np.sort(np.unique(rt)).astype(int)
        if len(rt):
            if op == "native":
                obs[rt] = False
            elif op == "mean":
                col[rt] = y.mean()
            elif op == "zero":
                col[rt] = 0.0
            elif op == "interp":
                keep = np.setdiff1d(np.arange(NCTX), rt)
                col[rt] = np.interp(rt, keep, col[keep]) if len(keep) >= 2 else col.mean()
            elif op == "noise":
                rng = np.random.default_rng(1000 + m * 97)
                col[rt] = col[rt] + rng.normal(0, col.std() + 1e-6, len(rt))
            elif op == "carry":
                for t in rt:
                    col[t] = col[t - 1] if t > 0 else col.mean()
            elif op == "shuffle":
                rng = np.random.default_rng(2000 + m * 131)
                col[rt] = rng.permutation(col[rt])
            elif op == "cond_mean":
                keep = np.setdiff1d(np.arange(NCTX), rt)
                col[rt] = col[keep].mean() if len(keep) else col.mean()
            else:
                raise ValueError(op)
        x[m, 0, CTX0:CTX0 + NCTX] = col
        im[m, CTX0:CTX0 + NCTX] = obs.astype(np.float32)
        im[m, QPOS] = 0.0                      # query always masked
    return torch.tensor(x), torch.tensor(im)


@torch.no_grad()
def predict(model, y, removed_sets, op, dev, chunk=64):
    x, im = build(y, removed_sets, op)
    out = []
    for i in range(0, len(x), chunk):
        o = model(x_enc=x[i:i + chunk].to(dev), input_mask=im[i:i + chunk].to(dev))
        out.append(o.reconstruction[:, 0, QPOS].float().cpu().numpy())
    v = np.concatenate(out)
    if not np.isfinite(v).all():
        raise RuntimeError(
            f"non-finite prediction under op='{op}' "
            f"({int((~np.isfinite(v)).sum())}/{len(v)} states). "
            "MOMENT normalises over observed positions; check that ANCHOR "
            "context remains observed.")
    return v


def shapley_exact(model, y, mode, dev):
    """All 2^N coalitions; absence represented through `mode`."""
    subsets = []
    for r in range(N + 1):
        subsets += [set(c) for c in combinations(range(N), r)]
    rem = [np.array([i not in S for i in range(N)]) for S in subsets]   # absent = not in S
    vals = predict(model, y, rem, mode, dev)
    v = {frozenset(S): vals[i] for i, S in enumerate(subsets)}
    from math import factorial
    phi = np.zeros(N)
    for i in range(N):
        for S in subsets:
            if i in S: continue
            s = len(S)
            w = factorial(s) * factorial(N - s - 1) / factorial(N)
            phi[i] += w * (v[frozenset(S | {i})] - v[frozenset(S)])
    return phi


def faith(model, y, phi, op, dev):
    order = np.argsort(-np.abs(phi))
    states = [np.zeros(N, bool)]
    s = np.zeros(N, bool)
    for k in range(N):
        s = s.copy(); s[order[k]] = True; states.append(s)
    v = predict(model, y, states, op, dev)
    return float(np.abs(v - v[0])[1:].mean())


def boot_ci(x, B=10000, seed=0):
    r = np.random.default_rng(seed); x = np.asarray(x, float)
    if len(x) < 2: return [float("nan")] * 2
    m = r.choice(x, (B, len(x)), replace=True).mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def run(a):
    set_anchor(a.anchor)
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = MOMENTPipeline.from_pretrained(
        a.model, model_kwargs={"task_name": "reconstruction"})
    model.init(); model.eval(); model.to(dev)
    neutral = ["interp", "noise", "carry", "shuffle", "cond_mean"]
    ops = ["native"] + neutral
    out = {"config": vars(a), "per_seed": [], "summary": {}}
    t0 = time.time()

    for s in range(a.seeds):
        y = gen_y(s)
        row = {}
        for mode in ("native", "mean", "zero"):
            phi = shapley_exact(model, y, mode, dev)
            row[mode] = {"phi": [float(z) for z in phi],
                         "faith": {op: faith(model, y, phi, op, dev) for op in ops}}
        out["per_seed"].append({"seed": s, "by_coalition": row})
        nat = row["native"]["faith"]
        infl = nat["native"] - np.mean([nat[o] for o in neutral])
        print(f"seed {s+1}/{a.seeds}  native-coalition: native={nat['native']:.4f} "
              f"neutral={np.mean([nat[o] for o in neutral]):.4f} "
              f"infl={infl:+.4f}  ({time.time()-t0:.0f}s)", flush=True)
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)

    for mode in ("native", "mean", "zero"):
        infl = [r["by_coalition"][mode]["faith"]["native"] -
                np.mean([r["by_coalition"][mode]["faith"][o] for o in neutral])
                for r in out["per_seed"]]
        out["summary"][mode] = {
            "per_operator": {op: float(np.mean([r["by_coalition"][mode]["faith"][op]
                                                for r in out["per_seed"]])) for op in ops},
            "native_minus_neutral": {"mean": float(np.mean(infl)), "ci95": boot_ci(infl)},
        }
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)

    out["anchor"] = ANCHOR
    print(f"\n=== MOMENT (masked encoder), exact Shapley over 6 players, "
          f"anchor={ANCHOR} ===")
    print(f"{'coalition':>10} " + " ".join(f"{o:>9}" for o in ops) + "   native-neutral [95% CI]")
    for mode in ("native", "mean", "zero"):
        sm = out["summary"][mode]; d = sm["native_minus_neutral"]
        print(f"{mode:>10} " + " ".join(f"{sm['per_operator'][o]:>9.4f}" for o in ops) +
              f"   {d['mean']:+.4f} [{d['ci95'][0]:+.3f},{d['ci95'][1]:+.3f}]")
    nat = out["summary"]["native"]["native_minus_neutral"]
    mea = out["summary"]["mean"]["native_minus_neutral"]
    print(f"\nmatched-operator inflation specific to the native coalition: "
          f"{nat['mean'] - mea['mean']:+.4f}")
    print("  (circularity requires the native coalition to gain MORE than the mean coalition)")
    print(f"\nwrote {a.out}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--anchor", type=int, default=48,
                    help="always-observed context points outside the player grid")
    ap.add_argument("--model", default="AutonLab/MOMENT-1-small")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="../results/results_moment.json")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    run(a)
