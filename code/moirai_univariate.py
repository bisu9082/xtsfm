#!/usr/bin/env python
"""
moirai_univariate.py -- is the scope condition about the MODEL or the PLAYER SET?

The revision restricts the Corollary to multivariate coalitions, because MOMENT
shows no coalition-specific matched-operator effect while the 30-player Moirai
benchmark shows a large one.  Stated that way the restriction is post hoc: two
things differ at once (model family AND player structure), so neither is
isolated.

This script holds the model fixed and changes only the player set.  Moirai is
run with the SAME six target lag blocks that MOMENT's per-timestep mask forces,
covariates present but never removed.  The test then matches the MOMENT test
structurally: 6 players, Shapley enumerated exactly over all 2^6 = 64
coalitions, and the null over all 6! = 720 orderings computed exactly from the
64-value table at no extra cost.

    Moirai, 30 players (multivariate) : coalition-specific effect LARGE  (measured)
    MOMENT,  6 players (univariate)   : coalition-specific effect ~ZERO  (measured)
    Moirai,  6 players (univariate)   : <- this run

If this run is near zero, the restriction is a property of the player set and the
mechanism is testable rather than asserted: masking a covariate channel signals
ABSENCE while mean-filling signals AVERAGE VALUE, and those differ only when a
channel carries its own semantics.  If it is large, the restriction is wrong and
the difference is a model-family effect that needs a different explanation.

Three metrics are printed so the result is comparable to BOTH previous runs:
raw faithfulness difference (comparable to the MOMENT table), z against the
ordering null (comparable to moirai_null.py), and the exact best-normalised
advantage (comparable to moment_contrast.py).

Run in the `xtsfm` env.  Uses the published code paths throughout.
"""
import argparse, json, os, time
from itertools import combinations, permutations
from math import factorial
import numpy as np
import xtsfm_core as C, predict_util as P, circularity_check as CC

NP_ = 6                                   # players: the target's six lag blocks
SUBSETS = [frozenset(c) for r in range(NP_ + 1) for c in combinations(range(NP_), r)]
IDX = {s: i for i, s in enumerate(SUBSETS)}
FULL = frozenset(range(NP_))
ALL_ORDERS = list(permutations(range(NP_)))
COAL = ("native", "mean", "zero")
NEUTRAL = ("interp", "noise", "carry", "cond_mean")
DETERM = ("interp", "carry", "cond_mean")
OPS = ("native",) + NEUTRAL
STOCH = {"noise", "shuffle"}


def target_players():
    """Indices of the target variate's blocks, ordered by lag block."""
    rows = []
    for p in range(C.NVAR * C.NBLOCK):
        v, ts = P.cells_of_player(p)
        if v == 0:
            rows.append((int(min(ts)), p))
    rows.sort()
    out = [p for _, p in rows]
    if len(out) != NP_:
        raise RuntimeError(f"expected {NP_} target players, found {len(out)}")
    return out


def removal(y, X, states, op):
    if op in ("native", "mean", "zero", "interp", "noise", "carry"):
        return CC.remove_batch(y, X, states, op)
    import extra_operators as EO
    return EO.remove_batch_ext(y, X, states, op)


def value_table(mf, y, X, op, TP, n30):
    """v[removed subset of the 6 target blocks]; covariates are never removed."""
    states = []
    for S in SUBSETS:
        r = np.zeros(n30, bool)
        for i in S:
            r[TP[i]] = True
        states.append(r)
    PT, PF, OT, OF = removal(y, X, states, op)
    v = np.asarray(P.predict(mf, PT, PF, OT, OF), float)
    if not np.isfinite(v).all():
        raise RuntimeError(f"non-finite prediction under op='{op}'")
    return v


def shapley_from_table(v):
    def val(S):
        return v[IDX[FULL - frozenset(S)]]
    phi = np.zeros(NP_)
    for i in range(NP_):
        for S in SUBSETS:
            if i in S:
                continue
            s = len(S)
            w = factorial(s) * factorial(NP_ - s - 1) / factorial(NP_)
            phi[i] += w * (val(S | {i}) - val(S))
    return phi


def faith_of_order(v, order):
    base, cur, tot = v[IDX[frozenset()]], set(), 0.0
    for k in range(NP_):
        cur = cur | {order[k]}
        tot += abs(v[IDX[frozenset(cur)]] - base)
    return tot / NP_


def pear(a, b):
    a, b = np.asarray(a, float) - np.mean(a), np.asarray(b, float) - np.mean(b)
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")


def boot_ci(x, B=10000, seed=0):
    r = np.random.default_rng(seed); x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2:
        return [float("nan")] * 2
    m = r.choice(x, (B, len(x)), replace=True).mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def run(a):
    mf = C.make_forecaster(device=a.device)
    n30 = C.NVAR * C.NBLOCK
    TP = target_players()
    print(f"target players (of {n30}): {TP}", flush=True)
    out = {"config": vars(a), "target_players": TP, "per_seed": []}
    t0 = time.time()

    for s in range(a.seeds):
        y, X, _ = C.generate_series(s)
        tab = {op: value_table(mf, y, X, op, TP, n30)
               for op in dict.fromkeys(COAL + OPS)}
        phi = {m: shapley_from_table(tab[m]) for m in COAL}
        nulls = {op: np.array([faith_of_order(tab[op], o) for o in ALL_ORDERS])
                 for op in OPS}

        rec = {"seed": s, "phi": {m: [float(z) for z in phi[m]] for m in COAL},
               "agree": {}, "faith": {}}
        for i in range(len(COAL)):
            for j in range(i + 1, len(COAL)):
                A, B = COAL[i], COAL[j]
                pa, pb = phi[A], phi[B]
                nrm = 0.5 * (np.linalg.norm(pa) + np.linalg.norm(pb))
                rec["agree"][f"{A}~{B}"] = {
                    "pearson": pear(pa, pb),
                    "rel_l2": float(np.linalg.norm(pa - pb) / nrm) if nrm > 0 else float("nan")}
        for m in COAL:
            order = tuple(np.argsort(-np.abs(phi[m])))
            rec["faith"][m] = {}
            for op in OPS:
                f, nl = faith_of_order(tab[op], order), nulls[op]
                nm, sd, best = float(nl.mean()), float(nl.std(ddof=1)), float(nl.max())
                rec["faith"][m][op] = {
                    "shapley": float(f), "null_mean": nm, "null_sd": sd, "best": best,
                    "z": float((f - nm) / sd) if sd > 0 else float("nan"),
                    "advantage": float((f - nm) / (best - nm)) if best > nm else float("nan"),
                    "pctile": float((nl < f).mean() * 100.0)}
        out["per_seed"].append(rec)
        nn, mm = rec["faith"]["native"]["native"], rec["faith"]["mean"]["native"]
        print(f"seed {s+1}/{a.seeds}  native-scored: nat-coal={nn['shapley']:.4f} "
              f"mean-coal={mm['shapley']:.4f} diff={nn['shapley']-mm['shapley']:+.4f} "
              f"(z {nn['z']:+.2f} vs {mm['z']:+.2f})  ({time.time()-t0:.0f}s)", flush=True)
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)

    rows = out["per_seed"]
    print("\n=== Moirai restricted to the 6 target lag blocks (covariates kept) ===")
    print(f"{'coalition':>10} " + " ".join(f"{o:>9}" for o in OPS))
    summ = {}
    for m in COAL:
        summ[m] = {op: {k: float(np.mean([r["faith"][m][op][k] for r in rows]))
                        for k in ("shapley", "z", "advantage", "pctile")} for op in OPS}
        print(f"{m:>10} " + " ".join(f"{summ[m][op]['shapley']:>9.4f}" for op in OPS))

    print("\n=== coalition contrast (are the baselines distinct here?) ===")
    for k in rows[0]["agree"]:
        pr = float(np.mean([r["agree"][k]["pearson"] for r in rows]))
        rl = float(np.mean([r["agree"][k]["rel_l2"] for r in rows]))
        print(f"  {k:>14}  pearson={pr:+.4f}  rel_L2={rl:.4f}")

    print("\n=== coalition-specific effect under native scoring, three metrics ===")
    for lab, key in (("raw faithfulness", "shapley"), ("z vs ordering null", "z"),
                     ("exact advantage", "advantage")):
        d = [r["faith"]["native"]["native"][key] - r["faith"]["mean"]["native"][key]
             for r in rows]
        dm, ci = float(np.mean(d)), boot_ci(d)
        print(f"  {lab:>20}: {dm:+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}]"
              f"{'   <- excludes 0' if (ci[0] > 0 or ci[1] < 0) else '   <- includes 0'}")
    out["summary"] = summ
    print("\n  Moirai 30 players (measured earlier): raw +0.3772, z +2.04 [+0.94,+3.25]")
    print("  MOMENT  6 players (measured earlier): raw -0.0061, coalition-specific ~0")
    print("  If this run sits with MOMENT, the scope condition is about the player set.")
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {a.out}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="../results/results_moirai_univariate.json")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    run(a)
