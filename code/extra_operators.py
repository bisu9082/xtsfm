#!/usr/bin/env python
"""
extra_operators.py -- Reviewer 2 comment 5.

"Interpolation and carry-forward give nearly identical scores, so the effective
set is close to two operators.  Please add other neutral removals, such as block
shuffle or conditional mean, and test whether the worst-case ranking reversal
remains stable."

Adds the two operators named by the reviewer and re-runs the robustness protocol.
Everything else is the repo's own code: existing operators are delegated to
circularity_check.remove_batch, so only the two new editors are new.

  shuffle    values inside each removed block are permuted (temporal order
             destroyed, marginal distribution preserved)
  cond_mean  removed entries take the mean of the entries that remain in that
             channel (differs from 'mean', which uses the full-series mean
             including the removed entries)

Reports the per-operator table, the effective diversity of the neutral set as a
correlation matrix, and whether the worst-neutral ranking survives the addition.
"""
import argparse, json, os, time
import numpy as np
import xtsfm_core as C, predict_util as P, circularity_check as CC, baselines as B

N = C.NVAR * C.NBLOCK
BASE_OPS = ["native", "interp", "noise", "carry"]
NEW_OPS = ["shuffle", "cond_mean"]
OLD_NEUTRAL = ["interp", "noise", "carry"]
NEW_NEUTRAL = ["interp", "noise", "carry", "shuffle", "cond_mean"]


def remove_batch_ext(y, X, removed_list, op):
    if op in BASE_OPS:
        return CC.remove_batch(y, X, removed_list, op)
    M = len(removed_list)
    PT = np.tile(y[None, :, None], (M, 1, 1)).astype(float)
    PF = np.tile(X[None, :, :], (M, 1, 1)).astype(float)
    OT = np.ones((M, C.T_CTX, 1), bool)
    OF = np.ones((M, C.T_CTX, C.COV), bool)
    for m, removed in enumerate(removed_list):
        remv = {v: [] for v in range(C.NVAR)}
        for p in np.where(removed)[0]:
            v, ts = P.cells_of_player(p)
            remv[v].extend(list(ts))
        for v in range(C.NVAR):
            rt = sorted(set(remv[v]))
            if not rt:
                continue
            col = PT[m, :, 0] if v == 0 else PF[m, :, v - 1]
            if op == "shuffle":
                rng = np.random.default_rng(2000 + m * 131 + v)
                col[rt] = rng.permutation(col[rt])
            elif op == "cond_mean":
                keep = np.setdiff1d(np.arange(C.T_CTX), np.array(rt))
                col[rt] = col[keep].mean() if len(keep) else col.mean()
            else:
                raise ValueError(f"unknown operator {op}")
    return PT, PF, OT, OF


def faith_ext(mf, y, X, phi, op):
    """Same prefix-deletion metric as circularity_check.faith_op."""
    order = np.argsort(-np.abs(np.asarray(phi, float)))
    states = [np.zeros(N, bool)]
    s = np.zeros(N, bool)
    for k in range(N):
        s = s.copy(); s[order[k]] = True; states.append(s)
    PT, PF, OT, OF = remove_batch_ext(y, X, states, op)
    v = np.asarray(P.predict(mf, PT, PF, OT, OF), float)
    return float(np.abs(v - v[0])[1:].mean())


def boot_ci(x, B_=10000, seed=0):
    r = np.random.default_rng(seed); x = np.asarray(x, float)
    if len(x) < 2: return [float("nan")] * 2
    m = r.choice(x, (B_, len(x)), replace=True).mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def run(a):
    mf = C.make_forecaster(device=a.device)
    ops = BASE_OPS + NEW_OPS
    out = {"config": vars(a), "per_seed": [], "summary": {}}
    t0 = time.time()

    for s in range(a.seeds):
        y, X, _ = C.generate_series(s)
        phis = {}
        for mode in ("native", "mean", "zero"):
            key = f"{mode}_shap"
            phis[key] = (CC.zero_shap(mf, y, X, N, np.random.default_rng(7), a.m_perm)
                         if mode == "zero" else
                         P.shapley_perm(mf, y, X, mode, N, np.random.default_rng(7),
                                        m_perm=a.m_perm))
        phis["occlusion"] = B.occlusion(mf, y, X)
        phis["grad_input"] = B.grad_input(mf, y, X)
        phis["IG"] = B.integrated_gradients(mf, y, X, steps=a.ig_steps)
        phis["random"] = np.random.default_rng(100 + s).normal(size=N)

        row = {m: {op: faith_ext(mf, y, X, p, op) for op in ops}
               for m, p in phis.items()}
        out["per_seed"].append({"seed": s, "faith": row})
        print(f"seed {s+1}/{a.seeds}  ({time.time()-t0:.0f}s)", flush=True)
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)

    methods = list(out["per_seed"][0]["faith"].keys())
    per = {m: {op: np.array([r["faith"][m][op] for r in out["per_seed"]])
               for op in ops} for m in methods}

    summ = {}
    for m in methods:
        old = np.mean([per[m][o] for o in OLD_NEUTRAL], axis=0)
        new = np.mean([per[m][o] for o in NEW_NEUTRAL], axis=0)
        w_old = np.min([per[m][o] for o in OLD_NEUTRAL], axis=0)
        w_new = np.min([per[m][o] for o in NEW_NEUTRAL], axis=0)
        summ[m] = {
            "per_operator": {op: float(per[m][op].mean()) for op in ops},
            "neutral_mean_old3": float(old.mean()), "neutral_mean_new5": float(new.mean()),
            "worst_neutral_old3": float(w_old.mean()), "worst_neutral_new5": float(w_new.mean()),
            "worst_neutral_new5_ci": boot_ci(w_new),
        }
    out["summary"] = summ

    # effective diversity of the neutral set
    stacked = {op: np.concatenate([per[m][op] for m in methods]) for op in NEW_NEUTRAL}
    cm = {o1: {o2: float(np.corrcoef(stacked[o1], stacked[o2])[0, 1])
               for o2 in NEW_NEUTRAL} for o1 in NEW_NEUTRAL}
    out["neutral_correlation"] = cm
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)

    print("\n=== per-operator mean faithfulness ===")
    print(f"{'method':>12} " + " ".join(f"{o:>9}" for o in ops))
    for m in methods:
        print(f"{m:>12} " + " ".join(f"{summ[m]['per_operator'][o]:>9.4f}" for o in ops))

    print("\n=== neutral set: 3 operators vs 5 ===")
    print(f"{'method':>12} {'mean3':>8} {'mean5':>8} {'worst3':>8} {'worst5':>8}")
    for m in methods:
        d = summ[m]
        print(f"{m:>12} {d['neutral_mean_old3']:>8.4f} {d['neutral_mean_new5']:>8.4f} "
              f"{d['worst_neutral_old3']:>8.4f} {d['worst_neutral_new5']:>8.4f}")

    r3 = sorted(methods, key=lambda m: -summ[m]["worst_neutral_old3"])
    r5 = sorted(methods, key=lambda m: -summ[m]["worst_neutral_new5"])
    print(f"\nworst-neutral ranking, 3 ops: {r3}")
    print(f"worst-neutral ranking, 5 ops: {r5}")
    print(f"ranking unchanged: {r3 == r5}")

    print("\n=== neutral operator correlation (effective diversity) ===")
    print(f"{'':>10} " + " ".join(f"{o:>9}" for o in NEW_NEUTRAL))
    for o1 in NEW_NEUTRAL:
        print(f"{o1:>10} " + " ".join(f"{cm[o1][o2]:>9.3f}" for o2 in NEW_NEUTRAL))
    print(f"\nwrote {a.out}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--m_perm", type=int, default=64)
    ap.add_argument("--ig_steps", type=int, default=6)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="../results/results_extraops.json")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    run(a)
