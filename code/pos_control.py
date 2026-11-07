#!/usr/bin/env python
"""
pos_control.py -- positive / negative control for the attribution pipeline.

Reviewer 2 comment 1 asks whether a ground-truth rank correlation of ~0.2 means
the attribution is failing.  This script separates the two possible causes by
holding everything fixed except the model.

The players, the coalition construction (predict_util.build_inputs) and the
removal operators (circularity_check.remove_batch) are the repo's own code, so
the only thing that changes relative to the Moirai runs is the forecaster.  Each
forecaster is a closed-form linear read-out of the published DGP, so what it uses
is known exactly:

  full         0.4*y[T-1] + 1.7*X[T-2,0] + 1.4*X[T-10,1] + 0.6*season
  target_only  0.4*y[T-1]                                 + 0.6*season
  cov_only                  1.7*X[T-2,0] + 1.4*X[T-10,1]  + 0.6*season

Absence is represented by the channel mean of the observed entries, so these
models expose no trained missingness channel and 'native' coincides with 'mean'
by construction.  CPU only.
"""
import argparse, json, os
import numpy as np
from scipy import stats
import xtsfm_core as C, predict_util as P, circularity_check as CC

NB, NV, TC, PA = C.NBLOCK, C.NVAR, C.T_CTX, C.PATCH
N = NV * NB
AR, G1, G2, LAG1, LAG2, SEA = 0.4, 1.7, 1.4, 2, 10, 0.6   # published DGP


def _block_of(p):
    v, ts = P.cells_of_player(p)
    return v, int(list(ts)[0]) // PA


def truth_flat(trm):
    return np.array([float(trm[_block_of(p)]) for p in range(N)])


def make_oracle(kind):
    season = SEA * np.sin(2 * np.pi * TC / 52.0)

    def f(PT, PF, OT, OF):
        M = PT.shape[0]
        out = np.empty(M)
        for m in range(M):
            yv = PT[m, :, 0].astype(float).copy()
            xv = PF[m, :, :].astype(float).copy()
            om = OT[m, :, 0]
            if not om.all():
                yv = np.where(om, yv, yv[om].mean() if om.any() else 0.0)
            for j in range(xv.shape[1]):
                oj = OF[m, :, j]
                if not oj.all():
                    xv[~oj, j] = xv[oj, j].mean() if oj.any() else 0.0
            v = season
            if kind in ("full", "target_only"):
                v += AR * yv[TC - 1]
            if kind in ("full", "cov_only"):
                v += G1 * xv[TC - LAG1, 0] + G2 * xv[TC - LAG2, 1]
            out[m] = v
        return out
    return f


def shapley_oracle(f, y, X, mode, rng, m_perm):
    """Mirrors predict_util.shapley_perm: n+1 cumulative coalitions per
    permutation, marginal contributions by np.diff."""
    perms = [rng.permutation(N) for _ in range(m_perm)]
    Zs = []
    for perm in perms:
        cur = np.zeros(N, int); Zs.append(cur.copy())
        for k in range(N):
            cur = cur.copy(); cur[perm[k]] = 1; Zs.append(cur.copy())
    PT, PF, OT, OF = P.build_inputs(y, X, np.array(Zs), mode)
    v = f(PT, PF, OT, OF).reshape(m_perm, N + 1)
    phi = np.zeros(N)
    for pi, perm in enumerate(perms):
        marg = np.diff(v[pi])
        for k in range(N):
            phi[perm[k]] += marg[k]
    return phi / m_perm


def faith_oracle(f, y, X, phi, op):
    """Mirrors circularity_check.faith_op."""
    order = np.argsort(-np.abs(phi))
    states = [np.zeros(N, bool)]
    s = np.zeros(N, bool)
    for k in range(N):
        s = s.copy(); s[order[k]] = True; states.append(s)
    PT, PF, OT, OF = CC.remove_batch(y, X, states, op)
    v = f(PT, PF, OT, OF)
    return float(np.abs(v - v[0])[1:].mean())


def recovery(phi, tr):
    a = np.abs(np.asarray(phi, float))
    rho = float(stats.spearmanr(a, tr).statistic)
    k = int(tr.sum())
    top = set(np.argsort(-a)[:k].tolist())
    prec = len(top & set(np.where(tr > 0)[0].tolist())) / max(k, 1)
    pos, neg = a[tr > 0], a[tr == 0]
    auc = float(np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg]))
    return rho, float(prec), auc


def boot_ci(x, B=10000, seed=0):
    r = np.random.default_rng(seed); x = np.asarray(x, float)
    if len(x) < 2: return [float("nan")] * 2
    m = r.choice(x, (B, len(x)), replace=True).mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def run(a):
    neutral = ["interp", "noise", "carry"]
    out = {"config": vars(a), "per_seed": {}, "summary": {}}
    for kind in ("full", "target_only", "cov_only"):
        f = make_oracle(kind)
        rows = []
        for s in range(a.seeds):
            y, X, trm = C.generate_series(s)
            tr = truth_flat(trm)
            rec, faith = {}, {}
            for mode in ("mean", "native"):
                phi = shapley_oracle(f, y, X, mode, np.random.default_rng(7), a.m_perm)
                rho, prec, auc = recovery(phi, tr)
                rec[mode] = dict(spearman=rho, prec_at_k=prec, auroc=auc,
                                 phi=[float(z) for z in phi])
                faith[mode] = {op: faith_oracle(f, y, X, phi, op)
                               for op in neutral + ["native"]}
            rows.append(dict(seed=s, n_true=int(tr.sum()), recovery=rec, faith=faith))
            print(f"[{kind}] seed {s+1}/{a.seeds} "
                  f"rho={rec['mean']['spearman']:+.3f} "
                  f"prec@k={rec['mean']['prec_at_k']:.3f} "
                  f"auroc={rec['mean']['auroc']:.3f}", flush=True)
        out["per_seed"][kind] = rows
        g = lambda key: [r["recovery"]["mean"][key] for r in rows]
        # matched-operator check: native-coalition scored under native vs neutral
        infl = [r["faith"]["native"]["native"] -
                np.mean([r["faith"]["native"][o] for o in neutral]) for r in rows]
        out["summary"][kind] = {
            "spearman": {"mean": float(np.mean(g("spearman"))), "ci95": boot_ci(g("spearman"))},
            "prec_at_k": {"mean": float(np.mean(g("prec_at_k"))), "ci95": boot_ci(g("prec_at_k"))},
            "auroc": {"mean": float(np.mean(g("auroc"))), "ci95": boot_ci(g("auroc"))},
            "native_minus_neutral": {"mean": float(np.mean(infl)), "ci95": boot_ci(infl)},
        }
        with open(a.out, "w") as fh:
            json.dump(out, fh, indent=1)

    print("\n=== summary (published DGP, truth = 3 cells) ===")
    print(f"{'oracle':>12} {'rho':>18} {'prec@3':>18} {'auroc':>18} {'nat-neutral':>14}")
    for k, sm in out["summary"].items():
        q = lambda n: (f"{sm[n]['mean']:+.3f}"
                       f"[{sm[n]['ci95'][0]:+.2f},{sm[n]['ci95'][1]:+.2f}]")
        print(f"{k:>12} {q('spearman'):>18} {q('prec_at_k'):>18} "
              f"{q('auroc'):>18} {sm['native_minus_neutral']['mean']:>+14.4f}")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--m_perm", type=int, default=256)
    ap.add_argument("--out", default="../results/results_poscontrol.json")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    run(a)
