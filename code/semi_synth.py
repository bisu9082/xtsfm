#!/usr/bin/env python
"""
semi_synth.py -- R2-1 (covariate-necessary benchmark + attribution recovery)
                 and R2-2b (interaction residual epsilon), one pass.

Reviewer 2 comment 1: ground-truth rank correlation of about 0.2 weakens claims
about mechanistic recovery.

Diagnosis from xtsfm_core.generate_series: covariates are random walks and y
carries a 0.4 AR term, so X[i-lag] is largely recoverable from y's own recent
history.  A zero-shot forecaster can predict y without reading the covariate
channel, and an honest attribution reports that.  This script reproduces the
published regime and then sweeps covariate necessity, so recovery can be read
as a function of how much the model actually needs the exogenous axis.

Outputs results_semisynth.json (written incrementally).
"""
import argparse, json, os, time
import numpy as np
from scipy import stats
import xtsfm_core as C, predict_util as P, circularity_check as CC, baselines as B

NB, NV, TC, PA = C.NBLOCK, C.NVAR, C.T_CTX, C.PATCH
N = NV * NB


# ---------- player-order helpers (derived, never assumed) ----------
def _block_of(p):
    v, ts = P.cells_of_player(p)
    return v, int(list(ts)[0]) // PA


def truth_from_spec(spec):
    """spec: [(variate, lag), ...] -> flat length-N indicator in phi's order."""
    want = {(v, (TC - lag) // PA) for v, lag in spec}
    return np.array([1.0 if _block_of(p) in want else 0.0 for p in range(N)])


def truth_from_matrix(trm):
    """(NVAR, NBLOCK) matrix -> flat length-N indicator in phi's order."""
    return np.array([float(trm[_block_of(p)]) for p in range(N)])


# ---------- data generating processes ----------
def gen_published(seed):
    y, X, trm = C.generate_series(seed)
    return y, X, truth_from_matrix(trm)


def gen_semi(seed, ar, persist, g1, g2, lag1=2, lag2=10, season_amp=0.6, sd=0.3):
    """AR(1) covariates with coefficient `persist`; `ar` is y's own AR weight.
    persist -> 1 reproduces the random-walk covariates of the published DGP;
    lower persist makes X[i-lag] less recoverable from y's history, so the
    covariate channel has to be read."""
    T = TC + 1
    rng = np.random.default_rng(seed)
    t = np.arange(T); season = np.sin(2 * np.pi * t / 52.0)
    X = np.zeros((T, C.COV))
    for j in range(C.COV):
        e = rng.normal(0, 1, T); x = np.zeros(T)
        for i in range(1, T):
            x[i] = persist * x[i - 1] + e[i]
        X[:, j] = (x - x.mean()) / (x.std() + 1e-8)
    y = np.zeros(T)
    for i in range(T):
        a = ar * y[i - 1] if i >= 1 else 0.0
        d1 = g1 * X[i - lag1, 0] if i >= lag1 else 0.0
        d2 = g2 * X[i - lag2, 1] if i >= lag2 else 0.0
        y[i] = a + d1 + d2 + season_amp * season[i] + rng.normal(0, sd)
    y = (y - y[:TC].mean()) / (y[:TC].std() + 1e-8)
    spec = [(1, lag1), (2, lag2)] + ([(0, 1)] if ar > 0 else [])
    return y[:TC], X[:TC], truth_from_spec(spec)


REGIMES = {
    # name        ar   persist  g1   g2
    "published": None,                      # calls C.generate_series verbatim
    "mid":       dict(ar=0.20, persist=0.60, g1=2.2, g2=1.8),
    "cov_nec":   dict(ar=0.00, persist=0.30, g1=2.5, g2=2.0),
}


# ---------- metrics ----------
def recovery(phi, tr):
    a = np.abs(np.asarray(phi, float))
    rho = float(stats.spearmanr(a, tr).statistic)
    k = int(tr.sum())
    top = set(np.argsort(-a)[:k].tolist())
    prec = len(top & set(np.where(tr > 0)[0].tolist())) / max(k, 1)
    pos, neg = a[tr > 0], a[tr == 0]
    auc = float(np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg]))
    return rho, float(prec), auc


def epsilon(mf, y, X, phi, op):
    """Interaction residual: largest gap between the actual prefix-deletion
    effect and the sum of the corresponding single-cell effects, both under `op`.
    One batched forward over 1 + N + N states."""
    order = np.argsort(-np.abs(np.asarray(phi, float)))
    states = [np.zeros(N, bool)]
    for i in order:
        s = np.zeros(N, bool); s[i] = True; states.append(s)
    s = np.zeros(N, bool)
    for k in range(N):
        s = s.copy(); s[order[k]] = True; states.append(s)
    PT, PF, OT, OF = CC.remove_batch(y, X, states, op)
    v = np.asarray(P.predict(mf, PT, PF, OT, OF), float)
    base = v[0]
    d_single = base - v[1:1 + N]
    pref = base - v[1 + N:1 + 2 * N]
    cum = np.cumsum(d_single)
    gap = np.abs(pref - cum)
    # raw curves are stored so any derived statistic can be recomputed offline
    # without re-running the model.
    return dict(eps_max=float(gap.max()),
                eps_mean=float(gap.mean()),
                max_prefix_effect=float(np.abs(pref).max()),
                mean_abs_prefix=float(np.abs(pref).mean()),
                order=[int(i) for i in order],
                pref=[float(z) for z in pref],
                cum=[float(z) for z in cum])


def boot_ci(x, B=10000, seed=0):
    r = np.random.default_rng(seed); x = np.asarray(x, float)
    if len(x) < 2: return [float("nan")] * 2
    m = r.choice(x, (B, len(x)), replace=True).mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def cohen_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2: return float("nan")
    s = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) /
                (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / (s + 1e-12))


# ---------- main ----------
def run(a):
    mf = C.make_forecaster(device=a.device)
    neutral = ["interp", "noise", "carry"]
    out = {"config": vars(a), "per_seed": {}, "summary": {}}
    t0 = time.time()

    for rname in a.regimes.split(","):
        rname = rname.strip()
        if rname not in REGIMES:
            raise SystemExit(f"unknown regime {rname}; choose from {list(REGIMES)}")
        rows = []
        for s in range(a.seeds):
            if rname == "published":
                y, X, tr = gen_published(s)
            else:
                y, X, tr = gen_semi(s, **REGIMES[rname])

            rec, eps, faith = {}, {}, {}
            for mode in ("native", "mean", "zero"):
                phi = (CC.zero_shap(mf, y, X, N, np.random.default_rng(7), a.m_perm)
                       if mode == "zero" else
                       P.shapley_perm(mf, y, X, mode, N, np.random.default_rng(7),
                                      m_perm=a.m_perm))
                rho, prec, auc = recovery(phi, tr)
                rec[mode] = dict(spearman=rho, prec_at_k=prec, auroc=auc)
                eps[mode] = epsilon(mf, y, X, phi, mode)
                faith[mode] = {op: float(CC.faith_op(mf, y, X, phi, op))
                               for op in neutral}
            for mname, fn in (("grad_input", B.grad_input),
                              ("IG", lambda m, yy, xx: B.integrated_gradients(m, yy, xx, steps=a.ig_steps)),
                              ("occlusion", B.occlusion)):
                phi = fn(mf, y, X)
                rho, prec, auc = recovery(phi, tr)
                rec[mname] = dict(spearman=rho, prec_at_k=prec, auroc=auc)
                faith[mname] = {op: float(CC.faith_op(mf, y, X, phi, op))
                                for op in neutral}

            rneut = {m: float(np.mean(list(d.values()))) for m, d in faith.items()}
            rows.append(dict(seed=s, n_true=int(tr.sum()), recovery=rec,
                             epsilon=eps, faith_neutral=faith,
                             robust=rneut,
                             robust_spread=float(max(rneut.values()) - min(rneut.values()))))
            print(f"[{rname}] seed {s+1}/{a.seeds} "
                  f"rho(mean)={rec['mean']['spearman']:+.3f} "
                  f"epsMax={eps['native']['eps_max']:.4f} "
                  f"epsMean={eps['native']['eps_mean']:.4f} "
                  f"spread={rows[-1]['robust_spread']:.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
            out["per_seed"][rname] = rows
            with open(a.out, "w") as f:
                json.dump(out, f, indent=1)

        g = lambda f: [f(r) for r in rows]
        out["summary"][rname] = {
            "spearman_mean_shap": {
                "mean": float(np.mean(g(lambda r: r["recovery"]["mean"]["spearman"]))),
                "ci95": boot_ci(g(lambda r: r["recovery"]["mean"]["spearman"]))},
            "auroc_mean_shap": {
                "mean": float(np.mean(g(lambda r: r["recovery"]["mean"]["auroc"]))),
                "ci95": boot_ci(g(lambda r: r["recovery"]["mean"]["auroc"]))},
            "eps_native_max": {
                "mean": float(np.mean(g(lambda r: r["epsilon"]["native"]["eps_max"]))),
                "ci95": boot_ci(g(lambda r: r["epsilon"]["native"]["eps_max"]))},
            "eps_native_mean": {
                "mean": float(np.mean(g(lambda r: r["epsilon"]["native"]["eps_mean"]))),
                "ci95": boot_ci(g(lambda r: r["epsilon"]["native"]["eps_mean"]))},
            "eps_rel_native": {
                "mean": float(np.mean(g(lambda r: r["epsilon"]["native"]["eps_mean"] /
                                        (r["epsilon"]["native"]["mean_abs_prefix"] + 1e-12)))),
                "ci95": boot_ci(g(lambda r: r["epsilon"]["native"]["eps_mean"] /
                                  (r["epsilon"]["native"]["mean_abs_prefix"] + 1e-12)))},
            "robust_spread": {
                "mean": float(np.mean(g(lambda r: r["robust_spread"]))),
                "ci95": boot_ci(g(lambda r: r["robust_spread"]))},
        }
        sm = out["summary"][rname]
        # like-for-like: both are means over k
        sm["epsMean_vs_spread"] = sm["eps_native_mean"]["mean"] / (sm["robust_spread"]["mean"] + 1e-12)
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)

    names = [r.strip() for r in a.regimes.split(",")]
    if "published" in names:
        base = [r["recovery"]["mean"]["spearman"] for r in out["per_seed"]["published"]]
        for rn in names:
            if rn == "published": continue
            cur = [r["recovery"]["mean"]["spearman"] for r in out["per_seed"][rn]]
            out["summary"][rn]["cohens_d_vs_published"] = cohen_d(cur, base)
            u = stats.mannwhitneyu(cur, base, alternative="greater")
            out["summary"][rn]["mannwhitney_p_greater"] = float(u.pvalue)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)

    print("\n=== summary ===")
    for rn, sm in out["summary"].items():
        print(f"{rn:>10}  rho={sm['spearman_mean_shap']['mean']:+.3f} "
              f"CI{np.round(sm['spearman_mean_shap']['ci95'],3).tolist()}  "
              f"auroc={sm['auroc_mean_shap']['mean']:.3f}  "
              f"epsMean={sm['eps_native_mean']['mean']:.4f}  "
              f"epsRel={sm['eps_rel_native']['mean']:.3f}  "
              f"spread={sm['robust_spread']['mean']:.4f}  "
              f"epsMean/spread={sm['epsMean_vs_spread']:.2f}"
              + (f"  d={sm['cohens_d_vs_published']:+.2f} p={sm['mannwhitney_p_greater']:.3g}"
                 if 'cohens_d_vs_published' in sm else ""))
    print(f"\nwrote {a.out}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--regimes", default="published,mid,cov_nec")
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--m_perm", type=int, default=64)
    ap.add_argument("--ig_steps", type=int, default=6)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="../results/results_semisynth.json")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    run(a)
