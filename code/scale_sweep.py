#!/usr/bin/env python
"""
scale_sweep.py -- the Moirai capacity sweep, which the repository could not reproduce.

Table 3 and Fig_scalesweep.png report a three-size Moirai sweep (small / base / large,
12 seeds each).  The repository contains no script that varies model size, no stored
output for base or large, and no git history holding either: only
xtsfm_core.make_forecaster carries a `model` argument, and every caller hardcodes small.
Two of the table's three rows therefore had no reproduction path, while the cover letter
claims the results are fully reproducible.

This script supplies the missing path.  It runs the protocol of
circularity_check.run() at a chosen checkpoint and stores per-seed arrays in the same
shape as results_robustness.json, so the three sizes are directly comparable and the
small row can be checked against the already-archived run.

    python scale_sweep.py --table                  # define the columns, verify small
    python scale_sweep.py --model base  --seeds 12
    python scale_sweep.py --model large --seeds 12
    python scale_sweep.py --table                  # rebuild Table 3 from all three

COLUMN DEFINITIONS.  These are inferred from the published small row and must be
confirmed by --table before the GPU runs, not after:

    native-mask (matched)   faithfulness of native-mask Shapley under the native operator
    delta_native-op         that minus the best OTHER coalition baseline (mean / zero)
    native-mask (agnostic)  its faithfulness averaged over interp, noise and carry
    delta_robust            that minus the best other coalition baseline, same averaging

The comparator is the best competing SHAPLEY baseline, not the best method overall:
under neutral averaging the gradient methods score higher than native-mask, so a
best-of-all comparator would make the published +0.011 negative.

Run in the `xtsfm` env.  Uses the published code paths for attribution and scoring.
"""
import argparse, json, os, time
import numpy as np
import xtsfm_core as C, predict_util as P, circularity_check as CC, baselines as B

SIZES = {"small": "Salesforce/moirai-1.1-R-small",
         "base":  "Salesforce/moirai-1.1-R-base",
         "large": "Salesforce/moirai-1.1-R-large"}
NEUTRAL = ("interp", "noise", "carry")
OPS = ("interp", "noise", "carry", "native")
OTHER_SHAP = ("mean_shap", "zero_shap")


def sweep(a):
    ckpt = SIZES[a.model]
    print(f"model: {ckpt}   seeds: {a.seeds}   m_perm: {a.m_perm}", flush=True)
    mf = C.make_forecaster(device=a.device, num_samples=a.num_samples, model=ckpt)
    n = C.NVAR * C.NBLOCK
    methods = {
        "native_shap": lambda y, X: P.shapley_perm(mf, y, X, "native", n,
                                                   np.random.default_rng(7), m_perm=a.m_perm),
        "mean_shap":   lambda y, X: P.shapley_perm(mf, y, X, "mean", n,
                                                   np.random.default_rng(7), m_perm=a.m_perm),
        "zero_shap":   lambda y, X: CC.zero_shap(mf, y, X, n,
                                                 np.random.default_rng(7), a.m_perm),
        "occlusion":   lambda y, X: B.occlusion(mf, y, X),
        "grad_input":  lambda y, X: B.grad_input(mf, y, X),
        "IG":          lambda y, X: B.integrated_gradients(mf, y, X),
        # default_rng(1) exactly as circularity_check.run uses it.  That fixed draw is
        # a defect -- one ordering reused for every seed -- but matching it is what makes
        # these runs comparable with the archived small run; fixing it would require
        # re-running small too, and Table 3 does not use this column.
        "random":      lambda y, X: np.random.default_rng(1).normal(size=n),
    }
    res = {op: {m: [] for m in methods} for op in OPS}
    t0 = time.time()
    for s in range(a.seeds):
        y, X, _ = C.generate_series(s)
        phis = {m: fn(y, X) for m, fn in methods.items()}
        for op in OPS:
            for m in methods:
                res[op][m].append(CC.faith_op(mf, y, X, phis[m], op))
        print(f"  seed {s+1}/{a.seeds}  native/native_shap="
              f"{res['native']['native_shap'][-1]:.4f}  ({time.time()-t0:.0f}s)", flush=True)
        with open(a.out, "w") as fh:
            json.dump(res, fh)
    print(f"wrote {a.out}  ({time.time()-t0:.0f}s)")


def row(res):
    """Table 3 row from a results_robustness-shaped dict."""
    nat = {m: float(np.mean(res["native"][m])) for m in res["native"]}
    neu = {m: float(np.mean([np.mean(res[o][m]) for o in NEUTRAL])) for m in res["native"]}
    best_nat = max(nat[m] for m in OTHER_SHAP)
    best_neu = max(neu[m] for m in OTHER_SHAP)
    return {"native_matched": nat["native_shap"],
            "delta_native_op": nat["native_shap"] - best_nat,
            "native_agnostic": neu["native_shap"],
            "delta_robust": neu["native_shap"] - best_neu,
            "_nat": nat, "_neu": neu}


def _paths(a):
    """The three per-size result files.  They MUST share an m_perm: the published table
    mixed 64 (small) with 48 (base, large), and the apparent monotone attenuation was an
    artefact of that mismatch."""
    d = lambda n: os.path.join(a.results, n)
    return {"small": getattr(a, "small", None) or d("results_robustness.json"),
            "base":  getattr(a, "base", None) or d("results_scale_base.json"),
            "large": getattr(a, "large", None) or d("results_scale_large.json")}


def boot_ci(x, B=10000, seed=0):
    r = np.random.default_rng(seed); x = np.asarray(x, float)
    m = r.choice(x, (B, len(x)), replace=True).mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def per_seed_delta(res, view):
    """Per-seed delta, with the comparator fixed to the baseline that wins on average
    -- the same choice the table makes, so the mean of these equals the table cell.

    view 'native'  : faithfulness under the native operator
    view 'robust'  : faithfulness averaged over interp, noise and carry
    """
    def series(m):
        if view == "native":
            return np.asarray(res["native"][m], float)
        return np.mean([np.asarray(res[o][m], float) for o in NEUTRAL], axis=0)
    nat = series("native_shap")
    comp = max(OTHER_SHAP, key=lambda m: series(m).mean())
    return nat - series(comp), comp


def ci(a):
    """Uncertainty on the capacity sweep.  The three sizes share seeds and data and
    differ only in the checkpoint, so size-to-size comparisons are PAIRED by seed."""
    paths = _paths(a)
    have = {k: json.load(open(v)) for k, v in paths.items() if os.path.exists(v)}
    missing = [k for k in paths if k not in have]
    if missing:
        print(f"  미실행: {', '.join(missing)}"); return
    for view, label, pub in (("native", "delta_native-op", {"small": .340, "base": .278, "large": .119}),
                             ("robust", "delta_robust", {"small": .011, "base": .060, "large": -.036})):
        D = {k: per_seed_delta(v, view) for k, v in have.items()}
        print(f"\n=== {label}: 크기별 (시드 {len(next(iter(D.values()))[0])}개) ===")
        print(f"{'size':>7} {'delta':>8} {'논문':>7} {'95% CI':>22} {'Cohen d':>9} {'비교대상':>11}")
        for si, k in enumerate(("small", "base", "large")):
            d, comp = D[k]
            lo, hi = boot_ci(d, seed=100 + si)   # fixed: str hash is salted per process
            cd = float(d.mean() / (d.std(ddof=1) + 1e-12))
            print(f"{k:>7} {d.mean():>+8.3f} {pub[k]:>+7.3f} "
                  f"[{lo:>+8.3f},{hi:>+8.3f}] {cd:>+9.2f} {comp:>11}")
        print(f"  감쇠 주장 (시드쌍 대응 차이):")
        order = ("small", "base", "large")
        for i in range(len(order) - 1):
            for j in range(i + 1, len(order)):
                a_, b_ = order[i], order[j]
                diff = D[a_][0] - D[b_][0]
                lo, hi = boot_ci(diff, seed=7 + i * 3 + j)
                sep = "분리됨" if (lo > 0 or hi < 0) else "0 포함 -- 미분리"
                print(f"    {a_:>5} - {b_:<5} = {diff.mean():>+7.3f} "
                      f"[{lo:>+7.3f},{hi:>+7.3f}]   {sep}")


def table(a):
    PUB = {"small": (0.780, 0.340, 0.790, 0.011),
           "base":  (0.827, 0.278, 0.819, 0.060),
           "large": (0.816, 0.119, 0.926, -0.036)}
    paths = _paths(a)
    print(f"{'size':>7} {'native(matched)':>18} {'d_native-op':>16} "
          f"{'native(agnostic)':>18} {'d_robust':>14}")
    print(f"{'':>7} {'계산':>9}{'논문':>9} {'계산':>8}{'논문':>8} "
          f"{'계산':>9}{'논문':>9} {'계산':>7}{'논문':>7}")
    any_missing = False
    for sz in ("small", "base", "large"):
        if not os.path.exists(paths[sz]):
            print(f"{sz:>7}   [{os.path.basename(paths[sz])} 없음 -- 미실행]")
            any_missing = True
            continue
        r = row(json.load(open(paths[sz])))
        p = PUB[sz]
        f = lambda c, q: f"{c:>9.3f}{q:>9.3f}" + ("" if abs(round(c, 3) - q) <= 0.0011 else "*")
        print(f"{sz:>7} {f(r['native_matched'],p[0])} "
              f"{r['delta_native_op']:>8.3f}{p[1]:>8.3f}"
              f"{'' if abs(round(r['delta_native_op'],3)-p[1])<=0.0011 else '*'} "
              f"{f(r['native_agnostic'],p[2])} "
              f"{r['delta_robust']:>7.3f}{p[3]:>7.3f}"
              f"{'' if abs(round(r['delta_robust'],3)-p[3])<=0.0011 else '*'}")
    print("\n  * = 논문 값과 불일치. small 행이 전부 일치해야 열 정의가 확정됩니다.")
    if any_missing:
        print("  미실행 크기가 있습니다: --model base / --model large 로 생성하세요.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(SIZES), default=None)
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--m_perm", type=int, default=48)
    ap.add_argument("--num_samples", type=int, default=256)
    ap.add_argument("--device", default=None)
    ap.add_argument("--results", default="../results")
    ap.add_argument("--small", default=None)
    ap.add_argument("--base", default=None)
    ap.add_argument("--large", default=None)
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--ci", action="store_true",
                    help="크기별 신뢰구간과 감쇠 주장의 시드쌍 대응 검정")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.ci:
        ci(a)
    elif a.table:
        table(a)
    elif a.model:
        a.out = a.out or os.path.join(a.results, f"results_scale_{a.model}.json")
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        sweep(a)
    else:
        ap.error("--model 또는 --table 중 하나가 필요합니다")
