#!/usr/bin/env python
"""
moirai_null.py -- the ordering null for the MAIN (Moirai) experiments.

WHY.  circularity_check.py reports faithfulness under four removal operators and
reads the native operator's higher value as matched-operator inflation.  But each
operator sets its own ACHIEVABLE RANGE: in the MOMENT test the best of all 720
orderings scored 0.656 under `native` and 0.206 under `shuffle`, a 3.2x spread.
A raw faithfulness level is therefore not comparable across operators, and the
native-vs-neutral gap can be operator scale rather than attribution quality.

The repo's `random` method is the right control but uses ONE fixed draw
(default_rng(1), identical for every seed), so it gives a single ordering, not a
null distribution.  This script estimates the distribution properly.

WHAT.  For every (seed, operator) it draws R random orderings of the 30 players,
scores each with the repo's own faithfulness functional, and reports

    z = (faith(phi-ordering) - null_mean) / null_std

which IS comparable across operators.  N=30 makes exact enumeration impossible
(30! orderings, 2^30 coalition values), unlike the 6-player MOMENT case.

EXACTNESS.  Faithfulness is computed through circularity_check.remove_batch and
predict_util.predict -- the published code paths.  The phi-ordering states are
placed FIRST in the batch at positions m=0..30, exactly where faith_op puts
them, so the position-seeded `noise` operator draws the same values as the
published run.  --verify checks this against circularity_check.faith_op directly.

The `random` method is kept as a built-in control: its z must come out near 0,
otherwise the null itself is wrong.
"""
import argparse, json, os, time
import numpy as np
import xtsfm_core as C, predict_util as P, circularity_check as CC

DETERM = ("interp", "carry", "cond_mean")      # neutral operators free of RNG
STOCH = ("noise", "shuffle")


def removal(y, X, states, op):
    """Published remove_batch, extended only for shuffle/cond_mean."""
    if op in ("native", "mean", "zero", "interp", "noise", "carry"):
        return CC.remove_batch(y, X, states, op)
    import extra_operators as EO
    return EO.remove_batch_ext(y, X, states, op)


def prefix_states(order, n):
    """[prefix_1 .. prefix_n]; the empty state is shared and added by the caller."""
    out, s = [], np.zeros(n, bool)
    for k in range(n):
        s = s.copy(); s[order[k]] = True; out.append(s)
    return out


def faith_from_vals(v_empty, v_prefix):
    return float(np.abs(np.asarray(v_prefix) - v_empty).mean())


def boot_ci(x, B=10000, seed=0):
    r = np.random.default_rng(seed); x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return [float("nan")] * 2
    m = r.choice(x, (B, len(x)), replace=True).mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def run(a):
    mf = C.make_forecaster(device=a.device)
    n = C.NVAR * C.NBLOCK
    ops = [o.strip() for o in a.ops.split(",") if o.strip()]
    methods = {
        "native_shap": lambda y, X: P.shapley_perm(mf, y, X, "native", n,
                                                   np.random.default_rng(7), m_perm=a.m_perm),
        "mean_shap":   lambda y, X: P.shapley_perm(mf, y, X, "mean", n,
                                                   np.random.default_rng(7), m_perm=a.m_perm),
        "random":      lambda y, X: np.random.default_rng(1).normal(size=n),
    }
    out = {"config": vars(a), "n_players": n, "per_seed": []}
    t0 = time.time()

    for s in range(a.seeds):
        y, X, _ = C.generate_series(s)
        phis = {m: fn(y, X) for m, fn in methods.items()}
        orders = {m: tuple(np.argsort(-np.abs(phis[m]))) for m in methods}
        rng = np.random.default_rng(10_000 + s)
        null_orders = [tuple(rng.permutation(n)) for _ in range(a.R)]

        rec = {"seed": s, "by_op": {}}
        for op in ops:
            # batch layout: [empty] + phi-orderings + null orderings.
            # native_shap occupies m=1..30, exactly as in faith_op.
            states = [np.zeros(n, bool)]
            for m in methods:
                states += prefix_states(orders[m], n)
            for o in null_orders:
                states += prefix_states(o, n)
            PT, PF, OT, OF = removal(y, X, states, op)
            v = np.asarray(P.predict(mf, PT, PF, OT, OF), float)
            if not np.isfinite(v).all():
                raise RuntimeError(f"non-finite prediction under op='{op}' "
                                   f"({int((~np.isfinite(v)).sum())}/{len(v)} states)")
            v0, i = v[0], 1
            f_m = {}
            for m in methods:
                f_m[m] = faith_from_vals(v0, v[i:i + n]); i += n
            nl = np.array([faith_from_vals(v0, v[i + j * n:i + (j + 1) * n])
                           for j in range(a.R)], float)
            nm, sd = float(nl.mean()), float(nl.std(ddof=1))

            rec["by_op"][op] = {"null_mean": nm, "null_sd": sd,
                                "null_max_sampled": float(nl.max()),
                                "null_min_sampled": float(nl.min()), "R": a.R}
            for m in methods:
                rec["by_op"][op][m] = {
                    "faith": f_m[m],
                    "z": float((f_m[m] - nm) / sd) if sd > 0 else float("nan"),
                    "pctile": float((nl < f_m[m]).mean() * 100.0),
                }

            if a.verify and s == 0:
                ref = CC.faith_op(mf, y, X, phis["native_shap"], op)
                d = abs(ref - f_m["native_shap"])
                rec["by_op"][op]["verify_abs_diff_vs_faith_op"] = float(d)
                print(f"  [verify] {op:>10}: faith_op={ref:.10f} "
                      f"batched={f_m['native_shap']:.10f} diff={d:.2e}"
                      f"{'  OK' if d < 1e-9 else '  <-- MISMATCH'}", flush=True)

        out["per_seed"].append(rec)
        nsz = rec["by_op"][ops[0]]["native_shap"]["z"]
        rsz = rec["by_op"][ops[0]]["random"]["z"]
        print(f"seed {s+1}/{a.seeds}  {ops[0]}: native_shap z={nsz:+.2f} "
              f"random z={rsz:+.2f}  ({time.time()-t0:.0f}s)", flush=True)
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)

    rows = out["per_seed"]
    print(f"\n=== faithfulness vs a {a.R}-ordering null, {a.seeds} seeds, n={n} players ===")
    print(f"{'op':>10} {'method':>12} {'faith':>8} {'null_mean':>10} {'null_sd':>8} "
          f"{'pctile':>7} {'z [95% CI]':>22}")
    summ = {}
    for op in ops:
        summ[op] = {}
        star = "*" if op in STOCH else ""
        for m in methods:
            g = lambda k: float(np.mean([r["by_op"][op][m][k] for r in rows]))
            zs = [r["by_op"][op][m]["z"] for r in rows]
            zm, zci = float(np.mean(zs)), boot_ci(zs)
            summ[op][m] = {"faith": g("faith"), "z": zm, "z_ci95": zci,
                           "pctile": g("pctile")}
            summ[op]["null_mean"] = float(np.mean([r["by_op"][op]["null_mean"] for r in rows]))
            summ[op]["null_sd"] = float(np.mean([r["by_op"][op]["null_sd"] for r in rows]))
            print(f"{op+star:>10} {m:>12} {g('faith'):>8.4f} {summ[op]['null_mean']:>10.4f} "
                  f"{summ[op]['null_sd']:>8.4f} {g('pctile'):>6.1f}% "
                  f"  {zm:+.2f} [{zci[0]:+.2f},{zci[1]:+.2f}]")
    out["summary"] = summ

    print("\n=== control: the repo's `random` method ===")
    rz = [summ[op]["random"]["z"] for op in ops]
    print(f"  mean z across operators = {float(np.mean(rz)):+.3f}  (must be near 0; "
          f"a fixed draw, so one ordering, not a distribution)")

    det = [o for o in DETERM if o in ops]
    if "native" in ops and det:
        print("\n=== verdict: is the native operator's gap attribution quality or scale? ===")
        for m in ("native_shap", "mean_shap"):
            d = [r["by_op"]["native"][m]["z"] -
                 float(np.mean([r["by_op"][o][m]["z"] for o in det])) for r in rows]
            dm, dci = float(np.mean(d)), boot_ci(d, seed=1)
            zn = summ["native"][m]["z"]
            zd = float(np.mean([summ[o][m]["z"] for o in det]))
            verdict = ("native rewards it MORE -> matched-operator effect survives"
                       if dci[0] > 0 else
                       "native rewards it LESS" if dci[1] < 0 else
                       "CI includes 0 -> NOT shown to be attribution quality")
            print(f"  {m:>12}: z(native)={zn:+.2f}  z(neutral,determ)={zd:+.2f}  "
                  f"diff={dm:+.2f} [{dci[0]:+.2f},{dci[1]:+.2f}]")
            print(f"{'':>16}{verdict}")
        d = [r["by_op"]["native"]["native_shap"]["z"] - r["by_op"]["native"]["mean_shap"]["z"]
             for r in rows]
        dm, dci = float(np.mean(d)), boot_ci(d, seed=2)
        print(f"\n  coalition-specific, under native scoring: "
              f"z(native_shap)-z(mean_shap) = {dm:+.2f} [{dci[0]:+.2f},{dci[1]:+.2f}]")
        print("    circularity requires this to be > 0.")
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {a.out}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--R", type=int, default=100, help="random orderings per (seed, op)")
    ap.add_argument("--m_perm", type=int, default=48, help="match the published runs")
    ap.add_argument("--ops", default="native,interp,noise,carry,cond_mean")
    ap.add_argument("--verify", action="store_true",
                    help="cross-check seed 0 against circularity_check.faith_op")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="../results/results_moirai_null.json")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    run(a)
