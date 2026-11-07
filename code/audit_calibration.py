#!/usr/bin/env python
"""
audit_calibration.py -- what does a covariate share of 10-21% actually mean?

Reviewer 2 comment 3 accepts the real-data sections as descriptive audits.  The
sharper question they invite is one the submitted paper never answers: what is
the audit's DETECTION POWER?  Section 4.5 reports covariate attribution shares
of 10.4-20.9% and reads them as disclosure of covariate use.  But comment 1's
follow-up work showed that the zero-shot forecaster does not recover planted
covariate cells at all, so a low measured share is consistent with two very
different states of the world:

    (a) the model genuinely makes little use of covariates, or
    (b) the audit cannot detect covariate use even when it is present.

These are separable, because the oracle forecasters of pos_control.py have a
covariate contribution that is known exactly and can be dialled continuously.
This script sweeps the covariate coefficients from zero upward and records what
the audit reports, producing a calibration curve: true covariate strength on one
axis, measured covariate share on the other.  Two anchors bound it --- an oracle
that provably ignores covariates, and one that uses nothing else.

The chance level matters and is easy to miss.  Of the 30 player cells, 24 belong
to covariates, so an attribution with no covariate signal whatsoever still puts
80% of its mass there if the magnitudes are exchangeable across cells.  A
measured share of 10-21% is therefore far BELOW chance, not a small positive
reading, and the sign of that comparison is what the manuscript should state.

The coefficients are set by assigning pos_control's module-level G1/G2, which
make_oracle reads at call time; the oracle implementation itself is untouched, so
every point on the curve is produced by the same code as the published control.

CPU only.

CAVEAT, to be resolved before this is cited: this script measures the covariate
share as the fraction of total |phi| mass on covariate cells.  Whether Section
4.5 computes its 10.4-20.9% the same way has NOT been verified here.  If it uses
a different definition the comparison must be rebuilt, not re-labelled.
"""
import argparse, json, os, sys, time
import numpy as np
import xtsfm_core as C

# The two real-data domains use DIFFERENT grids -- influenza has 4 variates
# (24 cells, 18 of them covariate -> chance 75%) and wastewater has 5
# (30 cells, 24 covariate -> chance 80%).  predict_util and pos_control read the
# grid at import time, so --nvar has to be applied before they are imported.
if "--nvar" in sys.argv:
    _v = int(sys.argv[sys.argv.index("--nvar") + 1])
    C.NVAR, C.COV = _v, _v - 1

import predict_util as P      # noqa: E402  (import order is deliberate)
import pos_control as PC      # noqa: E402

N = PC.N
G1_0, G2_0 = PC.G1, PC.G2          # published values, 1.7 and 1.4


def is_cov_mask():
    return np.array([P.cells_of_player(p)[0] != 0 for p in range(N)])


def cov_share(phi, mask):
    a = np.abs(np.asarray(phi, float))
    t = a.sum()
    return float(a[mask].sum() / t) if t > 0 else float("nan")


def shuffle_null(phi, mask, rng, B=2000):
    """Chance share with the SAME magnitudes, reassigned across cells."""
    a = np.abs(np.asarray(phi, float))
    return float(np.mean([cov_share(rng.permutation(a), mask) for _ in range(B)]))


def run(a):
    mask = is_cov_mask()
    print(f"grid: {C.NVAR} variates x {C.NBLOCK} blocks = {N} cells")
    print(f"covariate cells: {int(mask.sum())}/{N} "
          f"-> exchangeable-magnitude chance share = {mask.mean()*100:.1f}%\n", flush=True)

    scales = [float(x) for x in a.scales.split(",")]
    out = {"config": vars(a), "chance_cell_fraction": float(mask.mean()),
           "points": [], "anchors": {}}
    t0 = time.time()

    def measure(kind, g, label):
        PC.G1, PC.G2 = G1_0 * g, G2_0 * g
        f = PC.make_oracle(kind)
        shares, nulls = [], []
        for s in range(a.seeds):
            y, X, _ = C.generate_series(s)
            phi = PC.shapley_oracle(f, y, X, "mean",
                                    np.random.default_rng(7), a.m_perm)
            shares.append(cov_share(phi, mask))
            nulls.append(shuffle_null(phi, mask, np.random.default_rng(100 + s)))
        m, ci = float(np.mean(shares)), PC.boot_ci(shares)
        print(f"  {label:>22}  share={m*100:6.2f}% "
              f"[{ci[0]*100:5.2f},{ci[1]*100:5.2f}]  "
              f"shuffle-null={np.mean(nulls)*100:5.1f}%  ({time.time()-t0:.0f}s)",
              flush=True)
        return {"label": label, "kind": kind, "g": g,
                "G1": PC.G1, "G2": PC.G2,
                "share": m, "ci95": [ci[0], ci[1]],
                "shuffle_null": float(np.mean(nulls)),
                "per_seed": shares}

    print("=== anchors ===")
    out["anchors"]["target_only"] = measure("target_only", 1.0,
                                            "target_only (truth 0%)")
    out["anchors"]["cov_only"] = measure("cov_only", 1.0,
                                         "cov_only (truth 100%)")

    print("\n=== calibration sweep: full oracle, covariate coefficients x g ===")
    for g in scales:
        out["points"].append(measure("full", g, f"full, g={g:g} "
                                     f"(G1={G1_0*g:.2f},G2={G2_0*g:.2f})"))

    PC.G1, PC.G2 = G1_0, G2_0          # restore

    base = out["points"][0] if out["points"] and out["points"][0]["g"] == 0 else None
    print("\n=== detection floor ===")
    if base is None:
        print("  (include g=0 in --scales to establish the floor)")
    else:
        lo, hi = base["ci95"]
        floor = None
        for p in out["points"][1:]:
            if p["ci95"][0] > hi or p["ci95"][1] < lo:
                floor = p; break
        if floor:
            print(f"  g=0 share {base['share']*100:.2f}% "
                  f"[{lo*100:.2f},{hi*100:.2f}]")
            print(f"  first separated point: g={floor['g']:g} "
                  f"(G1={floor['G1']:.2f}, G2={floor['G2']:.2f}) "
                  f"share={floor['share']*100:.2f}% "
                  f"[{floor['ci95'][0]*100:.2f},{floor['ci95'][1]*100:.2f}]")
            print("  -> the audit separates covariate use from no covariate use "
                  "at and above this strength.")
        else:
            print("  no sweep point separates from g=0: the audit does NOT "
                  "detect covariate use at any tested strength.")
            print("  -> Section 4.5 could not then be read as disclosing covariate use.")

    print("\n=== placing the real-data reading ===")
    print(f"  chance (exchangeable magnitudes)      : {mask.mean()*100:.1f}%")
    print(f"  oracle that provably ignores covariates: "
          f"{out['anchors']['target_only']['share']*100:.2f}%")
    print(f"  oracle that uses only covariates       : "
          f"{out['anchors']['cov_only']['share']*100:.2f}%")
    print(f"  reported in Section 4.5                : {a.real_lo}-{a.real_hi}%")
    print("  (see the CAVEAT in this file's docstring before citing the comparison)")

    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"\nwrote {a.out}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--nvar", type=int, default=5,
                    help="variates in the grid: 5 = wastewater, 4 = influenza")
    ap.add_argument("--m_perm", type=int, default=128)
    ap.add_argument("--scales", default="0,0.1,0.25,0.5,1,2")
    ap.add_argument("--real_lo", type=float, default=10.4)
    ap.add_argument("--real_hi", type=float, default=20.9)
    ap.add_argument("--out", default="../results/results_audit_calibration.json")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    run(a)
