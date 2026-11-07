#!/usr/bin/env python
"""
realdata_recompute.py -- regenerate every number Section 4.5 states, from the archive.

WHY.  The manuscript's real-data paragraph gives native-vs-mean faithfulness as
0.759 vs 0.592 (wastewater) and 0.479 vs 0.386 (influenza), with cluster bootstrap
intervals of 0.141--0.193 and 0.053--0.132, and covariate shares of 10.4--20.9%.
None of those eight values matches results_realdata_wbe.json or
results_realdata_flu.json, which are the outputs of the scripts that produced the
section's figures.  Their origin could not be established.

Rather than defend numbers with no archived source, this script recomputes all of
them from the stored per-window records and writes them to a single results file,
so that every figure quoted in Section 4.5 has a named source.

The cluster bootstrap resamples CLUSTERS, not windows: rolling-origin windows from
one location are not independent, and resampling them individually would understate
the interval.  A naive window-level interval is reported alongside it to show the
size of that difference -- and, for wastewater, the cluster count is 4, which is few
enough that the interval is coarse and the script says so.

The covariate share is the fraction of total absolute attribution on non-target
rows of the stored (variate x lag) map.  Its chance level is not zero: with V
variates, (V-1)/V of the cells belong to covariates, so an attribution with no
covariate signal still puts that share there.  Both are reported together.

Reads only archived JSON.  No model, no GPU.
"""
import argparse, json, os
import numpy as np

DOMAINS = [
    {"name": "wastewater", "file": "results_realdata_wbe.json",
     "cluster_key": "loc", "map_key": "attribution_map", "cluster_name": "location"},
    {"name": "influenza", "file": "results_realdata_flu.json",
     "cluster_key": "iso", "map_key": "attribution_map_varxblock", "cluster_name": "country"},
]


def cluster_boot(diff, labels, B, seed=0):
    """Resample whole clusters with replacement; mean of the pooled difference."""
    rng = np.random.default_rng(seed)
    uniq = sorted(set(labels))
    idx = {c: np.where(np.array(labels) == c)[0] for c in uniq}
    out = np.empty(B)
    for b in range(B):
        pick = rng.choice(len(uniq), len(uniq), replace=True)
        sel = np.concatenate([idx[uniq[i]] for i in pick])
        out[b] = diff[sel].mean()
    return out


def naive_boot(diff, B, seed=1):
    rng = np.random.default_rng(seed)
    return rng.choice(diff, (B, len(diff)), replace=True).mean(1)


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def run(a):
    out = {"source": "archived per-window records; no model was run", "domains": {}}
    for D in DOMAINS:
        p = os.path.join(a.results, D["file"])
        d = json.load(open(p))
        pw = d["per_window"]
        nat = np.array([w["native"] for w in pw], float)
        men = np.array([w["mean"] for w in pw], float)
        rnd = np.array([w["random"] for w in pw], float)
        lab = [w[D["cluster_key"]] for w in pw]
        diff = nat - men
        nclust = len(set(lab))

        # stored summary vs recomputed window mean -- these must agree
        agree = {k: {"stored": float(d[k]), "recomputed": float(v.mean()),
                     "abs_diff": abs(float(d[k]) - float(v.mean()))}
                 for k, v in (("faith_native", nat), ("faith_mean", men),
                              ("faith_random", rnd))}

        cb = cluster_boot(diff, lab, a.B)
        nb = naive_boot(diff, a.B)
        dz = float(diff.mean() / (diff.std(ddof=1) + 1e-12))

        M = np.array(d[D["map_key"]], float)
        V = M.shape[0]
        share = float(M[1:].sum() / M.sum())
        chance = (V - 1) / V

        rec = {
            "file": D["file"], "n_windows": len(pw),
            "n_clusters": nclust, "clusters": sorted(set(lab)),
            "cluster_unit": D["cluster_name"],
            "faith_native": float(nat.mean()), "faith_mean": float(men.mean()),
            "faith_random": float(rnd.mean()),
            "native_minus_mean": float(diff.mean()),
            "cluster_bootstrap_ci95": ci(cb),
            "window_bootstrap_ci95": ci(nb),
            "cohens_d_paired": dz,
            "cohens_d_stored": float(d.get("cohens_d_native_vs_mean", float("nan"))),
            "covariate_share": share,
            "covariate_share_chance": chance,
            "n_variates": int(V), "n_cells": int(M.size),
            "stored_vs_recomputed": agree,
        }
        out["domains"][D["name"]] = rec

        print(f"=== {D['name']}  ({D['file']}, {len(pw)} windows, "
              f"{nclust} {D['cluster_name']} clusters) ===")
        bad = [k for k, v in agree.items() if v["abs_diff"] > 5e-4]
        print(f"  stored summary vs window mean: "
              f"{'all agree' if not bad else 'MISMATCH in ' + ', '.join(bad)}")
        print(f"  native {nat.mean():.4f}   mean {men.mean():.4f}   "
              f"random {rnd.mean():.4f}")
        print(f"  native - mean = {diff.mean():+.4f}")
        print(f"    cluster bootstrap 95% CI [{ci(cb)[0]:+.4f}, {ci(cb)[1]:+.4f}]"
              f"   (width {ci(cb)[1]-ci(cb)[0]:.4f})")
        print(f"    window  bootstrap 95% CI [{ci(nb)[0]:+.4f}, {ci(nb)[1]:+.4f}]"
              f"   (width {ci(nb)[1]-ci(nb)[0]:.4f})")
        if nclust < 8:
            print(f"    NOTE: {nclust} clusters is few; this interval is coarse and the "
                  f"manuscript should say so.")
        print(f"  Cohen's d (paired) {dz:+.4f}   [stored {rec['cohens_d_stored']:+.4f}]")
        print(f"  covariate share {share*100:.2f}%   "
              f"(chance {chance*100:.1f}% = {V-1} of {V} variates, "
              f"{M.size - M.shape[1]} of {M.size} cells)")
        print()

    lo = min(r["covariate_share"] for r in out["domains"].values())
    hi = max(r["covariate_share"] for r in out["domains"].values())
    out["covariate_share_range_pct"] = [lo * 100, hi * 100]
    print(f"=== replaces the manuscript's figures ===")
    print(f"  covariate share range : {lo*100:.1f}--{hi*100:.1f}%"
          f"   (manuscript says 10.4--20.9%)")
    for n, r in out["domains"].items():
        print(f"  {n:>11}: {r['faith_native']:.3f} vs {r['faith_mean']:.3f}, "
              f"cluster CI [{r['cluster_bootstrap_ci95'][0]:.3f}, "
              f"{r['cluster_bootstrap_ci95'][1]:.3f}]")
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="../results")
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--out", default="../results/results_realdata_section45.json")
    run(ap.parse_args())
