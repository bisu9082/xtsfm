#!/usr/bin/env python
"""
moment_contrast.py -- the two controls the first MOMENT run was missing.

(1) COALITION CONTRAST.  moment_circularity.py reported a coalition-specific
    inflation of +0.0117, but that is evidence against circularity only if the
    three coalition operators actually produce DIFFERENT attributions.  The
    input is standardised, so for MOMENT masking, zero-filling and mean-filling
    may be near-identical interventions.  This script measures the agreement
    between the three phi vectors directly.  Near-perfect agreement means the
    design carries no contrast and the test is inconclusive, not negative.

(2) EXACT NULL OVER ORDERINGS.  Faithfulness under the native operator sat
    +0.33 above the neutral operators for EVERY coalition.  That is evidence of
    attribution quality only if a random ordering does worse.  With six players
    all 6! = 720 orderings are enumerable, and every ordering's faithfulness is
    a function of the 2^6 = 64 coalition values, so the EXACT null distribution
    costs no extra forward passes beyond the table itself.

Imports moment_circularity, so the measured object is identical to the main run.

NOTE on `noise` and `shuffle`: moment_circularity.build seeds its RNG from the
position of the state inside the batch, so those two operators are not functions
of the removed set alone.  Here the batch is the fixed 64-subset enumeration, so
the draws are deterministic and reproducible, but they are ONE realisation.  The
deterministic operators (native, interp, carry, cond_mean) carry the argument;
noise and shuffle are marked with * in the output.

Run in the `moment` env.
"""
import argparse, json, os, time
from itertools import combinations, permutations
from math import factorial
import numpy as np, torch
from momentfm import MOMENTPipeline
import moment_circularity as MC

N = MC.N
SUBSETS = [frozenset(c) for r in range(N + 1) for c in combinations(range(N), r)]
IDX = {s: i for i, s in enumerate(SUBSETS)}
FULL = frozenset(range(N))
ALL_ORDERS = list(permutations(range(N)))          # 720
COAL = ("native", "mean", "zero")
NEUTRAL = ("interp", "noise", "carry", "shuffle", "cond_mean")
DETERM = ("interp", "carry", "cond_mean")          # neutral ops free of RNG
OPS = ("native",) + NEUTRAL
STOCH = {"noise", "shuffle"}


def value_table(model, y, op, dev):
    """v indexed by IDX[removed_set], for all 2^N removed-sets, one batch."""
    rem = [np.array([i in S for i in range(N)]) for S in SUBSETS]
    return MC.predict(model, y, rem, op, dev)


def shapley_from_table(v):
    """S ranges over PRESENT sets; its value is v at removed = complement."""
    def val(S):
        return v[IDX[FULL - frozenset(S)]]
    phi = np.zeros(N)
    for i in range(N):
        for S in SUBSETS:
            if i in S:
                continue
            s = len(S)
            w = factorial(s) * factorial(N - s - 1) / factorial(N)
            phi[i] += w * (val(S | {i}) - val(S))
    return phi


def faith_of_order(v, order):
    """Same functional form as moment_circularity.faith, from the table."""
    base = v[IDX[frozenset()]]
    cur, tot = set(), 0.0
    for k in range(N):
        cur = cur | {order[k]}
        tot += abs(v[IDX[frozenset(cur)]] - base)
    return tot / N


def null_curve(v):
    return np.array([faith_of_order(v, o) for o in ALL_ORDERS])


def pear(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")


def spear(a, b):
    r = lambda x: np.argsort(np.argsort(np.asarray(x, float))).astype(float)
    return pear(r(a), r(b))


def boot_ci(x, B=10000, seed=0):
    r = np.random.default_rng(seed); x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return [float("nan")] * 2
    m = r.choice(x, (B, len(x)), replace=True).mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def agg(rows, key, seed=0):
    x = [r[key] for r in rows]
    return float(np.mean(x)), boot_ci(x, seed=seed)


def run(a):
    MC.set_anchor(a.anchor)
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = MOMENTPipeline.from_pretrained(
        a.model, model_kwargs={"task_name": "reconstruction"})
    model.init(); model.eval(); model.to(dev)

    out = {"config": vars(a), "per_seed": []}
    t0 = time.time()
    tables_ops = tuple(dict.fromkeys(COAL + OPS))      # native,mean,zero,interp,...

    for s in range(a.seeds):
        y = MC.gen_y(s)
        tab = {op: value_table(model, y, op, dev) for op in tables_ops}
        phi = {m: shapley_from_table(tab[m]) for m in COAL}
        nulls = {op: null_curve(tab[op]) for op in OPS}

        rec = {"seed": s, "phi": {m: [float(z) for z in phi[m]] for m in COAL},
               "agree": {}, "faith": {}}
        for i in range(len(COAL)):
            for j in range(i + 1, len(COAL)):
                A, B = COAL[i], COAL[j]
                pa, pb = phi[A], phi[B]
                nrm = 0.5 * (np.linalg.norm(pa) + np.linalg.norm(pb))
                rec["agree"][f"{A}~{B}"] = {
                    "pearson": pear(pa, pb), "spearman": spear(pa, pb),
                    "rel_l2": float(np.linalg.norm(pa - pb) / nrm) if nrm > 0 else float("nan"),
                    "same_top1": bool(np.argmax(np.abs(pa)) == np.argmax(np.abs(pb))),
                }
        for m in COAL:
            order = tuple(np.argsort(-np.abs(phi[m])))
            rec["faith"][m] = {}
            for op in OPS:
                f, nl = faith_of_order(tab[op], order), nulls[op]
                best, worst, nmean = float(nl.max()), float(nl.min()), float(nl.mean())
                rec["faith"][m][op] = {
                    "shapley": float(f), "null_mean": nmean,
                    "best": best, "worst": worst,
                    "pctile": float((nl < f).mean() * 100.0),
                    "advantage": float((f - nmean) / (best - nmean)) if best > nmean else float("nan"),
                }
        out["per_seed"].append(rec)
        nn = rec["faith"]["native"]["native"]
        print(f"seed {s+1}/{a.seeds}  native/native adv={nn['advantage']:+.3f} "
              f"pctile={nn['pctile']:.0f}%  phi(nat~mean) r={rec['agree']['native~mean']['pearson']:.4f}"
              f"  ({time.time()-t0:.0f}s)", flush=True)
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)

    rows = out["per_seed"]
    print(f"\n=== anchor={MC.ANCHOR} (observed context surviving a full mask) ===")
    print("\n=== (1) coalition contrast: do the three baselines give different phi? ===")
    print(f"{'pair':>14} {'pearson':>18} {'spearman':>9} {'rel_L2':>9} {'same top-1':>11}")
    for k in rows[0]["agree"]:
        m, ci = agg([r["agree"][k] for r in rows], "pearson")
        sp = float(np.mean([r["agree"][k]["spearman"] for r in rows]))
        rl = float(np.mean([r["agree"][k]["rel_l2"] for r in rows]))
        tp = float(np.mean([r["agree"][k]["same_top1"] for r in rows])) * 100
        print(f"{k:>14}  {m:+.4f} [{ci[0]:+.3f},{ci[1]:+.3f}] {sp:>+9.4f} {rl:>9.4f} {tp:>10.0f}%")
    print("  rel_L2 near 0 and pearson near 1 => the coalition operators are the same")
    print("  intervention here, so the coalition-specific test has no contrast to measure.")

    print("\n=== (2) faithfulness against the EXACT null over all 720 orderings ===")
    print(f"{'coalition':>10} {'op':>10} {'shapley':>9} {'null_mean':>10} {'best':>8} "
          f"{'worst':>8} {'pctile':>7} {'advantage [95% CI]':>24}")
    summ = {}
    for m in COAL:
        summ[m] = {}
        for op in OPS:
            g = lambda k: float(np.mean([r["faith"][m][op][k] for r in rows]))
            adv, aci = agg([r["faith"][m][op] for r in rows], "advantage")
            summ[m][op] = {"shapley": g("shapley"), "null_mean": g("null_mean"),
                           "best": g("best"), "worst": g("worst"),
                           "pctile": g("pctile"), "advantage": adv, "advantage_ci95": aci}
            star = "*" if op in STOCH else " "
            print(f"{m:>10} {op+star:>10} {g('shapley'):>9.4f} {g('null_mean'):>10.4f} "
                  f"{g('best'):>8.4f} {g('worst'):>8.4f} {g('pctile'):>6.1f}% "
                  f"  {adv:+.3f} [{aci[0]:+.3f},{aci[1]:+.3f}]")
    out["summary"] = summ
    print("  advantage = (shapley - null_mean) / (best - null_mean): the share of the")
    print("  achievable gain the attribution captures.  It is comparable ACROSS operators;")
    print("  the raw faithfulness level is not.  * = one RNG realisation (see docstring).")

    print("\n=== verdict ===")
    nat = summ["native"]
    a_nat = nat["native"]["advantage"]
    det = [nat[o]["advantage"] for o in DETERM]
    d_adv = [r["faith"]["native"]["native"]["advantage"]
             - float(np.mean([r["faith"]["native"][o]["advantage"] for o in DETERM]))
             for r in rows]
    dm, dci = float(np.mean(d_adv)), boot_ci(d_adv, seed=1)
    print(f"  native-scored advantage        : {a_nat:+.3f}")
    det_txt = ", ".join("%s=%+.3f" % (o, nat[o]["advantage"]) for o in DETERM)
    print(f"  deterministic-neutral advantage: {float(np.mean(det)):+.3f}  ({det_txt})")
    print(f"  difference                     : {dm:+.3f} [{dci[0]:+.3f},{dci[1]:+.3f}]")
    if dci[0] > 0:
        print("  -> the native operator rewards the matched attribution BEYOND ordering")
        print("     difficulty: inflation is not explained by operator scale alone.")
    elif dci[1] < 0:
        print("  -> the native operator rewards the matched attribution LESS than neutral")
        print("     operators do; the raw +0.33 is operator scale, not attribution quality.")
    else:
        print("  -> CI includes 0: the raw native-vs-neutral gap is NOT shown to be")
        print("     attribution quality rather than operator scale.  Report as such.")
    r_nat = float(np.mean([r["faith"]["native"]["native"]["pctile"] for r in rows]))
    print(f"  native-scored Shapley ordering sits at the {r_nat:.0f}th percentile of 720 orderings")
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {a.out}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--anchor", type=int, default=48)
    ap.add_argument("--model", default="AutonLab/MOMENT-1-small")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="../results/results_moment_contrast.json")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    run(a)
