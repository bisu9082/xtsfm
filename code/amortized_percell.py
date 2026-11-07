#!/usr/bin/env python
"""
amortized_percell.py -- Reviewer 2 comment 6.

"The amortized estimator preserves 97 percent faithfulness but has per-cell
Pearson correlation of 0.23.  Please report top-k overlap, rank correlation, and
worst-cell error, and state clearly when this approximation is safe."

Trains the published estimator by importing amortized.Explainer and
amortized.gen_dataset directly, with the same architecture, optimiser, epochs,
seeds and m_perm, so the object measured here is the one the paper reports.
Adds the three requested per-cell statistics, and additionally scores
faithfulness under NEUTRAL operators: amortized.faith() uses
predict_util.value_fn(..., 'native'), so the published figure was measured under
the matched operator this paper argues against.

amortized.py does not seed torch, and the estimator memorises its 60 training
series (training MSE reaches 0 by epoch 200), so held-out per-cell agreement
depends on the initialisation draw.  --runs repeats the whole train/evaluate
cycle under different torch seeds and reports the distribution rather than one
draw.  The expensive Shapley training set is generated once and reused.
"""
import argparse, json, os, time
import numpy as np, torch
from scipy import stats
import xtsfm_core as C, predict_util as P, circularity_check as CC
import amortized as A

N = C.NVAR * C.NBLOCK
NEUTRAL = ["interp", "noise", "carry"]


def topk_overlap(a, b, k):
    sa = set(np.argsort(-np.abs(a))[:k].tolist())
    sb = set(np.argsort(-np.abs(b))[:k].tolist())
    return len(sa & sb) / k


def boot_ci(x, B=10000, seed=0):
    r = np.random.default_rng(seed); x = np.asarray(x, float)
    if len(x) < 2: return [float("nan")] * 2
    m = r.choice(x, (B, len(x)), replace=True).mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def train_one(Xtr, Ytr, epochs, tseed, verbose=False):
    torch.manual_seed(tseed)
    net = A.Explainer(Xtr.shape[1], N)
    xt, yt = torch.tensor(Xtr), torch.tensor(Ytr)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    lossf = torch.nn.MSELoss()
    for ep in range(epochs):
        opt.zero_grad(); l = lossf(net(xt), yt); l.backward(); opt.step()
        if verbose and ep % 200 == 0:
            print(f"    ep {ep} mse {l.item():.5f}", flush=True)
    net.eval()
    return net


def evaluate(mf, net, a, t0):
    rows = []
    for s in range(a.train, a.train + a.test):
        y, Xc, _ = C.generate_series(s)
        feat = np.concatenate([y, Xc.flatten("F")]).astype(np.float32)
        with torch.no_grad():
            phi_a = net(torch.tensor(feat[None]))[0].numpy()
        phi_f = P.shapley_perm(mf, y, Xc, "native", N,
                               np.random.default_rng(999 + s), m_perm=a.m_perm)
        err = np.abs(phi_a - phi_f)
        scale = np.abs(phi_f).max() + 1e-12
        rows.append(dict(
            seed=s,
            pearson=float(np.corrcoef(phi_a, phi_f)[0, 1]),
            spearman=float(stats.spearmanr(phi_a, phi_f).statistic),
            spearman_abs=float(stats.spearmanr(np.abs(phi_a), np.abs(phi_f)).statistic),
            top3=topk_overlap(phi_a, phi_f, 3),
            top5=topk_overlap(phi_a, phi_f, 5),
            top10=topk_overlap(phi_a, phi_f, 10),
            worst_cell_abs=float(err.max()),
            worst_cell_rel=float(err.max() / scale),
            mean_abs_err=float(err.mean()),
            faith_amortized={op: float(CC.faith_op(mf, y, Xc, phi_a, op))
                             for op in ["native"] + NEUTRAL},
            faith_exact={op: float(CC.faith_op(mf, y, Xc, phi_f, op))
                         for op in ["native"] + NEUTRAL},
        ))
    return rows


def summarise(rows):
    g = lambda k: [r[k] for r in rows]
    fa_n = np.mean([np.mean([r["faith_amortized"][o] for o in NEUTRAL]) for r in rows])
    fe_n = np.mean([np.mean([r["faith_exact"][o] for o in NEUTRAL]) for r in rows])
    fa_nat = np.mean([r["faith_amortized"]["native"] for r in rows])
    fe_nat = np.mean([r["faith_exact"]["native"] for r in rows])
    summ = {k: {"mean": float(np.mean(g(k))), "ci95": boot_ci(g(k))}
            for k in ("pearson", "spearman", "spearman_abs", "top3", "top5", "top10",
                      "worst_cell_abs", "worst_cell_rel", "mean_abs_err")}
    summ["faithfulness"] = {
        "native_amortized": float(fa_nat), "native_exact": float(fe_nat),
        "native_ratio": float(fa_nat / (fe_nat + 1e-12)),
        "neutral_amortized": float(fa_n), "neutral_exact": float(fe_n),
        "neutral_ratio": float(fa_n / (fe_n + 1e-12)),
    }
    return summ


KEYS = ("pearson", "spearman", "spearman_abs", "top3", "top5", "top10",
        "worst_cell_abs", "worst_cell_rel", "mean_abs_err")


def run(a):
    mf = C.make_forecaster(device=a.device)
    t0 = time.time()
    Xtr, Ytr = A.gen_dataset(mf, a.train, N, a.m_perm, seed0=0)
    print(f"trainset {Xtr.shape}  gen {time.time()-t0:.0f}s  "
          f"(generated once, reused across runs)", flush=True)

    runs = []
    for i in range(a.runs):
        tseed = a.torch_seed0 + i
        net = train_one(Xtr, Ytr, a.epochs, tseed, verbose=(i == 0))
        rows = evaluate(mf, net, a, t0)
        sm = summarise(rows)
        runs.append({"torch_seed": tseed, "summary": sm, "per_seed": rows})
        f = sm["faithfulness"]
        print(f"[run {i+1}/{a.runs} tseed={tseed}]  r={sm['pearson']['mean']:+.3f} "
              f"rho={sm['spearman']['mean']:+.3f} top5={sm['top5']['mean']:.2f} "
              f"worstRel={sm['worst_cell_rel']['mean']:.2f}  "
              f"native={100*f['native_ratio']:.1f}% neutral={100*f['neutral_ratio']:.1f}%  "
              f"({time.time()-t0:.0f}s)", flush=True)
        with open(a.out, "w") as fh:
            json.dump({"config": vars(a), "runs": runs}, fh, indent=1)

    across = {k: [r["summary"][k]["mean"] for r in runs] for k in KEYS}
    across["native_ratio"] = [r["summary"]["faithfulness"]["native_ratio"] for r in runs]
    across["neutral_ratio"] = [r["summary"]["faithfulness"]["neutral_ratio"] for r in runs]
    agg = {k: {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v)),
               "ci95": boot_ci(v)} for k, v in across.items()}
    with open(a.out, "w") as fh:
        json.dump({"config": vars(a), "runs": runs, "across_runs": agg}, fh, indent=1)

    print(f"\n=== across {a.runs} initialisations (each = mean over {a.test} held-out series) ===")
    print(f"{'statistic':>16} {'mean':>8} {'min':>8} {'max':>8}   95% CI")
    for k in KEYS + ("native_ratio", "neutral_ratio"):
        d = agg[k]
        print(f"{k:>16} {d['mean']:>+8.3f} {d['min']:>+8.3f} {d['max']:>+8.3f}   "
              f"[{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]")
    print(f"\nwrote {a.out}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=60)
    ap.add_argument("--test", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=600)
    ap.add_argument("--m_perm", type=int, default=48)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--torch_seed0", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="../results/results_amortized_percell.json")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    run(a)
