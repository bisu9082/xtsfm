#!/usr/bin/env python
"""
fig_scalesweep.py -- regenerate Fig_scalesweep.png from the archived sweep results.

The released repository had no script for this figure, and the figure it replaced
asserted a claim the data do not support once the three rows are computed at the same
permutation budget. The published panel (a) was titled "Circularity shrinks with model
scale" and drew a monotone decline of +0.34, +0.28, +0.12; those rows mixed
m_perm = 64 (small) with m_perm = 48 (base, large). At a uniform budget of 64 the
sequence is +0.339, +0.142, +0.197, and no pairwise difference separates from zero.

What the corrected figure shows instead, and what the data do support: the
matched-operator advantage is positive and resolved at all three scales, while the
operator-agnostic advantage is indistinguishable from zero at all three. That is the
scale-invariant prescription the paper draws, now with intervals rather than a trend.

Error bars are 95% bootstrap intervals over the 12 shared seeds.

    python fig_scalesweep.py --base ../results/results_scale_base64.json \
                             --large ../results/results_scale_large64.json

CPU only; reads archived JSON.
"""
import argparse, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scale_sweep import per_seed_delta, boot_ci, NEUTRAL          # same definitions

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.linewidth": 0.9, "savefig.dpi": 400})
RED, BLUE, INK, MUTE = "#c0392b", "#2c6fbb", "#1f2933", "#7b8794"
SIZES = ("small", "base", "large")
LABEL = {"small": "small\n($\\sim$14M)", "base": "base\n($\\sim$91M)",
         "large": "large\n($\\sim$311M)"}


def mean_faith(res, method, view):
    if view == "native":
        return np.asarray(res["native"][method], float)
    return np.mean([np.asarray(res[o][method], float) for o in NEUTRAL], axis=0)


def run(a):
    files = {"small": a.small, "base": a.base, "large": a.large}
    R = {k: json.load(open(v)) for k, v in files.items()}

    D = {}
    for k, res in R.items():
        for view in ("native", "robust"):
            d, comp = per_seed_delta(res, view)
            D[(k, view)] = (float(d.mean()), boot_ci(d, seed=7), comp)

    fig = plt.figure(figsize=(9.6, 3.9))

    # ---- (a) advantage vs scale, with intervals ----
    ax = fig.add_axes([0.075, 0.20, 0.40, 0.64])
    x = np.arange(3)
    for view, col, lab in (("native", RED, "matched native operator"),
                           ("robust", BLUE, "operator-agnostic evaluation")):
        m = np.array([D[(k, view)][0] for k in SIZES])
        lo = np.array([D[(k, view)][1][0] for k in SIZES])
        hi = np.array([D[(k, view)][1][1] for k in SIZES])
        ax.errorbar(x, m, yerr=[m - lo, hi - m], color=col, lw=1.8, marker="o",
                    ms=7, capsize=4, capthick=1.2, elinewidth=1.2,
                    markeredgecolor="white", markeredgewidth=1.0, label=lab, zorder=3)
        for xi, v in zip(x, m):
            ax.annotate(f"{v:+.3f}", (xi, v), textcoords="offset points",
                        xytext=(0, 11 if view == "native" else -17),
                        ha="center", fontsize=8, fontweight="bold", color=col)
    mn = np.array([D[(k, "native")][0] for k in SIZES])
    mr = np.array([D[(k, "robust")][0] for k in SIZES])
    ax.fill_between(x, mn, mr, color=RED, alpha=0.07, zorder=1)
    ax.axhline(0, color=MUTE, lw=0.9, zorder=2)
    ax.text(0.03, 0.055, "inflation present under the matched\noperator at every scale; "
            "no trend resolved",
            fontsize=8, color=RED, style="italic", ha="left", va="bottom",
            transform=ax.transAxes, linespacing=1.3)
    ax.set_xticks(x); ax.set_xticklabels([LABEL[k] for k in SIZES], fontsize=8.5)
    ax.set_xlim(-0.35, 2.55)
    ax.set_ylabel("native-mask advantage  $\\Delta$  (faithfulness)", fontsize=9)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8, length=3)

    # ---- (b) native-mask vs mean baseline under the native operator ----
    axb = fig.add_axes([0.575, 0.20, 0.395, 0.64])
    y = np.arange(3)[::-1]
    for yi, k in zip(y, SIZES):
        nat = float(mean_faith(R[k], "native_shap", "native").mean())
        men = float(mean_faith(R[k], "mean_shap", "native").mean())
        axb.plot([men, nat], [yi, yi], color="#8fa6bd", lw=3.0, solid_capstyle="round",
                 zorder=1)
        axb.plot(men, yi, "o", color=BLUE, ms=9, markeredgecolor="white",
                 markeredgewidth=1.0, zorder=3)
        axb.plot(nat, yi, "o", color=RED, ms=9, markeredgecolor="white",
                 markeredgewidth=1.0, zorder=3)
        axb.annotate(f"{men:.2f}", (men, yi), textcoords="offset points",
                     xytext=(-8, 7), ha="right", fontsize=8, fontweight="bold", color=BLUE)
        axb.annotate(f"{nat:.2f}", (nat, yi), textcoords="offset points",
                     xytext=(9, 7), ha="left", fontsize=8, fontweight="bold", color=RED)
    axb.plot([], [], "o", color=RED, ms=8, label="native-mask SHAP")
    axb.plot([], [], "o", color=BLUE, ms=8, label="mean-baseline SHAP")
    lo = min(float(mean_faith(R[k], "mean_shap", "native").mean()) for k in SIZES)
    hi = max(float(mean_faith(R[k], "native_shap", "native").mean()) for k in SIZES)
    pad = 0.20 * (hi - lo)
    axb.set_xlim(lo - pad, hi + pad)
    axb.set_yticks(y); axb.set_yticklabels([k for k in SIZES], fontsize=9)
    axb.set_ylim(-0.6, 2.6)
    axb.set_xlabel("faithfulness under the native (matched) operator", fontsize=9)
    axb.legend(fontsize=8, frameon=False, loc="lower left", borderaxespad=0.8)
    axb.spines["top"].set_visible(False); axb.spines["right"].set_visible(False)
    axb.tick_params(labelsize=8, length=3)

    fig.text(0.030, 0.955, "a", fontsize=13, fontweight="bold", va="top",
             fontfamily="DejaVu Serif")
    fig.text(0.090, 0.955, "Inflation at every scale, with no resolved trend",
             fontsize=10, fontweight="bold", va="top", color=INK)
    fig.text(0.532, 0.955, "b", fontsize=13, fontweight="bold", va="top",
             fontfamily="DejaVu Serif")
    fig.text(0.592, 0.955, "Native-mask inflation under its own operator",
             fontsize=10, fontweight="bold", va="top", color=INK)

    fig.savefig(a.out)
    print(f"wrote {a.out}")
    print(f"{'size':>7} {'d_native-op':>26} {'d_robust':>26}")
    for k in SIZES:
        n, m_ = D[(k, "native")], D[(k, "robust")]
        print(f"{k:>7} {n[0]:>+8.3f} [{n[1][0]:+.3f},{n[1][1]:+.3f}] "
              f"{m_[0]:>+10.3f} [{m_[1][0]:+.3f},{m_[1][1]:+.3f}]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--small", default="../results/results_robustness.json")
    ap.add_argument("--base",  default="../results/results_scale_base64.json")
    ap.add_argument("--large", default="../results/results_scale_large64.json")
    ap.add_argument("--out",   default="Fig_scalesweep.png")
    run(ap.parse_args())
