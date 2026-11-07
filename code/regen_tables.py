#!/usr/bin/env python
"""
regen_tables.py -- emit the manuscript's tables from the archive and diff them.

The number audit established that value matching cannot prove provenance: 97%, 0.804 and
0.23 each matched exactly one archived quantity, and all three matches were unrelated
coincidences.  Agreement between a number and some stored value is not evidence that the
number came from it.

The remedy is generation.  This script computes each table from the results files that
are supposed to produce it, parses the corresponding table out of main.tex, and reports
cell-by-cell agreement.  A cell that matches is then traceable by construction, not by
search.  Run before editing, the mismatches ARE the edit list; run after, a clean result
is the check.

Covered here: Table~\\ref{tab:rob} (operator robustness) and Table~\\ref{tab:scale}
(capacity sweep), plus the inline figures of the amortization and real-data paragraphs,
which are prose rather than tabular and are reported as values-to-insert with a presence
check against the source.

Column definitions for tab:rob were established against the archived small run and hold
for all seven methods and both rows:
    neutral mean   mean over the interp, noise and carry operators
    worst neutral  the minimum of those three
TimeSHAP-style comes from results_extra.json, the rest from results_robustness.json.

Reads only archived JSON and the .tex.  No model, no GPU.
"""
import argparse, json, os, re
import numpy as np

NEUTRAL = ("interp", "noise", "carry")
# manuscript column order in tab:rob
ROB_COLS = [("IG", "IG"), ("grad$\\times$in", "grad_input"), ("native-SHAP", "native_shap"),
            ("TS-style", "_timeshap"), ("zero-SHAP", "zero_shap"),
            ("mean-SHAP", "mean_shap"), ("occlusion", "occlusion"), ("random", "random")]
SCALE_ROWS = ("small", "base", "large")
OTHER_SHAP = ("mean_shap", "zero_shap")


def load(d, name):
    p = os.path.join(d, name)
    return json.load(open(p)) if os.path.exists(p) else None


# ---------- tab:rob ----------
def gen_rob(res, extra):
    def arr(m, op):
        if m == "_timeshap":
            return np.asarray(extra["timeshap_faith"][op], float)
        return np.asarray(res[op][m], float)
    out = {}
    for lab, key in ROB_COLS:
        per_op = [arr(key, o).mean() for o in NEUTRAL]
        out[lab] = {"neutral_mean": float(np.mean(per_op)),
                    "worst_neutral": float(np.min(per_op))}
    return out


# ---------- tab:scale ----------
def gen_scale(paths):
    rows = {}
    for sz, p in paths.items():
        if not os.path.exists(p):
            continue
        res = json.load(open(p))
        def series(m, view):
            if view == "native":
                return np.asarray(res["native"][m], float)
            return np.mean([np.asarray(res[o][m], float) for o in NEUTRAL], axis=0)
        nat_c = max(OTHER_SHAP, key=lambda m: series(m, "native").mean())
        neu_c = max(OTHER_SHAP, key=lambda m: series(m, "robust").mean())
        rows[sz] = [float(series("native_shap", "native").mean()),
                    float(series("native_shap", "native").mean() - series(nat_c, "native").mean()),
                    float(series("native_shap", "robust").mean()),
                    float(series("native_shap", "robust").mean() - series(neu_c, "robust").mean())]
    return rows


# ---------- tex parsing ----------
def table_body(tex, label):
    i = tex.find("\\label{" + label + "}")
    if i < 0:
        return None
    j = tex.find("\\begin{tabular}", i)
    if j < 0 or j - i > 4000:
        j = tex.rfind("\\begin{tabular}", 0, i)
    k = tex.find("\\end{tabular}", j)
    return tex[j:k] if j >= 0 and k > j else None


def nums_in(line):
    return [float(x) for x in re.findall(r"[-+]?\d*\.\d+", line)]


def cmp_cell(gen, pub, dec=3):
    return abs(round(gen, dec) - pub) <= 0.5 * 10 ** -dec + 1e-12


def check_rob(tex, gen):
    body = table_body(tex, "tab:rob")
    print("\n=== Table (operator robustness) ===")
    if not body:
        print("  tab:rob 을 main.tex 에서 찾지 못함"); return 0, 0
    ok = tot = 0
    for rowname, key in (("neutral mean", "neutral_mean"), ("worst neutral", "worst_neutral")):
        line = next((l for l in body.splitlines() if l.strip().startswith(rowname)), None)
        if line is None:
            print(f"  '{rowname}' 행 없음"); continue
        pub = nums_in(line)
        print(f"  {rowname}:")
        for (lab, _), q in zip(ROB_COLS, pub):
            g = gen[lab][key]; tot += 1
            good = cmp_cell(g, q); ok += good
            print(f"    {lab:>14}  생성 {g:>8.4f}  논문 {q:>7.3f}  {'OK' if good else 'MISMATCH'}")
        if len(pub) != len(ROB_COLS):
            print(f"    (열 개수 불일치: 논문 {len(pub)}개, 정의 {len(ROB_COLS)}개)")
    return ok, tot


def check_scale(tex, gen):
    body = table_body(tex, "tab:scale")
    print("\n=== Table (capacity sweep) ===")
    if not body:
        print("  tab:scale 을 main.tex 에서 찾지 못함"); return 0, 0
    ok = tot = 0
    for sz in SCALE_ROWS:
        line = next((l for l in body.splitlines() if l.strip().lower().startswith(sz)), None)
        if line is None:
            print(f"  '{sz}' 행 없음"); continue
        pub = [x for x in nums_in(line) if abs(x) < 10]      # drop the ~14M/91M/311M sizes
        if sz not in gen:
            print(f"  {sz:>6}: 산출 파일 없음 -- 미실행"); continue
        g = gen[sz]; tot += len(g)
        marks = []
        for a, b in zip(g, pub):
            good = cmp_cell(a, b); ok += good
            marks.append(f"{a:>+8.3f}/{b:>+7.3f}{'' if good else ' MISMATCH'}")
        print(f"  {sz:>6}: " + "  ".join(marks))
    return ok, tot


# ---------- inline figures ----------
# A bare substring search over the whole document is NOT a check: "0.91" appears in this
# paper as a TimeSHAP correlation, so a wastewater figure of 0.9117 would be reported
# present when the sentence actually says 0.759.  Each quantity is therefore anchored to
# the sentence that must carry it, and only that line is examined.
SPECS = [
    ("wastewater native",      r"wastewater native-mask attribution exceeded", "wbe", "faith_native", 3),
    ("wastewater mean",        r"wastewater native-mask attribution exceeded", "wbe", "faith_mean", 3),
    ("wastewater CI low",      r"location-cluster bootstrap",                  "wbe", "ci_lo", 3),
    ("wastewater CI high",     r"location-cluster bootstrap",                  "wbe", "ci_hi", 3),
    ("influenza native",       r"country-cluster CI",                          "flu", "faith_native", 3),
    ("influenza mean",         r"country-cluster CI",                          "flu", "faith_mean", 3),
    ("influenza CI low",       r"country-cluster CI",                          "flu", "ci_lo", 3),
    ("influenza CI high",      r"country-cluster CI",                          "flu", "ci_hi", 3),
    ("wastewater cov share %", r"covariates contributing",                     "wbe", "share_pct", 1),
    ("influenza cov share %",  r"covariates contributing",                     "flu", "share_pct", 1),
    ("amortized ratio % (abstract)",  r"of exact-Shapley faithfulness",        "am", "native_ratio_pct", 1),
    ("amortized ratio % (intro)",     r"of exact permutation-Shapley faith",   "am", "native_ratio_pct", 1),
    ("amortized ratio % (results)",   r"of the faithfulness",                  "am", "native_ratio_pct", 1),
    ("amortized per-cell Pearson",    r"Per-cell agreement",                   "am", "pearson", 3),
]


def gather(res_dir):
    V = {}
    s45 = load(res_dir, "results_realdata_section45.json")
    if s45:
        for tag, dom in (("wbe", "wastewater"), ("flu", "influenza")):
            r = s45["domains"][dom]
            V[tag] = {"faith_native": r["faith_native"], "faith_mean": r["faith_mean"],
                      "ci_lo": r["cluster_bootstrap_ci95"][0],
                      "ci_hi": r["cluster_bootstrap_ci95"][1],
                      "share_pct": r["covariate_share"] * 100}
    am = load(res_dir, "results_amortized_percell.json")
    if am and "across_runs" in am:
        g = lambda k: float(am["across_runs"][k]["mean"])
        V["am"] = {"native_ratio_pct": g("native_ratio") * 100, "pearson": g("pearson")}
    return V


def inline(res_dir, tex):
    print("\n=== 본문 수치: 문장 고정 대조 ===")
    V = gather(res_dir)
    lines = tex.splitlines()
    ok = tot = 0
    seen_anchor = {}
    for name, anchor, grp, key, dec in SPECS:
        if grp not in V or key not in V[grp]:
            continue
        tot += 1
        val = V[grp][key]
        hits = [(i + 1, l) for i, l in enumerate(lines) if re.search(anchor, l)]
        if not hits:
            print(f"  {name:<30} 생성 {val:>9.4f}   문장 못 찾음 (anchor: {anchor[:34]})")
            continue
        ln, line = hits[0]
        here = nums_in(line)
        good = any(abs(round(val, dec) - q) <= 0.5 * 10 ** -dec + 1e-12 for q in here)
        ok += good
        if ln not in seen_anchor:
            seen_anchor[ln] = line.strip()[:96]
            print(f"  L{ln}: {seen_anchor[ln]}")
        print(f"     {name:<30} 생성 {val:>9.4f}  "
              f"{'일치' if good else '본문값 ' + (', '.join(f'{q:g}' for q in here) or '없음') + ' -> 교체'}")
    return ok, tot


def run(a):
    tex = open(a.tex, encoding="utf-8").read()
    res, extra = load(a.results, "results_robustness.json"), load(a.results, "results_extra.json")
    tot_ok = tot_n = 0
    if res and extra:
        o, n = check_rob(tex, gen_rob(res, extra)); tot_ok += o; tot_n += n
    else:
        print("\n=== Table (operator robustness) ===\n  results_robustness/extra 없음")
    o, n = check_scale(tex, gen_scale({
        "small": os.path.join(a.results, "results_robustness.json"),
        "base": os.path.join(a.results, "results_scale_base.json"),
        "large": os.path.join(a.results, "results_scale_large.json")}))
    tot_ok += o; tot_n += n
    io, ino = inline(a.results, tex)

    print(f"\n=== 요약 ===")
    print(f"  표 셀 {tot_ok}/{tot_n} 일치")
    print(f"  본문 수치 {io}/{ino} 가 해당 문장에서 일치 "
          f"(나머지 {ino-io}개가 교체 대상)")
    print("  표 셀이 전부 일치하고 본문 수치가 전부 존재하면, 두 표와 두 절이")
    print("  이름 붙은 결과 파일에서 생성되는 것으로 확인됩니다.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", required=True)
    ap.add_argument("--results", default="../results")
    run(ap.parse_args())
