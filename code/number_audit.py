#!/usr/bin/env python
"""
number_audit.py (v2) -- trace every result number in the manuscript to an archived file.

WHY v2.  Version 1 reported 101 of 101 numbers traced, which was false.  It built
984,824 candidate quantities by taking the ratio of EVERY pair of values inside each
results file.  At that density a three-decimal number has roughly a thousand candidates
inside its own rounding window, so everything matches and the audit proves nothing --
0.782, 0.804, 0.23 and 97%, which are known to have no archived counterpart, were all
reported as traced.

v2 fixes the cause and makes the failure visible if it ever recurs:

  * Per-seed raw values are NOT candidates.  A manuscript quotes aggregates, never
    "the spearman of seed 6 of run 4", but 26 files x 12 seeds x dozens of metrics
    blanket [0,1] densely enough that any number matches one.  Instead, for a list of
    records the audit aggregates ACROSS the list -- the mean, max and min of each field
    over seeds -- which is the quantity a paper actually reports.
  * Scratch outputs (files beginning with "_", e.g. smoke tests) are excluded: they are
    not archival results and must not serve as a source.
  * Ratios are formed only between two stored SCALARS that are siblings in the same
    file.  'faith_amortized / faith_full' survives, which is the case ratios exist for.
    Ratios involving the max or min of different arrays -- "random[min] / grad_input[max]"
    -- are not quantities anyone reports, and they were the bulk of the explosion.
  * max and min are kept only for arrays short enough to be confidence bounds.  No paper
    quotes the largest of twelve seeds, but it matches a three-decimal number as readily
    as the mean does.
  * Every match reports how many candidates fell inside the rounding window.  A number
    matched by one candidate is evidence; a number matched by two hundred is not, and
    is reported as AMBIGUOUS rather than traced.
  * Matches are tiered, strongest first, and the matching label is always printed so a
    human can see whether the quantity means what the sentence claims.

      A  stored scalar
      B  mean / max / min of a stored per-seed array
      C  either of those as a percentage (x100)
      D  ratio of two sibling values, as a fraction or a percentage

Tolerance comes from how the number is printed: a value given to three decimals is
matched within half of the last place, so 0.790 accepts 0.78951 and rejects 0.7850.

A NOT-TRACED number is not automatically an error -- it may come from a notebook, a cited
paper, or a file this directory does not hold.  It is a number whose source is not
currently demonstrable, and each one needs either a source or a correction.

Usage:
    python number_audit.py --tex ../latex/main.tex --results ../results
    python number_audit.py --tex ... --results ... --show_matched
"""
import argparse, json, os, re, glob
from collections import defaultdict
import numpy as np

SKIP_CMD = re.compile(r"\\(ref|eqref|cite|label|doi|bibitem|url|"
                      r"vspace|hspace|setlength|tabcolsep|linewidth|textwidth|"
                      r"columnwidth|arraystretch|baselineskip)\b")
SKIP_GROUP = re.compile(r"\\includegraphics\s*(\[[^\]]*\])?\s*(\{[^}]*\})?")
XREF = re.compile(r"(?:Section|Sections|Sec\.|Table|Tables|Fig|Fig\.|Figure|Figures|"
                  r"Eq|Eq\.|Equation|Appendix|Appendices|Proposition|Corollary|Step)"
                  r"s?~?\s*\(?\d+(?:\.\d+)*\)?")
NUM = re.compile(r"(?<![\w.])(\d+\.\d+)(?![\w])")
PCT = re.compile(r"(\d+(?:\.\d+)?)\s*\\%")

MAX_SIBLINGS = 12          # groups larger than this get no ratios
SHORT_ARRAY = 3            # max/min kept only for short arrays (CI bounds), not seeds
AMBIG_HITS = 5             # more candidates than this inside the window => not evidence


def _scalars(obj, path=""):
    """Flat {leafpath: value} for one record; used only for cross-record aggregation."""
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(_scalars(v, f"{path}.{k}" if path else str(k)))
    elif isinstance(obj, list):
        flat = [x for x in obj if isinstance(x, (int, float)) and not isinstance(x, bool)]
        if flat and len(flat) == len(obj):
            out[f"{path}[mean]"] = float(np.mean(flat))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out[path] = float(obj)
    return out


def leaves(obj, path=""):
    """Aggregates only.  Per-record raw values never become candidates."""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            out += leaves(v, f"{path}.{k}" if path else str(k))
    elif isinstance(obj, list):
        flat = [x for x in obj if isinstance(x, (int, float)) and not isinstance(x, bool)]
        if flat and len(flat) == len(obj):
            out.append((f"{path}[mean of {len(flat)}]", float(np.mean(flat)), "B"))
            if len(flat) <= SHORT_ARRAY:        # a CI pair; its bounds are quoted
                out.append((f"{path}[max]", float(np.max(flat)), "B"))
                out.append((f"{path}[min]", float(np.min(flat)), "B"))
        elif obj and all(isinstance(x, dict) for x in obj):
            # a list of records (per_seed, runs, points): aggregate ACROSS it
            per = [_scalars(x) for x in obj]
            common = set(per[0])
            for d in per[1:]:
                common &= set(d)
            for f in sorted(common):
                col = np.array([d[f] for d in per], float)
                col = col[np.isfinite(col)]
                if col.size < 2:
                    continue
                out.append((f"{path}[*].{f}[mean of {col.size}]", float(col.mean()), "B"))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out.append((path, float(obj), "A"))
    return out


def parent_of(path):
    p = re.sub(r"\[[^\]]*\]$", "", path)
    return p.rsplit(".", 1)[0] if "." in p else ""


def candidates(results_dir):
    allf = sorted(glob.glob(os.path.join(results_dir, "*.json")))
    files = [f for f in allf if not os.path.basename(f).startswith("_")]
    skipped = [os.path.basename(f) for f in allf if os.path.basename(f).startswith("_")]
    if skipped:
        print(f"  excluded as scratch/smoke output: {', '.join(skipped)}")
    cands, stats = [], defaultdict(int)
    for fp in files:
        try:
            with open(fp) as fh:
                d = json.load(fh)
        except Exception as e:
            print(f"  [skip] {os.path.basename(fp)}: {e}")
            continue
        base = os.path.basename(fp)
        lv = [(k, v, t) for k, v, t in leaves(d) if np.isfinite(v)]
        for k, v, t in lv:
            cands.append((f"{base}:{k}", v, t)); stats[t] += 1
            cands.append((f"{base}:{k} x100", v * 100.0, "C")); stats["C"] += 1
        groups = defaultdict(list)
        for k, v, t in lv:
            if t != "A":          # a ratio of array min/max is never a paper claim
                continue
            groups[parent_of(k)].append((k, v))
        for par, members in groups.items():
            if len(members) > MAX_SIBLINGS:
                continue
            for ka, va in members:
                for kb, vb in members:
                    if ka == kb or abs(vb) < 1e-9:
                        continue
                    r = va / vb
                    if 0.0 < r < 10.0:
                        cands.append((f"{base}: {ka} / {kb}", r, "D")); stats["D"] += 1
                        cands.append((f"{base}: {ka} / {kb} x100", r * 100.0, "D")); stats["D"] += 1
    return cands, files, stats


def tol_of(lit):
    d = len(lit.split(".")[1]) if "." in lit else 0
    return 0.5 * (10 ** -d)


def extract(tex_path):
    out = []
    with open(tex_path, encoding="utf-8") as fh:
        lines = fh.readlines()
    in_bib = False
    for ln, raw in enumerate(lines, 1):
        if "\\begin{thebibliography}" in raw or raw.lstrip().startswith("\\bibitem"):
            in_bib = True
        if in_bib and "\\end{thebibliography}" in raw:
            in_bib = False
        if in_bib:
            continue
        line = SKIP_GROUP.sub(" ", raw)
        line = SKIP_CMD.sub(" ", line)
        line = re.sub(r"\\(ref|eqref|cite|citep|citet|label)\{[^}]*\}", " ", line)
        line = XREF.sub(" ", line)
        for m in PCT.finditer(line):
            out.append((ln, m.group(1), True, raw.strip()))
        for m in NUM.finditer(PCT.sub(" ", line)):
            out.append((ln, m.group(1), False, raw.strip()))
    return out


def run(a):
    print(f"manuscript : {a.tex}")
    print(f"results dir: {a.results}\n")
    cands, files, stats = candidates(a.results)
    print(f"archived files: {len(files)}")
    print(f"candidate quantities: {len(cands):,}  "
          f"(A scalars {stats['A']:,} | B array stats {stats['B']:,} | "
          f"C percentages {stats['C']:,} | D sibling ratios {stats['D']:,})")
    dens = sum(1 for _, v, _ in cands if 0.0 <= v <= 1.0)
    print(f"candidates in [0,1]: {dens:,}  -> a 3-decimal window (0.001 wide) holds "
          f"~{dens*0.001:.1f} by chance")
    if dens * 0.001 > AMBIG_HITS:
        print("  WARNING: the candidate space is dense enough that matches may be "
              "coincidental; read n= on each match.")
    print()

    vals = np.array([c[1] for c in cands], float)
    tiers = np.array([c[2] for c in cands])
    found = extract(a.tex)
    traced, ambiguous, untraced = [], [], []
    seen = set()
    for ln, lit, is_pct, ctx in found:
        x = float(lit)
        if not is_pct and x == int(x):
            continue
        if (ln, lit) in seen:
            continue
        seen.add((ln, lit))
        t = tol_of(lit)
        hit = np.where(np.abs(vals - x) <= t)[0]
        if not len(hit):
            untraced.append((ln, lit, is_pct, ctx, 0, None, None)); continue
        htier = tiers[hit]
        best = next((T for T in "ABCD" if (htier == T).any()), None)
        same = hit[htier == best]
        n = int(len(same))
        labels = [cands[int(i)][0] for i in same[:3]]
        rec = (ln, lit, is_pct, ctx, n, best, labels)
        (traced if n <= AMBIG_HITS else ambiguous).append(rec)

    tot = len(traced) + len(ambiguous) + len(untraced)
    print(f"=== audited {tot} result numbers ===")
    print(f"  TRACED     (unique match, n<={AMBIG_HITS}) : {len(traced)}")
    print(f"  AMBIGUOUS  (matched, but n>{AMBIG_HITS})   : {len(ambiguous)}   <- not evidence")
    print(f"  NOT TRACED                        : {len(untraced)}")

    def dump(title, rows, show_src):
        print(f"\n=== {title} ===")
        if not rows:
            print("  none"); return
        for ln, lit, p, ctx, n, best, labels in rows:
            head = f"  L{ln:<5} {lit}{'%' if p else ''}"
            if show_src and labels:
                print(f"{head}   [tier {best}, n={n}]  <-  {labels[0]}")
                for l in labels[1:]:
                    print(f"{'':>24}      also: {l}")
            else:
                print(head)
                print(f"         {ctx[:150]}")

    dump("NOT TRACED (needs a source or a correction)", untraced, False)
    dump("AMBIGUOUS (match is not evidence -- verify by hand)", ambiguous, True)
    if a.show_matched:
        dump("TRACED", traced, True)

    with open(a.out, "w") as fh:
        json.dump({"counts": {"traced": len(traced), "ambiguous": len(ambiguous),
                              "untraced": len(untraced)},
                   "candidate_tiers": dict(stats),
                   "traced": [{"line": l, "literal": v, "tier": b, "n": n, "sources": s}
                              for l, v, _, _, n, b, s in traced],
                   "ambiguous": [{"line": l, "literal": v, "tier": b, "n": n, "sources": s}
                                 for l, v, _, _, n, b, s in ambiguous],
                   "untraced": [{"line": l, "literal": v, "context": c}
                                for l, v, _, c, _, _, _ in untraced],
                   "files": [os.path.basename(f) for f in files]}, fh, indent=1)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", required=True)
    ap.add_argument("--results", default="../results")
    ap.add_argument("--show_matched", action="store_true")
    ap.add_argument("--out", default="../results/number_audit.json")
    run(ap.parse_args())
