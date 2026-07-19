# XTSFM — Operator-Agnostic Faithfulness Evaluation for TSFM Attribution

Code and data accompanying the paper:

> **Operator-Agnostic Faithfulness Evaluation for Time-Series Foundation-Model Attribution**
> Doo-Hee Lee, Jeongyun Kim, Jin Yoo, Ku Kang. *Knowledge-Based Systems* (under review), 2026.

This repository reproduces the full analysis: the synthetic data-generating process
and seed list, the coalition/removal **operator** implementations (native, mean,
zero, interpolation, noise, carry-forward), the **attribution methods**
(permutation-Shapley, TimeSHAP/KernelSHAP, gradient×input, integrated gradients,
occlusion, random, and a one-forward amortized estimator), the **operator-agnostic
faithfulness** evaluation, the **cross-model** (Moirai vs Chronos) and
**cross-family** (Chronos-2) experiments, the two real-domain analyses, and all
per-operator / per-domain result tables. Figure images and the LaTeX manuscript are
intentionally not included here.

## Repository layout
```
xtsfm/
├── code/            # all analysis + figure-generation scripts (Python)
├── data/            # curated, redistributable processed data + DATA_MANIFEST.md
├── results/         # per-experiment result tables (JSON)
│   └── arrays/      # raw per-seed Shapley arrays and 2D attribution maps (.npy)
├── requirements.txt
├── LICENSE          # MIT (code)
└── .gitignore
```

## Installation
```bash
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
```
Python 3.10+ recommended. A CUDA GPU is recommended for the foundation-model runs;
CPU is sufficient for the small synthetic checks. The Chronos-2 replication requires
`chronos-forecasting>=2.0`.

## Reproducing the results
Run from the repository root. The anchor model is Moirai-1.1-R-small unless noted.

**Operator-circularity, synthetic (Fig. 2)**
```bash
python code/circularity_check.py --seeds 12
```
**Operator-agnostic robustness (Table 1, Fig. 3)**
```bash
python code/robustness_ceiling.py --seeds 12 --m_perm 48
```
**TimeSHAP / extra baselines (TimeSHAP row of Table 1)**
```bash
python code/extra_baselines.py --seeds 12 --m_perm 64 --nsamp 3000
```
**Cross-family circularity check on Chronos-2 (Table 2)**
```bash
python code/replicate_chronos2.py --mock --seeds 3                                  # CPU self-test
python code/replicate_chronos2.py --seeds 12 --m_perm 48 --covariates 4 --device cuda
```
**Real-data — wastewater SARS-CoV-2 (Fig. 4, left)**
```bash
python code/realdata_wbe.py --target 'SARS-CoV-2' --win 60 --locs 4 --data <path/to/swiss_wbe.csv>
```
**Real-data — climate–influenza H1N1 (Fig. 4, right)**
```bash
python code/realdata_flu.py --countries 10 --win 80 --data <path/to/fluenso_master.csv>
```
**Amortized estimator (Fig. 5a)**
```bash
python code/amortized.py
```
**Cross-model Moirai vs Chronos agreement (Fig. 5b)**
```bash
python code/cross_model.py --seeds 8
```
The two real-data scripts require upstream epidemiological datasets that are large
and licensed by their original providers, and are therefore not redistributed here
(see **Data**). Point `--data` at a local copy.

## Result files → paper
| File | Paper element |
|---|---|
| `results/results_robustness.json` | Operator-agnostic robustness — Table 1 / Fig. 3 |
| `results/results_extra.json` | TimeSHAP (KernelSHAP) diagnostic — TimeSHAP row of Table 1 |
| `results/results_chronos2_circularity.json` | Cross-family circularity on Chronos-2 — Table 2 |
| `results/results_realdata_wbe.json` | Wastewater SARS-CoV-2 (4 locations, 60 windows) |
| `results/results_realdata_flu.json` | Climate–influenza H1N1 (10 countries, 80 windows) |
| `results/results_amortized.json` | Amortized vs exact faithfulness — Fig. 5a |
| `results/results_crossmodel.json` | Moirai–Chronos attribution agreement — Fig. 5b |
| `results/results_baselines*.json`, `results/results_synth.json` | Supporting baseline / synthetic runs |
| `results/arrays/*.npy` | Raw per-seed Shapley arrays and 2D attribution maps |

## Data
`data/` contains a curated, redistributable subset (processed summaries and small
covariate tables) plus `DATA_MANIFEST.md`, which documents full provenance. The
large upstream raw datasets — US NWSS and Swiss wastewater SARS-CoV-2
concentrations, WHO FluNet influenza counts, ERA5 climate reanalysis, and the merged
ENSO panel — are governed by their original providers' licenses and are referenced,
not re-hosted. Obtain them from the original sources cited in the manuscript and in
`DATA_MANIFEST.md`, then point the real-data scripts at your local copy.

Included:
- `data/wastewater/` — experiment summary, covariate (drug-metabolite) results, Swiss summary.
- `data/climate_flu/` — climate indices, ERA5 country-month table, flucast master panel, teleflu cards.

## Integrity
Every number reported in the paper is produced by executing the code in this
repository; no values are hand-entered or simulated. Random seeds are fixed in each
script.

## License
Code is released under the MIT License (see `LICENSE`). Data files retain the
licenses of their original providers; see `DATA_MANIFEST.md`.

## Citation
```bibtex
@article{xtsfm2026,
  title   = {Operator-Agnostic Faithfulness Evaluation for Time-Series Foundation-Model Attribution},
  author  = {Lee, Doo-Hee and Kim, Jeongyun and Yoo, Jin and Kang, Ku},
  journal = {Knowledge-Based Systems (under review)},
  year    = {2026}
}
```
