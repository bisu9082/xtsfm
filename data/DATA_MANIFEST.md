# XTSFM — DATA MANIFEST

- **작성**: 2026-07-17
- **위치**: `claude_research/xtsfm/data/`
- **원칙**: 소형/스키마 파일은 이 폴더로 복사, 대용량 원데이터는 원본 경로 참조(중복 방지). 모든 신규 수치는 실행으로만 생성(가상 금지).

---

## 트랙 A — 폐수기반역학 (source: `claude_research/tideguard/`)
`xtsfm/data/wastewater/` 에 복사됨:
- `experiment_summary.json` — TimesFM-2.5·Chronos·LSTM·XGBoost·SARIMA 벤치 요약(모델별 MAE/RMSE·CI·Cohen's d·DM검정·Sanity).
- `rq2_summary.json`, `rq2_results.csv` — 공변량(약물대사체) 주입 실험 + lead-lag.
- `swiss10_summary.json`.

원본 참조(미복사, 대용량):
- `tideguard/data/nwss_sarscov2_concentration.csv` (18.9MB) — US NWSS SARS-CoV-2 농도 주간.
- `tideguard/data/swiss_wbe.zip` (170MB) + `swiss_wbe/` — 스위스 WBE.
- `tideguard/data/raw_results_timesfm_{zs,ft}.csv`, `raw_results_swiss10.csv` 등 — 모델별 원예측.

**스키마**: 타깃=바이러스 RNA 농도(SARS-CoV-2/FluA/FluB/RSV, 주간, flow-population 정규화). 공변량=약물대사체(Dextrorphan/Pheniramine/Codeine/Acetaminophen/N-desmethylpheniramine…). 지역=US NWSS 16사이트 + 스위스(Zurich·Chur…) + EU.
**설정 참조**: freq=W, histories=[12,26,52,104], horizons=[1,2,4], seeds=5, bootstrap=2000, ckpt=google/timesfm-2.5-200m.

## 트랙 B — 기후민감 감염병 (source: `claude_research/flucast/`, `fluenso/`, `teleflu/`)
`xtsfm/data/climate_flu/` 에 복사됨:
- `flucast_master.csv` (200KB) — 국가×연 계절집계 + 기후공변량(컬럼: peak_week/amplitude/duration × ALL/H1N1/H3N2/B, `nino34_season`,`ao_season`,`mei_season`,`nino34_prev_year`,`t2m_season`,`ah_season`,`enso_phase`).
- `climate_indices_2000_2026.csv` — 월별 `nino34`,`nino34a`,`ao`,`mei`.
- `era5_country_monthly_2000_2024.csv` (1.3MB) — ERA5 t2m·절대습도(국가·월).
- `DATA_INVENTORY_teleflu.md`, `PROJECT_teleflu.md` — teleflu 데이터/컨셉 카드.

원본 참조(미복사, 대용량):
- `flucast/data/VIW_FNT.csv` (31MB) — WHO FluNet 주간(1995~2026, 189개국, 183k행).
- `fluenso/data/fluenso_master.csv` (27MB) — ENSO 병합 주간 패널(H1N1/H3N2/B + ONI·lag + obs_mask + ppos).

**스키마**: 타깃=FluNet 인플루엔자(H1N1/H3N2/B, ILI, 주간). 공변량(known-future XReg)=ENSO(nino34/ONI/MEI/IOD)·기온(t2m)·절대습도(ah)·ENSO phase.
**재사용 코드 참조**: `wastewater/code/step4_06_timesfm_xreg.py`(TSFM+XReg 주입), `step4_08_chronos2.py`, `lora/results/baseline_comparison.csv`.

## 합성 트랙 (생성 예정 → `xtsfm/data/synthetic/`)
- known-DGP 생성기: y = f(지정 공변량, 지정 시차) + 노이즈. 정답 귀속 좌표 보유 → 귀속 정확성 직접 측정. Step 3에서 스펙 확정.

---

## 폴더 구조
```
xtsfm/
├── docs/    스코핑노트 v2, Step2 포트폴리오, (예정) Step3 실험설계
├── data/    wastewater/ climate_flu/ (synthetic/ 예정)
├── code/    (예정) attribution 코드·합성생성기·평가
├── latex/   Elsevier elsarticle 템플릿
└── figure/  (예정)
```
