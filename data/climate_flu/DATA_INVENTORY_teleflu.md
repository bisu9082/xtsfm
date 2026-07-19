# teleflu — 데스크탑 데이터 인벤토리 (접근 가능 폴더 전수조사)

조사일: 2026-07-14 · 범위: `Downloads\claude_research\` + `OneDrive\...\## research\`

## 결론 요약
**flu 트랙은 거의 즉시 착수 가능**. 재사용 자산으로 데이터+공변량+파이프라인 코드가 이미 존재.
**dengue는 OpenDengue 신규 다운로드 필요**. 수막염·예보공변량은 병행 확보.

---
## ✅ 재사용 가능 (flu 트랙 — 즉시)

### 1. 감염병 감시 target (flu)
| 파일 | 내용 | 범위 | 위치 |
|------|------|------|------|
| `flucast/data/VIW_FNT.csv` | **FluNet 원본 주간** (INF_A/B/ALL, H1N1/H3N2/B, ILI) | **1995-01-02 ~ 2026-04-06, 189개국, 183,277행** | flucast |
| `fluenso/data/fluenso_master.csv` | 분석완료 주간 패널 (H1N1/H3N2/B + ONI·lag + obs_mask + ppos) | 주간, ENSO 병합 완료 | fluenso |
| `flucast/data/flucast_master.csv` | 계절 집계(peak/amplitude/duration × subtype + 기후) | 1203행 국가×연 | flucast |

→ 5대 지역 전부 커버(FluNet 189개국). fluenso_master는 ENSO 이미 병합돼 **XReg 주입 즉시 가능**.

### 2. 기후 공변량 (관측 — 대조군용)
| 파일 | 채널 | 범위 |
|------|------|------|
| `flucast/data/climate_indices_2000_2026.csv` | nino34·ao·mei (월별) | 2000–2026 |
| `flucast/data/era5_country_monthly_2000_2024.csv` | ERA5 t2m·절대습도(국가·월) | 2000–2024 |
| `flucast/data/{enso_nino34,mei_v2,ao_index,iod}_raw.txt` | 원 지수 | — |
| `flucast/data/download_era5.py`, `process_era5.py` | ERA5 다운로드·처리 스크립트 | 재사용 |

### 3. 파이프라인 코드 (핵심 재사용)
| 파일 | 역할 |
|------|------|
| `wastewater/code/step4_06_timesfm_xreg.py` | **TSFM + XReg 공변량 주입** — teleflu 핵심 그대로 |
| `wastewater/code/step4_08_chronos2.py` | Chronos-2 (공변량 native) 추론 |
| `wastewater/code/step4_05_timesfm_zs.py` | TimesFM zero-shot |
| `lora/results/baseline_comparison.csv` | Chronos-2 vs naive/harmonic/dynharm 스킬(국가별, 아프리카·중동 31개) |
| `tideguard/data/raw_results_*` | 다중모델 벤치(timesfm zs/ft·LSTM·xgboost·SARIMA) 하네스 |

→ 평가 스키마 이미 통일: `region,model,h,origin,truth,pred,ae,wis` (**WIS 지표 구현됨**).

---
## ⚠️ 신규 확보 필요
| 항목 | 상태 | 조치 |
|------|------|------|
| **dengue 감시** | 데스크탑에 없음 | OpenDengue v1.2 다운로드(Figshare, 공개) — Step4 착수 태스크 |
| **수막염 감시** | 없음 | WHO 주간회보/MenAfriNet — 2차 병행 |
| **예보 공변량**(known-future) | 관측만 있음(ERA5/ONI) | C3S 계절예보 / IRI ENSO plume 다운로드 — "예보값" 시나리오용 |

---
## 재사용 전략 (Step 4 반영)
1. **flu 파이프라인 먼저**: fluenso_master(ENSO 병합 완료) + wastewater XReg 코드 → V0~V3 채널 ablation 즉시 구동
2. lora 결과로 Chronos-2 flu baseline 스킬 사전 참조 (sanity)
3. dengue: OpenDengue 다운로드 후 동일 파이프라인 적용
4. 예보 공변량: 초기엔 관측 공변량으로 파이프라인 검증 → C3S 예보로 교체(운영 시나리오)

> ⚠️ 무결성: 위 재사용 데이터는 flucast/fluenso/lora/wastewater가 실제 수집·처리한 실데이터. teleflu는 이를 **출처 명시 후** 재사용. 신규 수치는 실제 실행으로만 생성.
