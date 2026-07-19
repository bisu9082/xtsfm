# teleflu — 프로젝트 개요 카드

- 코드네임: **teleflu** (teleconnection × influenza/기후민감 감염병)
- 생성일: 2026-07-14
- SAVE_ROOT: `C:\Users\kkaan\Downloads\claude_research\teleflu\`
- 현재 단계: Step 0 완료 → Step 1 진입 대기

## 한 줄 정의
시계열 파운데이션 모델(TSFM)에 기후 공변량(ENSO·기온·습도·먼지)을 **known-future exogenous
regressor(XReg)** 채널로 주입하여 기후민감 감염병을 예측하고, INLA/기계론(mechanistic) 모델과
정면 비교한다.

## 핵심 요소
- 방법: known-future 공변량 주입(XReg) · TSFM zero/few-shot vs INLA vs 기계론 모델
- 공변량: ENSO(Niño3.4/ONI/MEI) · 기온 · 습도(절대/상대) · 먼지(에어로졸/PM)
- 타깃 저널: Lancet Planetary Health (1순위 후보 — Step 2에서 포트폴리오 확정)
- 노블티 주장: TSFM의 공변량 채널을 기후민감 질병 예측에 **최초로 체계 평가**
- 연계 자산: fluenso(ENSO–인플루엔자 이질성), nexflu(AI 글로벌 flu 예측)

## 폴더 구조
```
teleflu/
├── Step1/  RQ·문헌·AudienceProfile·핸드오프
├── Step2/  저널 포트폴리오·페르소나 카드
├── Step3/  실험 설계·논문 뼈대
├── Step4/  analysis_main.py·결과·Figure
├── Step5/  main.tex 초안
├── Step6/  Figure 완성본·cover_letter
├── Step7/  인용 검증
├── Step8/  최종 제출 패키지
├── data/   원천 데이터(기후·감염병 감시)
├── figure/ 작업 figure
├── latex/  분기 드래프트
└── upload/ Ku 공유 자료
```

## 미해결/확인 필요 (Step 1에서 결정)
- [확인 필요] 대상 질병 스코프: 인플루엔자 단독 vs 뎅기·말라리아 포함 다질병
- [확인 필요] 대상 지역: 열대(ENSO 민감) 중심 vs 다지역 벤치마크
- [확인 필요] 데이터 소스: 감시체계(WHO FluNet/KDCA/열대 뎅기 감시) + 기후(ERA5·ONI·MERRA-2 dust)
- [확인 필요] TSFM 후보: Chronos-2 / TimesFM 2.5 / Moirai (공변량 지원 여부가 핵심 제약)
```
```
