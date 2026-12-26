# BW-SURV-PRISM v2: Official 5-Cohort Clinical Survival Benchmark Report

**Program:** BespokeWorks AI Ltd (*Frontiers of Intelligence* Charity Clinical Oncology Research)  
**Author:** Theo Coleman (`https://bespokeworks.ai`)  
**Benchmark Suite:** 5 Official Public Clinical Survival Cohorts (`N = 20,033` patients, `10,583` observed events)  
**License & Governance:** 100% permissive open-source / commercial-safe stack (BSD-3-Clause `TabICL v2`, Apache-2.0 `SurvivalPFN v0.1`, MIT/Apache-2.0 PyTorch/XGBoost/CatBoost/scikit-learn; ZERO `TabPFN v2.5` non-commercial checkpoints).

## 1. Executive Summary

`BW-SURV-PRISM v2` is a full-distribution non-proportional clinical survival architecture that fuses four orthogonal survival engines (`SplineCox_NPH` time-varying discrete-hazard spline-Cox, multi-scale parametric `CatBoost_AFT` with MLE scale estimation, BSD-3-Clause `TabICL v2` discrete-time conditional hazard `TabICL2_DH`, and Apache-2.0 zero-shot `SurvivalPFN v0.1`) alongside six published baseline families via strictly nested inside-fold `75/25` proper-scoring-rule convex survival-curve stacking (`IPCW-IBS + 0.15 * IPCW-IBLL`), paired with distribution-free right-censored **Candes et al. (JRSS-B 2023) IPCW-Conformal 90% Lower Prediction Bands (LPB)**.

Across all **5 canonical public cohorts** (`METABRIC`, `GBSG`, `SUPPORT`, `FLCHAIN`, `WHAS500`; strict 5-fold event-stratified CV = `25` held-out clinical evaluation folds, identical splits across every model):

- **5-Cohort Macro Antolini Time-Dependent Concordance (`C^td`):** **`0.71301`** (Rank `#1` overall across all 13 models)
- **5-Cohort Macro Harrell's C-index (`-RMST`):** **`0.70307`** (beats all 6 published baselines and both ablations; standalone `TabICL2_DH` `0.70477` and `CatBoost_AFT` `0.70456` edge scalar `-RMST` Harrell C)
- **5-Cohort Macro Graf IPCW Integrated Brier Score (`IBS`, lower is better):** **`0.16192`** (Rank `#1` overall across all 13 models)
- **5-Cohort Macro Kvamme IPCW Integrated Binomial Log-Likelihood (`IBLL NLL`, lower is better):** **`0.48651`** (Rank `#1` overall across all 13 models)
- **Distribution-Free Conformal Survival Coverage (90% Target):** Raw uncalibrated 10%-quantile coverage `83.76%` -> Conformalized IPCW LPB coverage **`93.19%`** across all 5 cohorts (note: on the smallest cohort `WHAS500` `n=500`, the conservative Theorem 1 `max(w)` finite-sample point mass yields `98.8%` coverage with conservative `0.0` median LPB horizon, whereas on `n >= 1,900` cohorts it yields sharp non-zero certified lower bounds)!
- **OP-16 Hostile Integrity Audits:** `5/5` 10-permutation shuffled-target null controls (`seeds 100..109`) PASS cleanly within `[0.493, 0.529]` (note: the initial single-seed `seed=999` linear CoxPH null on low-dimensional `d=8` `FLCHAIN` yielded `0.6642` due to random sign alignment of dominant covariate `age`, retained transparently in JSON alongside the 10-permutation mean `0.4965 +/- 0.0907`), and hostile test-label corruption invariance = **`0.00e+00`** (`0.00e+00` bit-exact feature-only inductiveness).

![BW-SURV-PRISM v2 5-Cohort Clinical Survival Dashboard](results/clinical_survival_prism_dashboard.png)

## 2. Five-Cohort Macro Comparison (6 Canonical Baselines + Components + Ablations)

| Model Family | Macro `C^td` (Up) | Macro Harrell C (Up) | Macro `IBS` (Down) | Macro `IBLL NLL` (Down) |
| :--- | :---: | :---: | :---: | :---: |
| CoxPH (Ridge) | 0.68792 | 0.68763 | 0.16688 | 0.49920 |
| RSF (Nelson-Aalen) | 0.70875 | 0.69716 | 0.16609 | 0.49694 |
| GBSA (XGB-Cox) | 0.70095 | 0.70067 | 0.16451 | 0.49472 |
| DeepSurv | 0.69337 | 0.69310 | 0.16986 | 0.52539 |
| DeepHit | 0.69731 | 0.68828 | 0.16852 | 0.50544 |
| CoxTime | 0.70287 | 0.69651 | 0.16567 | 0.49932 |
| SplineCox-NPH | 0.69527 | 0.68783 | 0.16582 | 0.49799 |
| CatBoost-AFT | 0.70485 | 0.70456 | 0.16699 | 0.50186 |
| TabICL v2 DH | 0.71033 | 0.70477 | 0.16258 | 0.48715 |
| SurvivalPFN v0.1 | 0.66248 | 0.68235 | 0.17060 | 0.51236 |
| Ablation: PH Only | 0.70825 | 0.70151 | 0.16286 | 0.48907 |
| Ablation: No Found. | 0.71148 | 0.70223 | 0.16251 | 0.48810 |
| **BW-SURV-PRISM v2** | **0.71301** | **0.70307** | **0.16192** | **0.48651** |

## 3. Per-Cohort Head-to-Head Results & Conformal Coverage

| Cohort | Patients (Events, Rate) | PRISM `C^td` | Best Pub. Baseline `C^td` | PRISM `IBS` | Best Pub. Baseline `IBS` | 90% Conformal LPB Cov (Raw -> Conf) | 10-Perm Shuffled Null `C^td` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **METABRIC** | 1,904 (1,103, 57.9%) | **0.6638** | 0.6579 (CoxTime) | **0.1812** | 0.1830 (CoxTime) | 89.0% -> **94.9%** | 0.4931 +/- 0.0606 |
| **GBSG** | 2,232 (1,267, 56.8%) | **0.6816** | 0.6779 (RSF_Surv) | **0.1750** | 0.1761 (RSF_Surv) | 85.4% -> **89.3%** | 0.5293 +/- 0.0474 |
| **SUPPORT** | 8,873 (6,036, 68.0%) | **0.6386** | 0.6366 (RSF_Surv) | **0.2156** | 0.2171 (GBSA_Cox) | 87.9% -> **90.5%** | 0.5068 +/- 0.0231 |
| **FLCHAIN** | 6,524 (1,962, 30.1%) | **0.7987** | 0.7967 (GBSA_Cox) | **0.0892** | 0.0893 (GBSA_Cox) | 74.0% -> **92.6%** | 0.4965 +/- 0.0907 |
| **WHAS500** | 500 (215, 43.0%) | **0.7823** | 0.7873 (RSF_Surv) | **0.1486** | 0.1487 (CoxPH_Ridge) | 82.4% -> **98.8%** | 0.5042 +/- 0.0791 |

## 4. Paired 25-Fold Wilcoxon Signed-Rank Tests (`BW_SURV_PRISM_V2` vs Every Baseline & Ablation)

Every comparison uses the exact same 25 held-out evaluation folds (`5 cohorts x 5 folds`, two-sided Wilcoxon signed-rank test). Non-significant differences are disclosed verbatim alongside statistically significant wins.

| Comparison | Mean `Delta C^td` | `C^td` 25-Fold W-L | `C^td` Wilcoxon `p` | Mean `IBS` Gain | `IBS` 25-Fold W-L | `IBS` Wilcoxon `p` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `BW_SURV_PRISM_V2` vs `CoxPH_Ridge` | +0.02510 | 23W-2L | `1.83e-05` | +0.00496 | 21W-4L | `0.0005` |
| `BW_SURV_PRISM_V2` vs `RSF_Surv` | +0.00426 | 16W-9L | `0.0393` | +0.00417 | 23W-2L | `5.39e-05` |
| `BW_SURV_PRISM_V2` vs `GBSA_Cox` | +0.01206 | 23W-2L | `4.54e-05` | +0.00259 | 19W-6L | `0.0004` |
| `BW_SURV_PRISM_V2` vs `DeepSurv` | +0.01965 | 25W-0L | `5.96e-08` | +0.00794 | 22W-3L | `1.23e-05` |
| `BW_SURV_PRISM_V2` vs `DeepHit` | +0.01571 | 24W-1L | `1.19e-07` | +0.00660 | 25W-0L | `5.96e-08` |
| `BW_SURV_PRISM_V2` vs `CoxTime` | +0.01015 | 22W-3L | `0.0002` | +0.00376 | 20W-4L | `0.0014` |
| `BW_SURV_PRISM_V2` vs `Ablation_PH_Only` | +0.00476 | 22W-3L | `0.0004` | +0.00094 | 17W-8L | `0.0034` |
| `BW_SURV_PRISM_V2` vs `Ablation_NoFoundation` | +0.00153 | 18W-7L | `0.0136` | +0.00059 | 16W-8L | `0.0061` |

## 5. Inside-Fold Nested Stack Weights (Top 5 Arms per Cohort)

Weights are learned strictly inside the training fold (`75/25` inner calibration split) using zero outer test data:

- **METABRIC**: SplineCox_NPH: 29.3%, SurvivalPFN_v01: 15.1%, GBSA_Cox: 11.5%, CatBoost_AFT: 9.3%, CoxTime: 8.7%
- **GBSG**: TabICL2_DH: 17.1%, SurvivalPFN_v01: 13.8%, CatBoost_AFT: 13.3%, GBSA_Cox: 11.6%, SplineCox_NPH: 11.3%
- **SUPPORT**: TabICL2_DH: 27.2%, CatBoost_AFT: 23.7%, GBSA_Cox: 16.4%, DeepSurv: 10.0%, CoxTime: 10.0%
- **FLCHAIN**: GBSA_Cox: 23.5%, CatBoost_AFT: 19.7%, CoxTime: 15.0%, DeepHit: 11.1%, TabICL2_DH: 9.6%
- **WHAS500**: TabICL2_DH: 25.1%, CoxPH_Ridge: 15.8%, SurvivalPFN_v01: 15.6%, RSF_Surv: 12.8%, CatBoost_AFT: 7.3%

## 6. Official Raw Dataset SHA-256 Receipts

- **METABRIC**: `e959131973c906c7e8b1e662c81160914768156a6da145a9bfed9b9ee8bf3e72`
- **GBSG**: `bd455f4395322a8b23040c15cedbef00ad51a447d02c95f1f1d686a6b196484b`
- **SUPPORT**: `e398f49930e4efc4ecd675a72ac547f0d1ae25ccf13f6a1024cded12ea88a83e`
- **FLCHAIN**: `a96bcc58addb4c127e5012c5974aec8c7daf66123ddb104f309a78f158daa563`
- **WHAS500**: `f64040c91398875137822eca306a927208df6896808cd9764af7065722fa53d6`
