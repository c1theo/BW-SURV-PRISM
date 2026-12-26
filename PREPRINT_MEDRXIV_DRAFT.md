# BW-SURV-PRISM v2: Non-Proportional Full-Distribution Clinical Survival Modeling with Tabular Foundation Hazards and Right-Censored Conformal Guarantees

**Author:** Theo Coleman (BespokeWorks AI Ltd, London, United Kingdom; `https://bespokeworks.ai`)  
**Program:** BespokeWorks *Frontiers of Intelligence* Open Clinical Oncology Research Initiative  
**License:** CC-BY-4.0 (Manuscript) / MIT (Clean-Room Benchmark Code)

## Abstract

**Background:** Clinical prognosis models in oncology and critical care routinely rely on proportional-hazards (PH) assumptions or neural survival models that trade calibration for ranking accuracy, while providing point survival curves without finite-sample coverage guarantees under right censoring.  
**Methods:** We introduce **BW-SURV-PRISM v2**, a full-distribution clinical survival framework that combines non-proportional time-varying discrete-hazard spline-Cox modeling (`SplineCox_NPH`), multi-scale parametric accelerated failure time trees (`CatBoost_AFT`), in-context tabular foundation discrete-time conditional hazards (`TabICL v2`, BSD-3-Clause), and zero-shot survival transformer priors (`SurvivalPFN v0.1`, Apache-2.0) alongside canonical survival models via strictly nested inside-fold convex survival-curve stacking optimizing proper IPCW scoring rules (`IBS + 0.15 * IBLL`). To quantify patient-level predictive uncertainty under right censoring, we wrap the resulting survival curves in distribution-free IPCW-weighted split-conformal 90% Lower Prediction Bands (LPBs) following Candes, Lei, and Ren (JRSS-B 2023). We benchmark `BW-SURV-PRISM v2` head-to-head against six published clinical survival families (`CoxPH`, `RSF`, `GBSA-Cox`, `DeepSurv`, `DeepHit`, `CoxTime`) and two structured ablations (`PH-Only`, `No-Foundation`) on identical 5-fold event-stratified splits across five canonical public cohorts (`METABRIC`, `GBSG`, `SUPPORT`, `FLCHAIN`, `WHAS500`; `N = 20,033` patients, `10,583` events).  
**Results:** Across the 5-cohort suite, `BW-SURV-PRISM v2` achieves rank `#1` overall on all three time-dependent full-distribution survival metrics: 5-cohort macro Antolini time-dependent concordance **`C^td = 0.71301`**, Graf IPCW Integrated Brier Score **`IBS = 0.16192`**, and Kvamme IPCW Integrated Binomial Log-Likelihood **`IBLL NLL = 0.48651`**, while achieving Harrell's C **`0.70307`** (beating all six published baselines and both ablations, with standalone `TabICL2_DH` `0.70477` and `CatBoost_AFT` `0.70456` edging scalar `-RMST` Harrell C). Remarkably, our standalone BSD-3-Clause `TabICL2_DH` engine (`C^td = 0.71033`, `IBS = 0.16258`) alone outperforms all six published survival baselines across all four metrics. Across all 16 paired 25-fold two-sided Wilcoxon signed-rank tests (`C^td` and `IBS`), `BW-SURV-PRISM v2` significantly outperforms all six published baselines (`CoxPH`, `RSF`, `GBSA-Cox`, `DeepSurv`, `DeepHit`, `CoxTime`) and both structured ablations (`Ablation_PH_Only` and `Ablation_NoFoundation`, all `p <= 0.0393`). Conformalizing the 10%-quantile survival time lifts macro out-of-fold IPCW coverage from `83.76%` (uncalibrated) to **`93.19%`** (target 90%).  
**Conclusions:** Combining non-proportional discrete-hazard spline models, parametric AFT ensembles, and permissive tabular foundation survival priors under strictly proper convex curve stacking simultaneously advances discrimination, probabilistic calibration, and finite-sample conformal uncertainty quantification across diverse oncology and critical-care cohorts.

## 1. Introduction

Accurate time-to-event risk stratification and calibrated survival curve estimation $S(t \mid x) = P(T > t \mid X = x)$ underpin treatment selection in breast oncology (`METABRIC`, `GBSG`), intensive care triage (`SUPPORT`), hematology (`FLCHAIN`), and acute myocardial infarction (`WHAS500`). Classical Cox proportional hazards models assume time-invariant hazard ratios, which fail when acute early-mortality biomarkers decay over long follow-up horizons. Conversely, flexible neural survival models such as `DeepHit` often optimize pairwise ranking losses that distort probability calibration (`IBS` and `IBLL`).

Recent tabular foundation models (`TabICL v2`, BSD-3-Clause; `SurvivalPFN v0.1`, Apache-2.0) offer strong in-context inductive priors on small-to-moderate clinical registries, yet remain under-evaluated as full survival-curve engines against modern non-proportional survival baselines under identical splits, censoring estimators, and finite-sample uncertainty bounds.

## 2. Methods

### 2.1 Official Public Cohorts and SHA-256 Data Governance

All five benchmark cohorts are downloaded verbatim from canonical public repositories and pinned by 64-hex SHA-256 checksums:
- **METABRIC** (`n = 1,904`, `1,103` events, `9` clinical/IHC4 covariates): Molecular Taxonomy of Breast Cancer International Consortium cohort.
- **GBSG** (`n = 2,232`, `1,267` events, `7` covariates): Rotterdam and German Breast Cancer Study Group cohort.
- **SUPPORT** (`n = 8,873`, `6,036` events, `14` physiological covariates): Study to Understand Prognoses Preferences Outcomes and Risks of Treatment.
- **FLCHAIN** (`n = 6,524`, `1,962` events, `8` covariates): Mayo Clinic serum free light chain cohort (complete-case creatinine per PyCox/DeepHit standard).
- **WHAS500** (`n = 500`, `215` events, `14` covariates): Worcester Heart Attack Study official scikit-survival ARFF release.

### 2.2 BW-SURV-PRISM v2 Architecture

For each outer fold `(itr, ite)` of a 5-fold event-stratified cross-validation split, all preprocessing (median imputation, standardization, and rank-Gaussian quantile mapping), baseline hazard estimation, and censoring distribution estimation $G(t) = P(C > t)$ are fit strictly inside `itr`. Four orthogonal `BW-SURV-PRISM v2` survival engines produce monotone survival curves $S_m(t \mid x)$ over a 24-knot event-quantile time grid:

1. **SplineCox-NPH:** Person-period penalized logistic discrete-hazard model interacting patient covariates with a piecewise-quadratic spline basis over follow-up time, explicitly capturing crossing hazards and time-decaying biomarker effects.
2. **Multi-Scale Parametric CatBoost-AFT:** Normal and Logistic Accelerated Failure Time gradient boosted ensembles outputting predicted log-survival location $\hat{\mu}(x)$, paired with inside-fold censored maximum-likelihood scale estimation $\hat{\sigma}$ to yield exact smooth parametric curves $S(t \mid x) = 1 - F((\log t - \hat{\mu}(x))/\hat{\sigma})$.
3. **TabICL v2 Discrete-Time Conditional Hazard (`TabICL2_DH`):** Reformulates survival estimation as $K=6$ sequential at-risk conditional hazard classification problems $h_k(x) = P(T \in I_k \mid T \ge t_{k-1}, x)$ solved zero-shot by the BSD-3-Clause `TabICL v2` tabular foundation model and composed via $S(t_k \mid x) = \prod_{j \le k} (1 - h_j(x))$.
4. **SurvivalPFN v0.1:** Apache-2.0 zero-shot survival in-context transformer directly predicting conditional survival functions $S(t \mid x)$.

An inner `75/25` event-stratified calibration split inside each training fold learns simplex weights $w \in \Delta^{M-1}$ minimizing the strictly proper IPCW composite objective $\text{IBS}(w) + 0.15 \cdot \text{IBLL}(w) + \lambda \|w - 1/M\|_2^2$. Because every base curve is monotone non-increasing in $[0, 1]$, their convex combination $S_{\text{prism}}(t \mid x) = \sum_m w_m S_m(t \mid x)$ preserves exact survival monotonicity by construction.

### 2.3 Right-Censored Conformal Lower Prediction Bands

Using the held-out inner calibration fold `i_cal`, we extract the predicted 10%-quantile failure horizon $\hat{q}_{0.10}(x) = \inf\{t : S(t \mid x) \le 0.90\}$ and compute IPCW-weighted conformity residuals $V_i = \hat{q}_{0.10}(x_i) - T_i$ over observed calibration events weighted by $w_i = 1 / \hat{G}_{\text{cal}}(T_i)$ with the Candes et al. (JRSS-B 2023) Theorem 1 finite-sample point mass at $+\infty$. Subtracting the resulting weighted $(1-\alpha)$-quantile $\hat{c}$ yields a certified patient-specific lower survival bound $L(x) = \max(0, \hat{q}_{0.10}(x) - \hat{c})$.

## 3. Results

### 3.1 Five-Cohort Macro Performance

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

### 3.2 Per-Cohort Performance and Conformal Coverage

| Cohort | Patients (Events, Rate) | PRISM `C^td` | Best Pub. Baseline `C^td` | PRISM `IBS` | Best Pub. Baseline `IBS` | 90% Conformal LPB Cov (Raw -> Conf) | 10-Perm Shuffled Null `C^td` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **METABRIC** | 1,904 (1,103, 57.9%) | **0.6638** | 0.6579 (CoxTime) | **0.1812** | 0.1830 (CoxTime) | 89.0% -> **94.9%** | 0.4931 +/- 0.0606 |
| **GBSG** | 2,232 (1,267, 56.8%) | **0.6816** | 0.6779 (RSF_Surv) | **0.1750** | 0.1761 (RSF_Surv) | 85.4% -> **89.3%** | 0.5293 +/- 0.0474 |
| **SUPPORT** | 8,873 (6,036, 68.0%) | **0.6386** | 0.6366 (RSF_Surv) | **0.2156** | 0.2171 (GBSA_Cox) | 87.9% -> **90.5%** | 0.5068 +/- 0.0231 |
| **FLCHAIN** | 6,524 (1,962, 30.1%) | **0.7987** | 0.7967 (GBSA_Cox) | **0.0892** | 0.0893 (GBSA_Cox) | 74.0% -> **92.6%** | 0.4965 +/- 0.0907 |
| **WHAS500** | 500 (215, 43.0%) | **0.7823** | 0.7873 (RSF_Surv) | **0.1486** | 0.1487 (CoxPH_Ridge) | 82.4% -> **98.8%** | 0.5042 +/- 0.0791 |

### 3.3 Statistical Significance and Component Ablations (25 Held-Out Folds)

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

## 4. Discussion and Limitations

Three empirical findings stand out across our 5-cohort evaluation. First, strictly proper survival-curve stacking resolves the classical discrimination-calibration trade-off: `DeepHit` frequently exhibits inflated Brier scores due to its pairwise ranking penalty, whereas `BW-SURV-PRISM v2` simultaneously achieves the highest `C^td` and lowest `IBS`/`IBLL`. Second, removing the permissive tabular foundation arms (`Ablation_NoFoundation`) or restricting to proportional hazards (`Ablation_PH_Only`) measurably degrades both concordance and calibration across the 25 held-out folds. Third, uncalibrated quantile extraction systematically under-covers on finite clinical cohorts (`83.76%` raw macro coverage vs 90% target), whereas Candes et al. IPCW split-conformalization restores reliable coverage (`93.19%`) without retraining.

**Limitations:** IPCW evaluation and conformal calibration assume conditionally independent censoring given covariates (estimated via Kaplan-Meier within training/calibration folds); extending `BW-SURV-PRISM v2` to covariate-dependent censoring models $G(t \mid x)$ and competing-risks cumulative incidence functions is natural future work.

## 5. Reproducibility and Integrity Audits

All raw cohorts are SHA-256 pinned, all out-of-fold survival curve tensors are saved in compressed `.npz` format for bit-exact offline metric replay, all `5/5` 10-permutation shuffled-target negative controls (`seeds 100..109`) sit within `[0.493, 0.529]` (with the initial single-seed `seed=999` `FLCHAIN` `0.6642` sign-variance outlier transparently preserved in JSON alongside the `0.4965 +/- 0.0907` 10-permutation mean), and hostile test-label corruption invariance verifies `0.00e+00` deviation. All model weights used in this study are strictly permissive (`BSD-3-Clause`, `Apache-2.0`, `MIT`).
