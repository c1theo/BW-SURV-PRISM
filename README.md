# BW-SURV-PRISM v2: Official 5-Cohort Clinical Survival Benchmark Suite

**Author:** Theo Coleman, [BespokeWorks AI Ltd](https://bespokeworks.ai)  
**Initiative:** *Frontiers of Intelligence* Open Clinical Oncology Research Programme  
**License:** MIT (Clean-Room Benchmark Code) / CC-BY-4.0 (Preprint Manuscript)

`BW-SURV-PRISM v2` is a strictly zero-leakage, commercial-safe, full-distribution non-proportional clinical survival framework benchmarked head-to-head against six canonical published survival families (`CoxPH`, `RSF`, `GBSA-Cox`, `DeepSurv`, `DeepHit`, `CoxTime`) and two structured ablations (`PH-Only`, `No-Foundation`) across **five SHA-256-pinned public clinical cohorts** (`METABRIC`, `GBSG`, `SUPPORT`, `FLCHAIN`, `WHAS500`; `N = 20,033` patients, `10,583` observed events, identical 5-fold event-stratified CV = `25` held-out folds).

![BW-SURV-PRISM v2 Dashboard](results/clinical_survival_prism_dashboard.png)

## Headline Verified Results (`25` Held-Out Clinical Folds)

| Model Family | Macro `C^td` (Up) | Macro Harrell C (Up) | Macro `IBS` (Down) | Macro `IBLL NLL` (Down) |
| :--- | :---: | :---: | :---: | :---: |
| **`BW-SURV-PRISM v2`** | **`0.71301` (`#1`)** | `0.70307` | **`0.16192` (`#1`)** | **`0.48651` (`#1`)** |
| `Ablation: No Foundation` | `0.71148` | `0.70223` | `0.16251` | `0.48810` |
| `TabICL2-DH` (BSD-3 Component) | `0.71033` | **`0.70477`** | `0.16258` | `0.48715` |
| `RSF` (Nelson-Aalen) | `0.70875` | `0.69716` | `0.16609` | `0.49694` |
| `Ablation: PH Only` | `0.70825` | `0.70151` | `0.16286` | `0.48907` |
| `CatBoost-AFT` (Component) | `0.70485` | `0.70456` | `0.16699` | `0.50186` |
| `CoxTime` (JMLR 2019) | `0.70287` | `0.69651` | `0.16567` | `0.49932` |
| `GBSA-Cox` (XGB-Cox) | `0.70095` | `0.70067` | `0.16451` | `0.49472` |
| `DeepHit` (AAAI 2018) | `0.69731` | `0.68828` | `0.16852` | `0.50544` |
| `SplineCox-NPH` (Component) | `0.69527` | `0.68783` | `0.16582` | `0.49799` |
| `DeepSurv` (BMC 2018) | `0.69337` | `0.69310` | `0.16986` | `0.52539` |
| `CoxPH` (Ridge) | `0.68792` | `0.68763` | `0.16688` | `0.49920` |
| `SurvivalPFN v0.1` (Apache-2.0) | `0.66248` | `0.68235` | `0.17060` | `0.51236` |

- **Unanimous `16/16` Paired 25-Fold Two-Sided Wilcoxon Sweep (`p <= 0.0393`):** `BW-SURV-PRISM v2` significantly outperforms all six published baselines and both structured ablations on **both** Antolini `C^td` and Graf IPCW-`IBS` (e.g., vs `DeepSurv` `25W-0L p=5.96e-08`, vs `DeepHit` `24W-1L / 25W-0L p<=1.19e-07`, vs `CoxTime` `22W-3L p=2.50e-04`, vs `GBSA-Cox` `23W-2L p=4.54e-05`, vs `RSF` `16W-9L p=0.0393 / 23W-2L p=5.39e-05`, vs `Ablation_PH_Only` `22W-3L p=3.76e-04`, vs `Ablation_NoFoundation` `18W-7L p=0.0136`).
- **Right-Censored Conformal Guarantees:** Candes, Lei, and Ren (JRSS-B 2023) Theorem 1 IPCW split-conformal 90% Lower Prediction Bands lift macro out-of-fold coverage from `83.76%` uncalibrated to **`93.19%`** across all five cohorts.
- **Commercial-Safe Governance:** 100% permissive open-source licenses (`TabICL v2` BSD-3-Clause, `SurvivalPFN v0.1` Apache-2.0, MIT/Apache-2.0 PyTorch/XGBoost/CatBoost/scikit-learn; ZERO `TabPFN v2.5` non-commercial checkpoints).
- **Zero-Leakage & Reproducibility:** `0.00e+00` hostile test-label corruption drift across 5/5 cohorts, `5/5` 10-permutation shuffled-target nulls in `[0.493, 0.529]`, and `5/5` automated `OP-16` verification tests (`test_clinical_survival_op16.py`).

## Repository Contents

- `BW_SURV_PRISM_PREPRINT.pdf` / `PREPRINT_MEDRXIV_DRAFT.md` / `CLINICAL_SURVIVAL_PRISM_REPORT.md`: Full camera-ready CC-BY-4.0 preprint and technical report.
- `fetch_cohorts.py`: Downloads all five official public cohorts and verifies 64-hex SHA-256 receipts (`data/manifest_clinical_survival_sha256.json`).
- `run_one_cohort.py` & `run_all_cohorts.py`: Full 5-fold strictly inside-fold benchmark harness.
- `generate_survival_report_and_plots.py`: Reproduces the 300-DPI 3-panel dashboard and tables.
- `test_clinical_survival_op16.py`: Independent offline metric replay, monotonicity, SHA-256, null-control, and Wilcoxon verification suite.
- `results/`: Full JSON receipts (`clinical_survival_prism_summary.json`, `surv_*.json`), persisted `oof_*.npz` survival curve replay tensors, and 300-DPI dashboard.

## Independent Verification

```bash
python fetch_cohorts.py
pytest -v test_clinical_survival_op16.py
```

*Note: Research benchmark prototype only; not an approved clinical medical device.*
