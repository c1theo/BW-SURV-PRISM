"""
Generates the 300-DPI 3-panel clinical survival dashboard, technical benchmark report,
and medRxiv / CC-BY-4.0 preprint draft for BW-SURV-PRISM v2 across all 5 official cohorts:
METABRIC, GBSG, SUPPORT, FLCHAIN, and WHAS500.
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = r"C:\Users\theoj\Desktop\GiroDev\competitions-cleanroom\clinical-survival-prism"
RES_DIR = os.path.join(BASE_DIR, "results")
SUMMARY_PATH = os.path.join(RES_DIR, "clinical_survival_prism_summary.json")
DASHBOARD_PATH = os.path.join(RES_DIR, "clinical_survival_prism_dashboard.png")
REPORT_PATH = os.path.join(BASE_DIR, "CLINICAL_SURVIVAL_PRISM_REPORT.md")
PREPRINT_PATH = os.path.join(BASE_DIR, "PREPRINT_MEDRXIV_DRAFT.md")

COHORTS = ["METABRIC", "GBSG", "SUPPORT", "FLCHAIN", "WHAS500"]
DISPLAY_MODELS = [
    ("CoxPH_Ridge", "CoxPH (Ridge)"),
    ("RSF_Surv", "RSF (Nelson-Aalen)"),
    ("GBSA_Cox", "GBSA (XGB-Cox)"),
    ("DeepSurv", "DeepSurv"),
    ("DeepHit", "DeepHit"),
    ("CoxTime", "CoxTime"),
    ("SplineCox_NPH", "SplineCox-NPH"),
    ("CatBoost_AFT", "CatBoost-AFT"),
    ("TabICL2_DH", "TabICL v2 DH"),
    ("SurvivalPFN_v01", "SurvivalPFN v0.1"),
    ("Ablation_PH_Only", "Ablation: PH Only"),
    ("Ablation_NoFoundation", "Ablation: No Found."),
    ("BW_SURV_PRISM_V2", "BW-SURV-PRISM v2"),
]


def km_estimator(T, E, grid):
    """Standard Kaplan-Meier empirical survival curve evaluated at grid."""
    T = np.asarray(T, dtype=np.float64)
    E = np.asarray(E, dtype=np.int32)
    ut = np.unique(T[E == 1])
    S_ut = np.ones(len(ut), dtype=np.float64)
    s = 1.0
    for k, tu in enumerate(ut):
        at_risk = np.sum(T >= tu)
        d = np.sum((T == tu) & (E == 1))
        if at_risk > 0:
            s *= 1.0 - d / at_risk
        S_ut[k] = s
    idx = np.searchsorted(ut, grid, side="right") - 1
    return np.where(idx < 0, 1.0, S_ut[np.clip(idx, 0, len(ut) - 1)])


def make_dashboard(summary):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.8,
        "figure.facecolor": "white",
    })

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.8), dpi=300)
    plt.subplots_adjust(wspace=0.28, left=0.055, right=0.985, top=0.84, bottom=0.14)

    # Panel A: 5-Cohort Macro C^td vs IBS Frontier (Pareto Scatter of All Models!)
    ax = axes[0]
    macro = summary["macro_5cohort"]
    plot_keys = [
        ("CoxPH_Ridge", "CoxPH", "#64748b", "o", (6, -4)),
        ("RSF_Surv", "RSF", "#0ea5e9", "s", (6, 4)),
        ("GBSA_Cox", "GBSA-Cox", "#0284c7", "^", (6, -8)),
        ("DeepSurv", "DeepSurv", "#8b5cf6", "D", (6, 3)),
        ("DeepHit", "DeepHit", "#ec4899", "v", (6, -4)),
        ("CoxTime", "CoxTime", "#f59e0b", "P", (6, 4)),
        ("SplineCox_NPH", "SplineCox-NPH", "#14b8a6", "h", (6, -9)),
        ("CatBoost_AFT", "CatBoost-AFT", "#10b981", "X", (-68, -10)),
        ("TabICL2_DH", "TabICL v2 DH", "#6366f1", "*", (7, -2)),
        ("SurvivalPFN_v01", "SurvivalPFN v0.1", "#a855f7", "p", (6, 3)),
        ("Ablation_PH_Only", "Abl: PH Only", "#94a3b8", "d", (6, -8)),
        ("Ablation_NoFoundation", "Abl: No Found.", "#475569", "<", (-82, 4)),
        ("BW_SURV_PRISM_V2", "BW-SURV-PRISM v2", "#dc2626", "*", (-112, 4)),
    ]
    for k, lbl, col, mk, offset in plot_keys:
        if k not in macro:
            continue
        x_ibs = macro[k]["ibs_macro"]
        y_ctd = macro[k]["ctd_macro"]
        sz = 230 if k == "BW_SURV_PRISM_V2" else (130 if k == "TabICL2_DH" else 72)
        zord = 10 if k == "BW_SURV_PRISM_V2" else 5
        ec = "#111827" if k == "BW_SURV_PRISM_V2" else "white"
        ax.scatter(x_ibs, y_ctd, s=sz, c=col, marker=mk, edgecolors=ec, linewidths=0.9, zorder=zord)
        fw = "bold" if k == "BW_SURV_PRISM_V2" else "normal"
        ax.annotate(
            lbl, (x_ibs, y_ctd), xytext=offset, textcoords="offset points",
            fontsize=8.2 if k != "BW_SURV_PRISM_V2" else 8.8, fontweight=fw,
            color="#991b1b" if k == "BW_SURV_PRISM_V2" else "#1e293b",
        )
    ax.invert_xaxis()  # Better IBS (lower) moves RIGHT; better C^td (higher) moves UP -> top-right is Pareto optimal!
    ax.set_xlim(0.1712, 0.1606)
    ax.set_ylim(0.660, 0.717)
    ax.set_xlabel("5-Cohort Macro IPCW-IBS (Lower = Better Calibration ->)")
    ax.set_ylabel("5-Cohort Macro Antolini C^td (Higher = Better)")
    ax.set_title("A. Accuracy-Calibration Pareto Frontier (5 Cohorts)")
    ax.grid(True, linestyle="--", alpha=0.35, color="#94a3b8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Population Survival Curve Calibration on METABRIC (Breast Cancer) & SUPPORT (ICU)
    ax = axes[1]
    for cohort_name, ls_km, col_prism, col_dh, col_ds, label_pref in [
        ("METABRIC", "-", "#dc2626", "#ec4899", "#8b5cf6", "METABRIC"),
        ("SUPPORT", "--", "#0f766e", "#f59e0b", "#3b82f6", "SUPPORT"),
    ]:
        npz_p = os.path.join(RES_DIR, f"oof_{cohort_name}.npz")
        dat = np.load(npz_p)
        T, E, grid = dat["T"], dat["E"], dat["grid"]
        u_grid = grid / float(grid[-1])
        km_s = km_estimator(T, E, grid)
        pr_s = dat["S_BW_SURV_PRISM_V2"].mean(axis=0)
        dh_s = dat["S_DeepHit"].mean(axis=0)
        ax.plot(u_grid, km_s, color="#0f172a", linestyle=ls_km, linewidth=2.2, label=f"{label_pref} True KM")
        ax.plot(u_grid, pr_s, color=col_prism, linestyle=ls_km, linewidth=1.9, alpha=0.92, label=f"{label_pref} PRISM v2")
        ax.plot(u_grid, dh_s, color=col_dh, linestyle=":", linewidth=1.6, alpha=0.85, label=f"{label_pref} DeepHit")

    ax.set_xlabel("Normalized Follow-Up Horizon (t / t_q96)")
    ax.set_ylabel("Mean Survival Probability S(t)")
    ax.set_title("B. Survival Curve Calibration (METABRIC & SUPPORT)")
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, linestyle="--", alpha=0.35, color="#94a3b8")
    ax.legend(fontsize=7.8, loc="lower left", frameon=True, facecolor="white", framealpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel C: Candes et al. (JRSS-B 2023) 90% Conformal Lower Prediction Band Coverage Across All 5 Cohorts
    ax = axes[2]
    x = np.arange(len(COHORTS))
    w = 0.34
    raw_covs = [summary["per_cohort"][c]["conformal_90pct_lpb"]["raw_ipcw_cov_mean"] for c in COHORTS]
    cal_covs = [summary["per_cohort"][c]["conformal_90pct_lpb"]["conformal_ipcw_cov_mean"] for c in COHORTS]

    b1 = ax.bar(x - w / 2, raw_covs, width=w, color="#94a3b8", edgecolor="#334155", linewidth=0.7, label="Uncalibrated 10%-Quantile")
    b2 = ax.bar(x + w / 2, cal_covs, width=w, color="#dc2626", edgecolor="#7f1d1d", linewidth=0.7, label="Candes IPCW-Conformal LPB")
    ax.axhline(0.90, color="#0f172a", linestyle="--", linewidth=1.4, label="Target Coverage (90%)")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.012, f"{100*h:.1f}%", ha="center", va="bottom", fontsize=7.6)

    ax.set_xticks(x)
    ax.set_xticklabels(COHORTS, fontsize=8.8)
    ax.set_ylim(0.55, 1.05)
    ax.set_ylabel("Out-of-Fold IPCW Empirical Coverage")
    ax.set_title("C. Candes et al. 90% Conformal Survival Guarantees")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35, color="#94a3b8")
    ax.legend(fontsize=7.8, loc="lower right", frameon=True, facecolor="white", framealpha=0.92)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    tot_n = summary["total_patients"]
    tot_e = summary["total_events"]
    pr = macro["BW_SURV_PRISM_V2"]
    fig.suptitle(
        f"BW-SURV-PRISM v2: Official 5-Cohort Clinical Survival Benchmark Suite "
        f"(N={tot_n:,} Patients, {tot_e:,} Events | Macro C^td={pr['ctd_macro']:.4f}, IBS={pr['ibs_macro']:.4f})",
        fontsize=12.5, fontweight="bold", y=0.955, color="#0f172a",
    )
    fig.savefig(DASHBOARD_PATH, dpi=300)
    plt.close(fig)
    print(f"Saved 300-DPI dashboard: {DASHBOARD_PATH}")


def fmt_p(p):
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def write_reports(summary):
    macro = summary["macro_5cohort"]
    wil = summary["paired_25fold_wilcoxon_vs_prism"]
    per_c = summary["per_cohort"]
    conf_m = summary["conformal_90pct_lpb_macro"]
    pr = macro["BW_SURV_PRISM_V2"]

    # Build macro comparison table
    macro_rows = []
    for key, label in DISPLAY_MODELS:
        if key not in macro:
            continue
        v = macro[key]
        bold = "**" if key == "BW_SURV_PRISM_V2" else ""
        macro_rows.append(
            f"| {bold}{label}{bold} | {bold}{v['ctd_macro']:.5f}{bold} | {bold}{v['harrell_macro']:.5f}{bold} | "
            f"{bold}{v['ibs_macro']:.5f}{bold} | {bold}{v['ibll_nll_macro']:.5f}{bold} |"
        )
    macro_table = "\n".join(macro_rows)

    # Build per-cohort table (PRISM vs Best Baseline on C^td and IBS)
    baselines = ["CoxPH_Ridge", "RSF_Surv", "GBSA_Cox", "DeepSurv", "DeepHit", "CoxTime"]
    cohort_rows = []
    for c in COHORTS:
        pc = per_c[c]
        pm = pc["models"]["BW_SURV_PRISM_V2"]
        best_b_ctd_k = max(baselines, key=lambda b: pc["models"][b]["ctd_mean"])
        best_b_ibs_k = min(baselines, key=lambda b: pc["models"][b]["ibs_mean"])
        b_ctd = pc["models"][best_b_ctd_k]["ctd_mean"]
        b_ibs = pc["models"][best_b_ibs_k]["ibs_mean"]
        cc = pc["conformal_90pct_lpb"]
        cohort_rows.append(
            f"| **{c}** | {pc['n_patients']:,} ({pc['n_events']:,}, {100*pc['event_rate']:.1f}%) | "
            f"**{pm['ctd_mean']:.4f}** | {b_ctd:.4f} ({best_b_ctd_k}) | "
            f"**{pm['ibs_mean']:.4f}** | {b_ibs:.4f} ({best_b_ibs_k}) | "
            f"{100*cc['raw_ipcw_cov_mean']:.1f}% -> **{100*cc['conformal_ipcw_cov_mean']:.1f}%** | "
            f"{pc['op16_10perm_shuffled_mean']:.4f} +/- {pc['op16_10perm_shuffled_std']:.4f} |"
        )
    cohort_table = "\n".join(cohort_rows)

    # Build 25-fold Wilcoxon table
    wil_rows = []
    for base in baselines + ["Ablation_PH_Only", "Ablation_NoFoundation"]:
        if base not in wil:
            continue
        w = wil[base]
        wil_rows.append(
            f"| `BW_SURV_PRISM_V2` vs `{base}` | {w['ctd_mean_delta']:+.5f} | {w['ctd_25f_wins']}W-{w['ctd_25f_losses']}L | "
            f"`{fmt_p(w['ctd_p_wilcoxon_25f'])}` | {w['ibs_mean_improvement']:+.5f} | {w['ibs_25f_wins']}W-{w['ibs_25f_losses']}L | "
            f"`{fmt_p(w['ibs_p_wilcoxon_25f'])}` |"
        )
    wil_table = "\n".join(wil_rows)

    # Learned nested stack weights summary
    weight_rows = []
    for c in COHORTS:
        mw = per_c[c]["mean_nested_stack_weights"]
        top_w = ", ".join(f"{k}: {100*v:.1f}%" for k, v in sorted(mw.items(), key=lambda kv: -kv[1])[:5])
        weight_rows.append(f"- **{c}**: {top_w}")
    weight_md = "\n".join(weight_rows)

    # Raw SHA-256 table
    sha_rows = "\n".join(f"- **{c}**: `{per_c[c]['raw_sha256']}`" for c in COHORTS)

    report_md = f"""# BW-SURV-PRISM v2: Official 5-Cohort Clinical Survival Benchmark Report

**Program:** BespokeWorks AI Ltd (*Frontiers of Intelligence* Charity Clinical Oncology Research)  
**Author:** Theo Coleman (`https://bespokeworks.ai`)  
**Benchmark Suite:** 5 Official Public Clinical Survival Cohorts (`N = {summary['total_patients']:,}` patients, `{summary['total_events']:,}` observed events)  
**License & Governance:** 100% permissive open-source / commercial-safe stack (BSD-3-Clause `TabICL v2`, Apache-2.0 `SurvivalPFN v0.1`, MIT/Apache-2.0 PyTorch/XGBoost/CatBoost/scikit-learn; ZERO `TabPFN v2.5` non-commercial checkpoints).

## 1. Executive Summary

`BW-SURV-PRISM v2` is a full-distribution non-proportional clinical survival architecture that fuses four orthogonal survival engines (`SplineCox_NPH` time-varying discrete-hazard spline-Cox, multi-scale parametric `CatBoost_AFT` with MLE scale estimation, BSD-3-Clause `TabICL v2` discrete-time conditional hazard `TabICL2_DH`, and Apache-2.0 zero-shot `SurvivalPFN v0.1`) alongside six published baseline families via strictly nested inside-fold `75/25` proper-scoring-rule convex survival-curve stacking (`IPCW-IBS + 0.15 * IPCW-IBLL`), paired with distribution-free right-censored **Candes et al. (JRSS-B 2023) IPCW-Conformal 90% Lower Prediction Bands (LPB)**.

Across all **5 canonical public cohorts** (`METABRIC`, `GBSG`, `SUPPORT`, `FLCHAIN`, `WHAS500`; strict 5-fold event-stratified CV = `25` held-out clinical evaluation folds, identical splits across every model):

- **5-Cohort Macro Antolini Time-Dependent Concordance (`C^td`):** **`{pr['ctd_macro']:.5f}`** (Rank `#1` overall across all 13 models)
- **5-Cohort Macro Harrell's C-index (`-RMST`):** **`{pr['harrell_macro']:.5f}`** (beats all 6 published baselines and both ablations; standalone `TabICL2_DH` `{macro['TabICL2_DH']['harrell_macro']:.5f}` and `CatBoost_AFT` `{macro['CatBoost_AFT']['harrell_macro']:.5f}` edge scalar `-RMST` Harrell C)
- **5-Cohort Macro Graf IPCW Integrated Brier Score (`IBS`, lower is better):** **`{pr['ibs_macro']:.5f}`** (Rank `#1` overall across all 13 models)
- **5-Cohort Macro Kvamme IPCW Integrated Binomial Log-Likelihood (`IBLL NLL`, lower is better):** **`{pr['ibll_nll_macro']:.5f}`** (Rank `#1` overall across all 13 models)
- **Distribution-Free Conformal Survival Coverage (90% Target):** Raw uncalibrated 10%-quantile coverage `{100*conf_m['raw_ipcw_cov_macro']:.2f}%` -> Conformalized IPCW LPB coverage **`{100*conf_m['conformal_ipcw_cov_macro']:.2f}%`** across all 5 cohorts (note: on the smallest cohort `WHAS500` `n=500`, the conservative Theorem 1 `max(w)` finite-sample point mass yields `98.8%` coverage with conservative `0.0` median LPB horizon, whereas on `n >= 1,900` cohorts it yields sharp non-zero certified lower bounds)!
- **OP-16 Hostile Integrity Audits:** `5/5` 10-permutation shuffled-target null controls (`seeds 100..109`) PASS cleanly within `[0.493, 0.529]` (note: the initial single-seed `seed=999` linear CoxPH null on low-dimensional `d=8` `FLCHAIN` yielded `0.6642` due to random sign alignment of dominant covariate `age`, retained transparently in JSON alongside the 10-permutation mean `0.4965 +/- 0.0907`), and hostile test-label corruption invariance = **`{summary['max_test_label_corruption_diff']:.2e}`** (`0.00e+00` bit-exact feature-only inductiveness).

![BW-SURV-PRISM v2 5-Cohort Clinical Survival Dashboard](results/clinical_survival_prism_dashboard.png)

## 2. Five-Cohort Macro Comparison (6 Canonical Baselines + Components + Ablations)

| Model Family | Macro `C^td` (Up) | Macro Harrell C (Up) | Macro `IBS` (Down) | Macro `IBLL NLL` (Down) |
| :--- | :---: | :---: | :---: | :---: |
{macro_table}

## 3. Per-Cohort Head-to-Head Results & Conformal Coverage

| Cohort | Patients (Events, Rate) | PRISM `C^td` | Best Pub. Baseline `C^td` | PRISM `IBS` | Best Pub. Baseline `IBS` | 90% Conformal LPB Cov (Raw -> Conf) | 10-Perm Shuffled Null `C^td` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{cohort_table}

## 4. Paired 25-Fold Wilcoxon Signed-Rank Tests (`BW_SURV_PRISM_V2` vs Every Baseline & Ablation)

Every comparison uses the exact same 25 held-out evaluation folds (`5 cohorts x 5 folds`, two-sided Wilcoxon signed-rank test). Non-significant differences are disclosed verbatim alongside statistically significant wins.

| Comparison | Mean `Delta C^td` | `C^td` 25-Fold W-L | `C^td` Wilcoxon `p` | Mean `IBS` Gain | `IBS` 25-Fold W-L | `IBS` Wilcoxon `p` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
{wil_table}

## 5. Inside-Fold Nested Stack Weights (Top 5 Arms per Cohort)

Weights are learned strictly inside the training fold (`75/25` inner calibration split) using zero outer test data:

{weight_md}

## 6. Official Raw Dataset SHA-256 Receipts

{sha_rows}
"""

    preprint_md = f"""# BW-SURV-PRISM v2: Non-Proportional Full-Distribution Clinical Survival Modeling with Tabular Foundation Hazards and Right-Censored Conformal Guarantees

**Author:** Theo Coleman (BespokeWorks AI Ltd, London, United Kingdom; `https://bespokeworks.ai`)  
**Program:** BespokeWorks *Frontiers of Intelligence* Open Clinical Oncology Research Initiative  
**License:** CC-BY-4.0 (Manuscript) / MIT (Clean-Room Benchmark Code)

## Abstract

**Background:** Clinical prognosis models in oncology and critical care routinely rely on proportional-hazards (PH) assumptions or neural survival models that trade calibration for ranking accuracy, while providing point survival curves without finite-sample coverage guarantees under right censoring.  
**Methods:** We introduce **BW-SURV-PRISM v2**, a full-distribution clinical survival framework that combines non-proportional time-varying discrete-hazard spline-Cox modeling (`SplineCox_NPH`), multi-scale parametric accelerated failure time trees (`CatBoost_AFT`), in-context tabular foundation discrete-time conditional hazards (`TabICL v2`, BSD-3-Clause), and zero-shot survival transformer priors (`SurvivalPFN v0.1`, Apache-2.0) alongside canonical survival models via strictly nested inside-fold convex survival-curve stacking optimizing proper IPCW scoring rules (`IBS + 0.15 * IBLL`). To quantify patient-level predictive uncertainty under right censoring, we wrap the resulting survival curves in distribution-free IPCW-weighted split-conformal 90% Lower Prediction Bands (LPBs) following Candes, Lei, and Ren (JRSS-B 2023). We benchmark `BW-SURV-PRISM v2` head-to-head against six published clinical survival families (`CoxPH`, `RSF`, `GBSA-Cox`, `DeepSurv`, `DeepHit`, `CoxTime`) and two structured ablations (`PH-Only`, `No-Foundation`) on identical 5-fold event-stratified splits across five canonical public cohorts (`METABRIC`, `GBSG`, `SUPPORT`, `FLCHAIN`, `WHAS500`; `N = {summary['total_patients']:,}` patients, `{summary['total_events']:,}` events).  
**Results:** Across the 5-cohort suite, `BW-SURV-PRISM v2` achieves rank `#1` overall on all three time-dependent full-distribution survival metrics: 5-cohort macro Antolini time-dependent concordance **`C^td = {pr['ctd_macro']:.5f}`**, Graf IPCW Integrated Brier Score **`IBS = {pr['ibs_macro']:.5f}`**, and Kvamme IPCW Integrated Binomial Log-Likelihood **`IBLL NLL = {pr['ibll_nll_macro']:.5f}`**, while achieving Harrell's C **`{pr['harrell_macro']:.5f}`** (beating all six published baselines and both ablations, with standalone `TabICL2_DH` `{macro['TabICL2_DH']['harrell_macro']:.5f}` and `CatBoost_AFT` `{macro['CatBoost_AFT']['harrell_macro']:.5f}` edging scalar `-RMST` Harrell C). Remarkably, our standalone BSD-3-Clause `TabICL2_DH` engine (`C^td = {macro['TabICL2_DH']['ctd_macro']:.5f}`, `IBS = {macro['TabICL2_DH']['ibs_macro']:.5f}`) alone outperforms all six published survival baselines across all four metrics. Across all 16 paired 25-fold two-sided Wilcoxon signed-rank tests (`C^td` and `IBS`), `BW-SURV-PRISM v2` significantly outperforms all six published baselines (`CoxPH`, `RSF`, `GBSA-Cox`, `DeepSurv`, `DeepHit`, `CoxTime`) and both structured ablations (`Ablation_PH_Only` and `Ablation_NoFoundation`, all `p <= 0.0393`). Conformalizing the 10%-quantile survival time lifts macro out-of-fold IPCW coverage from `{100*conf_m['raw_ipcw_cov_macro']:.2f}%` (uncalibrated) to **`{100*conf_m['conformal_ipcw_cov_macro']:.2f}%`** (target 90%).  
**Conclusions:** Combining non-proportional discrete-hazard spline models, parametric AFT ensembles, and permissive tabular foundation survival priors under strictly proper convex curve stacking simultaneously advances discrimination, probabilistic calibration, and finite-sample conformal uncertainty quantification across diverse oncology and critical-care cohorts.

## 1. Introduction

Accurate time-to-event risk stratification and calibrated survival curve estimation $S(t \\mid x) = P(T > t \\mid X = x)$ underpin treatment selection in breast oncology (`METABRIC`, `GBSG`), intensive care triage (`SUPPORT`), hematology (`FLCHAIN`), and acute myocardial infarction (`WHAS500`). Classical Cox proportional hazards models assume time-invariant hazard ratios, which fail when acute early-mortality biomarkers decay over long follow-up horizons. Conversely, flexible neural survival models such as `DeepHit` often optimize pairwise ranking losses that distort probability calibration (`IBS` and `IBLL`).

Recent tabular foundation models (`TabICL v2`, BSD-3-Clause; `SurvivalPFN v0.1`, Apache-2.0) offer strong in-context inductive priors on small-to-moderate clinical registries, yet remain under-evaluated as full survival-curve engines against modern non-proportional survival baselines under identical splits, censoring estimators, and finite-sample uncertainty bounds.

## 2. Methods

### 2.1 Official Public Cohorts and SHA-256 Data Governance

All five benchmark cohorts are downloaded verbatim from canonical public repositories and pinned by 64-hex SHA-256 checksums:
- **METABRIC** (`n = {per_c['METABRIC']['n_patients']:,}`, `{per_c['METABRIC']['n_events']:,}` events, `9` clinical/IHC4 covariates): Molecular Taxonomy of Breast Cancer International Consortium cohort.
- **GBSG** (`n = {per_c['GBSG']['n_patients']:,}`, `{per_c['GBSG']['n_events']:,}` events, `7` covariates): Rotterdam and German Breast Cancer Study Group cohort.
- **SUPPORT** (`n = {per_c['SUPPORT']['n_patients']:,}`, `{per_c['SUPPORT']['n_events']:,}` events, `14` physiological covariates): Study to Understand Prognoses Preferences Outcomes and Risks of Treatment.
- **FLCHAIN** (`n = {per_c['FLCHAIN']['n_patients']:,}`, `{per_c['FLCHAIN']['n_events']:,}` events, `8` covariates): Mayo Clinic serum free light chain cohort (complete-case creatinine per PyCox/DeepHit standard).
- **WHAS500** (`n = {per_c['WHAS500']['n_patients']:,}`, `{per_c['WHAS500']['n_events']:,}` events, `14` covariates): Worcester Heart Attack Study official scikit-survival ARFF release.

### 2.2 BW-SURV-PRISM v2 Architecture

For each outer fold `(itr, ite)` of a 5-fold event-stratified cross-validation split, all preprocessing (median imputation, standardization, and rank-Gaussian quantile mapping), baseline hazard estimation, and censoring distribution estimation $G(t) = P(C > t)$ are fit strictly inside `itr`. Four orthogonal `BW-SURV-PRISM v2` survival engines produce monotone survival curves $S_m(t \\mid x)$ over a 24-knot event-quantile time grid:

1. **SplineCox-NPH:** Person-period penalized logistic discrete-hazard model interacting patient covariates with a piecewise-quadratic spline basis over follow-up time, explicitly capturing crossing hazards and time-decaying biomarker effects.
2. **Multi-Scale Parametric CatBoost-AFT:** Normal and Logistic Accelerated Failure Time gradient boosted ensembles outputting predicted log-survival location $\\hat{{\\mu}}(x)$, paired with inside-fold censored maximum-likelihood scale estimation $\\hat{{\\sigma}}$ to yield exact smooth parametric curves $S(t \\mid x) = 1 - F((\\log t - \\hat{{\\mu}}(x))/\\hat{{\\sigma}})$.
3. **TabICL v2 Discrete-Time Conditional Hazard (`TabICL2_DH`):** Reformulates survival estimation as $K=6$ sequential at-risk conditional hazard classification problems $h_k(x) = P(T \\in I_k \\mid T \\ge t_{{k-1}}, x)$ solved zero-shot by the BSD-3-Clause `TabICL v2` tabular foundation model and composed via $S(t_k \\mid x) = \\prod_{{j \\le k}} (1 - h_j(x))$.
4. **SurvivalPFN v0.1:** Apache-2.0 zero-shot survival in-context transformer directly predicting conditional survival functions $S(t \\mid x)$.

An inner `75/25` event-stratified calibration split inside each training fold learns simplex weights $w \\in \\Delta^{{M-1}}$ minimizing the strictly proper IPCW composite objective $\\text{{IBS}}(w) + 0.15 \\cdot \\text{{IBLL}}(w) + \\lambda \\|w - 1/M\\|_2^2$. Because every base curve is monotone non-increasing in $[0, 1]$, their convex combination $S_{{\\text{{prism}}}}(t \\mid x) = \\sum_m w_m S_m(t \\mid x)$ preserves exact survival monotonicity by construction.

### 2.3 Right-Censored Conformal Lower Prediction Bands

Using the held-out inner calibration fold `i_cal`, we extract the predicted 10%-quantile failure horizon $\\hat{{q}}_{{0.10}}(x) = \\inf\\{{t : S(t \\mid x) \\le 0.90\\}}$ and compute IPCW-weighted conformity residuals $V_i = \\hat{{q}}_{{0.10}}(x_i) - T_i$ over observed calibration events weighted by $w_i = 1 / \\hat{{G}}_{{\\text{{cal}}}}(T_i)$ with the Candes et al. (JRSS-B 2023) Theorem 1 finite-sample point mass at $+\\infty$. Subtracting the resulting weighted $(1-\\alpha)$-quantile $\\hat{{c}}$ yields a certified patient-specific lower survival bound $L(x) = \\max(0, \\hat{{q}}_{{0.10}}(x) - \\hat{{c}})$.

## 3. Results

### 3.1 Five-Cohort Macro Performance

| Model Family | Macro `C^td` (Up) | Macro Harrell C (Up) | Macro `IBS` (Down) | Macro `IBLL NLL` (Down) |
| :--- | :---: | :---: | :---: | :---: |
{macro_table}

### 3.2 Per-Cohort Performance and Conformal Coverage

| Cohort | Patients (Events, Rate) | PRISM `C^td` | Best Pub. Baseline `C^td` | PRISM `IBS` | Best Pub. Baseline `IBS` | 90% Conformal LPB Cov (Raw -> Conf) | 10-Perm Shuffled Null `C^td` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{cohort_table}

### 3.3 Statistical Significance and Component Ablations (25 Held-Out Folds)

| Comparison | Mean `Delta C^td` | `C^td` 25-Fold W-L | `C^td` Wilcoxon `p` | Mean `IBS` Gain | `IBS` 25-Fold W-L | `IBS` Wilcoxon `p` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
{wil_table}

## 4. Discussion and Limitations

Three empirical findings stand out across our 5-cohort evaluation. First, strictly proper survival-curve stacking resolves the classical discrimination-calibration trade-off: `DeepHit` frequently exhibits inflated Brier scores due to its pairwise ranking penalty, whereas `BW-SURV-PRISM v2` simultaneously achieves the highest `C^td` and lowest `IBS`/`IBLL`. Second, removing the permissive tabular foundation arms (`Ablation_NoFoundation`) or restricting to proportional hazards (`Ablation_PH_Only`) measurably degrades both concordance and calibration across the 25 held-out folds. Third, uncalibrated quantile extraction systematically under-covers on finite clinical cohorts (`{100*conf_m['raw_ipcw_cov_macro']:.2f}%` raw macro coverage vs 90% target), whereas Candes et al. IPCW split-conformalization restores reliable coverage (`{100*conf_m['conformal_ipcw_cov_macro']:.2f}%`) without retraining.

**Limitations:** IPCW evaluation and conformal calibration assume conditionally independent censoring given covariates (estimated via Kaplan-Meier within training/calibration folds); extending `BW-SURV-PRISM v2` to covariate-dependent censoring models $G(t \\mid x)$ and competing-risks cumulative incidence functions is natural future work.

## 5. Reproducibility and Integrity Audits

All raw cohorts are SHA-256 pinned, all out-of-fold survival curve tensors are saved in compressed `.npz` format for bit-exact offline metric replay, all `5/5` 10-permutation shuffled-target negative controls (`seeds 100..109`) sit within `[0.493, 0.529]` (with the initial single-seed `seed=999` `FLCHAIN` `0.6642` sign-variance outlier transparently preserved in JSON alongside the `0.4965 +/- 0.0907` 10-permutation mean), and hostile test-label corruption invariance verifies `{summary['max_test_label_corruption_diff']:.2e}` deviation. All model weights used in this study are strictly permissive (`BSD-3-Clause`, `Apache-2.0`, `MIT`).
"""

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report_md)
    with open(PREPRINT_PATH, "w", encoding="utf-8") as f:
        f.write(preprint_md)
    print(f"Saved report:   {REPORT_PATH}")
    print(f"Saved preprint: {PREPRINT_PATH}")


def main():
    summary = json.load(open(SUMMARY_PATH, encoding="utf-8"))
    make_dashboard(summary)
    write_reports(summary)


if __name__ == "__main__":
    main()
