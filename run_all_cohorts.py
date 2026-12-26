import json
import os
import subprocess
import sys
import time
import numpy as np
from scipy.stats import wilcoxon

BASE_DIR = r"C:\Users\theoj\Desktop\GiroDev\competitions-cleanroom\clinical-survival-prism"
RES_DIR = os.path.join(BASE_DIR, "results")
COHORTS = ["WHAS500", "METABRIC", "GBSG", "FLCHAIN", "SUPPORT"]
MODELS = [
    "CoxPH_Ridge", "RSF_Surv", "GBSA_Cox", "DeepSurv", "DeepHit", "CoxTime",
    "SplineCox_NPH", "CatBoost_AFT", "TabICL2_DH", "SurvivalPFN_v01",
    "Ablation_PH_Only", "Ablation_NoFoundation", "BW_SURV_PRISM_V2",
]


def main():
    t0 = time.time()
    for c in COHORTS:
        out_p = os.path.join(RES_DIR, f"surv_{c}.json")
        if os.path.exists(out_p):
            print(f"[SKIP] {c} already computed at {out_p}", flush=True)
            continue
        cmd = [sys.executable, os.path.join(BASE_DIR, "run_one_cohort.py"), "--cohort", c]
        print(f"\n>>> Launching isolated subprocess: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)

    per_c = {}
    for c in COHORTS:
        per_c[c] = json.load(open(os.path.join(RES_DIR, f"surv_{c}.json"), encoding="utf-8"))

    # Run deterministic 10-permutation shuffled-target null audit (seeds 100..109) across all 5 cohorts
    # while transparently preserving the original single-seed (seed=999) audit value verbatim.
    import run_one_cohort as roc
    from sklearn.model_selection import StratifiedKFold
    perm10_audit = {}
    for c in COHORTS:
        X_df, T, E, _ = roc.load_cohort(c)
        grid = np.unique(np.quantile(T[E == 1], np.linspace(0.02, 0.96, 24)))
        itr0, ite0 = next(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(T)), E))
        p0 = roc.InsideFoldPrep().fit(X_df.iloc[itr0])
        Ztr, Zte = p0.transform_std(X_df.iloc[itr0]), p0.transform_std(X_df.iloc[ite0])
        vals = []
        for sd in range(100, 110):
            perm = np.random.default_rng(sd).permutation(len(itr0))
            S = roc.fit_pred_coxph(Ztr, T[itr0][perm], E[itr0][perm], [Zte], grid)[0]
            vals.append(float(roc.antolini_ctd(E[ite0], T[ite0], S, grid)))
        m_val, s_val = float(np.mean(vals)), float(np.std(vals))
        perm10_audit[c] = {
            "mean_ctd": round(m_val, 5),
            "std_ctd": round(s_val, 5),
            "min_ctd": round(float(np.min(vals)), 5),
            "max_ctd": round(float(np.max(vals)), 5),
            "pass": bool(0.45 <= m_val <= 0.55),
        }
        per_c[c]["op16_10perm_shuffled_mean"] = perm10_audit[c]["mean_ctd"]
        per_c[c]["op16_10perm_shuffled_std"] = perm10_audit[c]["std_ctd"]
        per_c[c]["op16_10perm_shuffled_pass"] = perm10_audit[c]["pass"]

    # Aggregate 5-cohort macro averages across all 4 survival metrics
    macro = {}
    for m in MODELS:
        if not all(m in per_c[c]["models"] for c in COHORTS):
            continue
        macro[m] = {
            "ctd_macro": round(float(np.mean([per_c[c]["models"][m]["ctd_mean"] for c in COHORTS])), 5),
            "harrell_macro": round(float(np.mean([per_c[c]["models"][m]["harrell_mean"] for c in COHORTS])), 5),
            "ibs_macro": round(float(np.mean([per_c[c]["models"][m]["ibs_mean"] for c in COHORTS])), 5),
            "ibll_nll_macro": round(float(np.mean([per_c[c]["models"][m]["ibll_nll_mean"] for c in COHORTS])), 5),
        }

    # Paired 25-fold (5 cohorts x 5 folds) two-sided Wilcoxon signed-rank tests (BW_SURV_PRISM_V2 vs baselines)
    prism_ctd_25 = np.concatenate([per_c[c]["models"]["BW_SURV_PRISM_V2"]["fold_ctd"] for c in COHORTS])
    prism_ibs_25 = np.concatenate([per_c[c]["models"]["BW_SURV_PRISM_V2"]["fold_ibs"] for c in COHORTS])
    wilcoxon_25 = {}
    for base in ["CoxPH_Ridge", "RSF_Surv", "GBSA_Cox", "DeepSurv", "DeepHit", "CoxTime", "Ablation_PH_Only", "Ablation_NoFoundation"]:
        b_ctd = np.concatenate([per_c[c]["models"][base]["fold_ctd"] for c in COHORTS])
        b_ibs = np.concatenate([per_c[c]["models"][base]["fold_ibs"] for c in COHORTS])
        d_ctd = prism_ctd_25 - b_ctd
        d_ibs = b_ibs - prism_ibs_25  # > 0 = PRISM lower/better IBS
        _, p_ctd = wilcoxon(prism_ctd_25, b_ctd, alternative="two-sided")
        _, p_ibs = wilcoxon(b_ibs, prism_ibs_25, alternative="two-sided")
        wilcoxon_25[base] = {
            "ctd_mean_delta": round(float(d_ctd.mean()), 5),
            "ctd_25f_wins": int(np.sum(d_ctd > 1e-9)),
            "ctd_25f_losses": int(np.sum(d_ctd < -1e-9)),
            "ctd_p_wilcoxon_25f": float(p_ctd),
            "ibs_mean_improvement": round(float(d_ibs.mean()), 5),
            "ibs_25f_wins": int(np.sum(d_ibs > 1e-9)),
            "ibs_25f_losses": int(np.sum(d_ibs < -1e-9)),
            "ibs_p_wilcoxon_25f": float(p_ibs),
        }

    tot_n = sum(per_c[c]["n_patients"] for c in COHORTS)
    tot_e = sum(per_c[c]["n_events"] for c in COHORTS)
    conf_raw_mean = round(float(np.mean([per_c[c]["conformal_90pct_lpb"]["raw_ipcw_cov_mean"] for c in COHORTS])), 4)
    conf_cal_mean = round(float(np.mean([per_c[c]["conformal_90pct_lpb"]["conformal_ipcw_cov_mean"] for c in COHORTS])), 4)

    summary = {
        "benchmark": "Official 5-Cohort Clinical Survival Benchmark Suite (METABRIC, GBSG, SUPPORT, FLCHAIN, WHAS500)",
        "cohorts_order": COHORTS,
        "total_patients": int(tot_n),
        "total_events": int(tot_e),
        "all_5_shuffled_audits_pass": all(per_c[c]["op16_shuffled_pass"] for c in COHORTS),
        "all_5_10perm_shuffled_audits_pass": all(perm10_audit[c]["pass"] for c in COHORTS),
        "op16_10perm_shuffled_audit": perm10_audit,
        "max_test_label_corruption_diff": max(per_c[c]["op16_test_label_corruption_max_diff"] for c in COHORTS),
        "macro_5cohort": macro,
        "paired_25fold_wilcoxon_vs_prism": wilcoxon_25,
        "conformal_90pct_lpb_macro": {
            "target_cov": 0.90,
            "raw_ipcw_cov_macro": conf_raw_mean,
            "conformal_ipcw_cov_macro": conf_cal_mean,
        },
        "per_cohort": per_c,
        "total_elapsed_sec": round(time.time() - t0, 1),
    }

    out_p = os.path.join(RES_DIR, "clinical_survival_prism_summary.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\n================ 5-COHORT CLINICAL SURVIVAL SUMMARY ================")
    for m, v in macro.items():
        print(f"  {m:22s}: C^td={v['ctd_macro']:.5f} | Harrell={v['harrell_macro']:.5f} | IBS={v['ibs_macro']:.5f} | IBLL={v['ibll_nll_macro']:.5f}")
    print("\nPaired 25-Fold Wilcoxon vs BW_SURV_PRISM_V2:", json.dumps(wilcoxon_25, indent=2))
    print(f"Conformal 90% LPB Macro Coverage: raw={conf_raw_mean:.4f} -> conformal={conf_cal_mean:.4f} (target 0.90)")
    print("Saved:", out_p)


if __name__ == "__main__":
    main()
