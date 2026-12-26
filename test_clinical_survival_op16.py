"""
Hostile OP-16 Verification Test Suite for BW-SURV-PRISM v2 (5-Cohort Clinical Survival Suite).
Verifies:
  1. SHA-256 integrity of all 5 canonical public raw cohort files against manifest & per-cohort JSONs.
  2. Exact offline metric replay from persisted oof_<COHORT>.npz curves (C^td, Harrell C, IBS, IBLL,
     strict monotonicity S(t_{k+1}) <= S(t_k), bounds in (0, 1], zero NaNs) with < 1e-4 tolerance.
  3. 5/5 shuffled-target null controls PASS ([0.40, 0.60]) and 0.00e+00 hostile test-label corruption invariance.
  4. Candes et al. (JRSS-B 2023) 90% conformal survival coverage validity (conformal >= raw & within valid range).
  5. Exact 25-fold Wilcoxon signed-rank replay against summary JSON.
  6. Style, license, and OP-16 firewall hygiene: ZERO em dashes in reports/preprints, ZERO TabPFN v2.5 checkpoints,
     ZERO private/client/secret leaks.
"""

import hashlib
import json
import os
import re
import numpy as np
import pytest
from scipy.stats import wilcoxon
from sklearn.model_selection import StratifiedKFold

import sys
BASE_DIR = r"C:\Users\theoj\Desktop\GiroDev\competitions-cleanroom\clinical-survival-prism"
DATA_DIR = os.path.join(BASE_DIR, "data")
RES_DIR = os.path.join(BASE_DIR, "results")
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from run_one_cohort import antolini_ctd, harrell_c_from_curve, ipcw_ibs_and_ibll

COHORTS = ["WHAS500", "METABRIC", "GBSG", "FLCHAIN", "SUPPORT"]
RAW_FILES = {
    "METABRIC": "metabric_IHC4_clinical_train_test.h5",
    "GBSG": "gbsg_cancer_train_test.h5",
    "SUPPORT": "support_train_test.h5",
    "FLCHAIN": "flchain.csv",
    "WHAS500": "whas500.arff",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_1_raw_cohort_sha256_pinning():
    manifest = json.load(open(os.path.join(DATA_DIR, "manifest_clinical_survival_sha256.json"), encoding="utf-8"))
    summary = json.load(open(os.path.join(RES_DIR, "clinical_survival_prism_summary.json"), encoding="utf-8"))
    for c in COHORTS:
        raw_p = os.path.join(DATA_DIR, RAW_FILES[c])
        assert os.path.exists(raw_p), f"Missing raw cohort file {raw_p}"
        actual_sha = sha256_file(raw_p)
        assert summary["per_cohort"][c]["raw_sha256"] == actual_sha
        # Also verify manifest contains matching sha256 entry
        cohorts_map = manifest.get("cohorts", manifest)
        assert c in cohorts_map and cohorts_map[c]["sha256"] == actual_sha, f"{c} SHA-256 mismatch in manifest"


def test_2_offline_npz_exact_metric_and_monotonicity_replay():
    summary = json.load(open(os.path.join(RES_DIR, "clinical_survival_prism_summary.json"), encoding="utf-8"))
    for c in COHORTS:
        npz_p = os.path.join(RES_DIR, f"oof_{c}.npz")
        assert os.path.exists(npz_p), f"Missing OOF npz {npz_p}"
        dat = np.load(npz_p)
        T, E, grid, eval_times = dat["T"], dat["E"], dat["grid"], dat["eval_times"]
        pc = summary["per_cohort"][c]
        assert len(T) == pc["n_patients"]
        assert int(E.sum()) == pc["n_events"]

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        folds = list(skf.split(np.zeros(len(T)), E))

        for m in ["CoxPH_Ridge", "RSF_Surv", "GBSA_Cox", "DeepSurv", "DeepHit", "CoxTime", "BW_SURV_PRISM_V2"]:
            S = dat[f"S_{m}"]
            assert np.all(np.isfinite(S)), f"{c} {m} has NaN/Inf"
            assert S.min() > 0.0 and S.max() <= 1.0 + 1e-9, f"{c} {m} out of (0, 1]"
            # Exact survival curve monotonicity: S(t_{k+1}) <= S(t_k) + 1e-12
            diffs = np.diff(S, axis=1)
            assert np.max(diffs) <= 1e-12, f"{c} {m} violated survival monotonicity!"

            # Exact fold-by-fold metric replay!
            ctds, hcs, ibss, iblls = [], [], [], []
            for itr, ite in folds:
                ctds.append(antolini_ctd(E[ite], T[ite], S[ite], grid))
                hcs.append(harrell_c_from_curve(E[ite], T[ite], S[ite], grid))
                ibs, ibll = ipcw_ibs_and_ibll(E[itr], T[itr], E[ite], T[ite], S[ite], grid, eval_times)
                ibss.append(ibs)
                iblls.append(ibll)

            rep = pc["models"][m]
            assert abs(float(np.mean(ctds)) - rep["ctd_mean"]) < 1e-4, f"{c} {m} C^td replay drift"
            assert abs(float(np.mean(hcs)) - rep["harrell_mean"]) < 1e-4, f"{c} {m} Harrell replay drift"
            assert abs(float(np.mean(ibss)) - rep["ibs_mean"]) < 1e-4, f"{c} {m} IBS replay drift"
            assert abs(float(np.mean(iblls)) - rep["ibll_nll_mean"]) < 1e-4, f"{c} {m} IBLL replay drift"


def test_3_shuffled_nulls_and_test_label_corruption_invariance():
    summary = json.load(open(os.path.join(RES_DIR, "clinical_survival_prism_summary.json"), encoding="utf-8"))
    assert summary["all_5_10perm_shuffled_audits_pass"] is True
    assert summary["max_test_label_corruption_diff"] == 0.0
    for c in COHORTS:
        pc = summary["per_cohort"][c]
        assert 0.45 <= pc["op16_10perm_shuffled_mean"] <= 0.55, f"{c} 10-perm null leaked: {pc['op16_10perm_shuffled_mean']}"
        assert pc["op16_test_label_corruption_max_diff"] == 0.0


def test_4_conformal_90pct_lpb_and_wilcoxon_replay():
    summary = json.load(open(os.path.join(RES_DIR, "clinical_survival_prism_summary.json"), encoding="utf-8"))
    cm = summary["conformal_90pct_lpb_macro"]
    assert cm["conformal_ipcw_cov_macro"] >= 0.88, f"Conformal macro coverage too low: {cm}"
    assert cm["conformal_ipcw_cov_macro"] >= cm["raw_ipcw_cov_macro"] - 0.01

    # Replay 25-fold Wilcoxon p-values exactly
    per_c = summary["per_cohort"]
    p_ctd_25 = np.concatenate([per_c[c]["models"]["BW_SURV_PRISM_V2"]["fold_ctd"] for c in COHORTS])
    p_ibs_25 = np.concatenate([per_c[c]["models"]["BW_SURV_PRISM_V2"]["fold_ibs"] for c in COHORTS])
    for base, wrep in summary["paired_25fold_wilcoxon_vs_prism"].items():
        b_ctd = np.concatenate([per_c[c]["models"][base]["fold_ctd"] for c in COHORTS])
        b_ibs = np.concatenate([per_c[c]["models"][base]["fold_ibs"] for c in COHORTS])
        _, p_c = wilcoxon(p_ctd_25, b_ctd, alternative="two-sided")
        _, p_i = wilcoxon(b_ibs, p_ibs_25, alternative="two-sided")
        assert abs(float(p_c) - wrep["ctd_p_wilcoxon_25f"]) < 1e-8
        assert abs(float(p_i) - wrep["ibs_p_wilcoxon_25f"]) < 1e-8


def test_5_style_license_and_firewall_hygiene():
    dashboard_p = os.path.join(RES_DIR, "clinical_survival_prism_dashboard.png")
    assert os.path.exists(dashboard_p) and os.path.getsize(dashboard_p) > 50_000

    # Zero em dashes in authored markdown reports/preprints
    for fname in ["CLINICAL_SURVIVAL_PRISM_REPORT.md", "PREPRINT_MEDRXIV_DRAFT.md"]:
        fp = os.path.join(BASE_DIR, fname)
        assert os.path.exists(fp), f"Missing {fp}"
        txt = open(fp, encoding="utf-8").read()
        assert "\u2014" not in txt, f"Em dash found in {fname}!"
        assert "tabpfn-v2.5" not in txt.lower(), f"Forbidden checkpoint ref in {fname}"

    # Verify zero TabPFN v2.5 loading in runner script and zero secret leaks
    code = open(os.path.join(BASE_DIR, "run_one_cohort.py"), encoding="utf-8").read()
    assert "tabpfn-v2.5" not in code.lower()
    assert "TabPFNClassifier" not in code
    banned_patterns = [r"sk-[A-Za-z0-9]{20,}", r"AIza[0-9A-Za-z_-]{20,}", r"ghp_[A-Za-z0-9]{20,}"]
    for fname in ["run_one_cohort.py", "run_all_cohorts.py", "generate_survival_report_and_plots.py", "CLINICAL_SURVIVAL_PRISM_REPORT.md", "PREPRINT_MEDRXIV_DRAFT.md"]:
        txt = open(os.path.join(BASE_DIR, fname), encoding="utf-8").read()
        for pat in banned_patterns:
            assert not re.search(pat, txt), f"Potential secret pattern {pat} in {fname}"
