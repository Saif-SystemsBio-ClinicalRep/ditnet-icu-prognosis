#!/usr/bin/env python3
"""
02d_v7_complete_suite.py
========================
Canonical GPU Benchmark, Statistical Audit, and V7 Parity Suite (NVIDIA RTX 4080 SUPER).

Closes all 6 mandatory methodological & statistical upgrades in a single deterministic run:
  0. Stay-length (<48h) & hospital density audit on PhysioNet 2012 & eICU-CRD Demo.
  1. Cadence-free tabular baselines (XGBoost_PhysOnly, LightGBM_PhysOnly) + fair neural
     comparators (TimeTransformer_uPhys, GRUD_uPhys) across ALL benchmarks:
       - Clean transfers (P19 BIDMC<->Emory h=4,6,12; P12 LOTO; P12->eICU; Matched APACHE)
       - 80% Laboratory Dropout Stress Test (with identical source Platt calibration)
       - Independent Post-Hoc Leakage Probes (all models on BOTH transfers)
       - Complete Ablation Table (V-REx removed from primary DIT-Net; all nHSIC filled)
       - Runtime & Complexity table (all 14 models)
  2. Direct Mask-Intervention (Pure Cadence-Shift) Test:
       - Intervention A: Redundant-sampling thinning within 0.20 SD band (M, Delta, X_last, u_phys)
       - Intervention B1: Pure Mask/Gap Perturbation (X_last fixed; M/Delta thinned -> u_phys/M_bar updated)
       - Intervention B2: Pure Temporal-Gate Shift (X_last & u_phys fixed; only M/Delta perturbed)
  3. Audited LR-CP Conformal Prediction (class-balanced domain clf without N_cal/N_tgt bug).
  4. 2,000-resample Patient Stratified & Hospital-Clustered Bootstrap 95% CIs, Valid
     Seed-Averaged Ensemble DeLong + Single-Seed Median (Min-Max) DeLong p-values, and
     Alert-Level Clinical Operating Table (Sens, PPV, NNE at 80% & 90% Specificity).
  5. Canonical unified export ensuring Table 2 and Appendix Table A.2 match identically at h=6h,
     and DCA extended uniformly over p_t in [0.02, 0.35].
"""

from __future__ import annotations

import importlib
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, StratifiedShuffleSplit, cross_val_predict
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent))
exp02 = importlib.import_module("02_run_experiments")
from models import (
    HEALTHY_NORM_RAW,
    LRConformalCalibrator,
    compute_organ_counterfactuals,
    compute_phys_summary,
    normalized_hsic_loss,
)

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW = BASE_DIR / "data" / "raw"
DATA_PROC = BASE_DIR / "data" / "aiim_processed"
TAB_DIR = BASE_DIR / "results_aiim" / "tables"
CACHE_DIR = BASE_DIR / "results_aiim" / "cache"
DEVICE = exp02.DEVICE
SEEDS = exp02.SEEDS  # [42, 101, 202, 303, 404]

# Canonical V7 DIT-Net hyperparameters (dead V-REx removed from primary objective)
DITNET_CFG = dict(
    lambda_dis=0.08,
    lambda_cmmd=0.12,
    lambda_vrex=0.0,
    lambda_aux=0.10,
    practice_drop_p=0.5,
    use_unprotected_obs=False,
)


# ─── TABULAR SUITE WITH PHYS-ONLY CONTROLS ───────────────────────────────────────

def run_tabular_suite(
    X_raw_tr: np.ndarray, X_last_tr: np.ndarray, M_tr: np.ndarray, S_tr: np.ndarray, y_tr: np.ndarray,
    X_raw_val: np.ndarray, X_last_val: np.ndarray, M_val: np.ndarray, S_val: np.ndarray, y_val: np.ndarray,
    test_dict: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    seed: int = 42,
) -> Dict[str, Dict[str, Any]]:
    tr_full = exp02.build_tabular_summary(X_raw_tr, X_last_tr, M_tr, S_tr, include_missing_rate=True)
    val_full = exp02.build_tabular_summary(X_raw_val, X_last_val, M_val, S_val, include_missing_rate=True)
    tr_phys, val_phys = tr_full[:, :146], val_full[:, :146]

    imp_full = SimpleImputer(strategy="median").fit(tr_full)
    tr_full_i, val_full_i = imp_full.transform(tr_full), imp_full.transform(val_full)
    imp_phys = SimpleImputer(strategy="median").fit(tr_phys)
    tr_phys_i, val_phys_i = imp_phys.transform(tr_phys), imp_phys.transform(val_phys)

    sc_full = StandardScaler().fit(tr_full_i)
    tr_full_s, val_full_s = sc_full.transform(tr_full_i), sc_full.transform(val_full_i)

    test_full_i, test_phys_i, test_full_s = {}, {}, {}
    for k, (Xr, Xl, Mt, St) in test_dict.items():
        tf = exp02.build_tabular_summary(Xr, Xl, Mt, St, include_missing_rate=True)
        tfi = imp_full.transform(tf)
        test_full_i[k] = tfi
        test_phys_i[k] = imp_phys.transform(tf[:, :146])
        test_full_s[k] = sc_full.transform(tfi)

    out: Dict[str, Dict[str, Any]] = {}

    # LogisticRegression
    t0 = time.perf_counter()
    lr_clf = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=seed)
    lr_clf.fit(tr_full_s, y_tr)
    tr_t = time.perf_counter() - t0
    ti0 = time.perf_counter()
    lr_val = lr_clf.decision_function(val_full_s)
    lr_tests = {k: lr_clf.decision_function(v) for k, v in test_full_s.items()}
    inf_ms = ((time.perf_counter() - ti0) * 1000.0) / max(len(val_full_s) + sum(len(v) for v in test_full_s.values()), 1)
    out["LogisticRegression"] = {
        "val_logits": lr_val, "test_logits": lr_tests,
        "train_time_s": tr_t, "inf_ms": float(inf_ms), "n_params": tr_full_s.shape[1] + 1,
    }

    def _to_logit(clf, X_):
        p = np.clip(clf.predict_proba(X_)[:, 1], 1e-6, 1.0 - 1e-6)
        return np.log(p / (1.0 - p))

    if HAS_XGB:
        for mname, tr_x, va_x, te_map, imp_obj, inc_mr in [
            ("XGBoost", tr_full_i, val_full_i, test_full_i, imp_full, True),
            ("XGBoost_PhysOnly", tr_phys_i, val_phys_i, test_phys_i, imp_phys, False),
        ]:
            t0 = time.perf_counter()
            clf = xgb.XGBClassifier(
                n_estimators=400, max_depth=4, learning_rate=0.04,
                subsample=0.8, colsample_bytree=0.8,
                tree_method="hist", device="cuda" if torch.cuda.is_available() else "cpu",
                eval_metric="auc", early_stopping_rounds=25, random_state=seed,
            )
            clf.fit(tr_x, y_tr, eval_set=[(va_x, y_val)], verbose=False)
            tr_t = time.perf_counter() - t0
            ti0 = time.perf_counter()
            vl = _to_logit(clf, va_x)
            tl = {k: _to_logit(clf, v) for k, v in te_map.items()}
            inf_ms = ((time.perf_counter() - ti0) * 1000.0) / max(len(va_x) + sum(len(v) for v in te_map.values()), 1)
            nodes = int(len(clf.get_booster().trees_to_dataframe()))
            out[mname] = {
                "val_logits": vl, "test_logits": tl, "train_time_s": tr_t,
                "inf_ms": float(inf_ms), "n_params": nodes,
                "clf": clf, "imp": imp_obj, "include_missing_rate": inc_mr,
            }

    if HAS_LGB:
        for mname, tr_x, va_x, te_map, imp_obj, inc_mr in [
            ("LightGBM", tr_full_i, val_full_i, test_full_i, imp_full, True),
            ("LightGBM_PhysOnly", tr_phys_i, val_phys_i, test_phys_i, imp_phys, False),
        ]:
            t0 = time.perf_counter()
            clf = lgb.LGBMClassifier(
                n_estimators=400, max_depth=4, num_leaves=15, learning_rate=0.04,
                subsample=0.8, colsample_bytree=0.8, random_state=seed, verbose=-1, n_jobs=16,
            )
            clf.fit(tr_x, y_tr, eval_set=[(va_x, y_val)], callbacks=[lgb.early_stopping(25, verbose=False)])
            tr_t = time.perf_counter() - t0
            ti0 = time.perf_counter()
            vl = _to_logit(clf, va_x)
            tl = {k: _to_logit(clf, v) for k, v in te_map.items()}
            inf_ms = ((time.perf_counter() - ti0) * 1000.0) / max(len(va_x) + sum(len(v) for v in te_map.values()), 1)
            nodes = int(len(clf.booster_.trees_to_dataframe()))
            out[mname] = {
                "val_logits": vl, "test_logits": tl, "train_time_s": tr_t,
                "inf_ms": float(inf_ms), "n_params": nodes,
                "clf": clf, "imp": imp_obj, "include_missing_rate": inc_mr,
            }

    return out


# ─── HELPERS FOR PROBES, DROPOUT STRESS, & MASK INTERVENTIONS ───────────────────

def eval_posthoc_probe(z_tgt: np.ndarray, M_tgt: np.ndarray, tag: str, bench: str, seed: int) -> Dict:
    n = min(len(z_tgt), 3000)
    idx = np.linspace(0, len(z_tgt) - 1, n, dtype=int)
    z_sub = z_tgt[idx]
    m_bar_all = M_tgt[idx].mean(axis=1).astype(np.float32)
    m_bar_labs = M_tgt[idx, :, 7:].mean(axis=(1, 2)).astype(np.float32)

    with torch.no_grad():
        nhsic_mbar = float(normalized_hsic_loss(torch.from_numpy(z_sub[:2048]).to(DEVICE), torch.from_numpy(m_bar_all[:2048]).to(DEVICE)).item())
        nhsic_labs = float(normalized_hsic_loss(torch.from_numpy(z_sub[:2048]).to(DEVICE), torch.from_numpy(m_bar_labs[:2048, None]).to(DEVICE)).item())

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    y_pred = cross_val_predict(Ridge(alpha=10.0), z_sub, m_bar_labs, cv=kf)
    probe_r2 = float(1.0 - np.sum((m_bar_labs - y_pred) ** 2) / max(np.sum((m_bar_labs - m_bar_labs.mean()) ** 2), 1e-12))

    high_lab = (m_bar_labs > np.median(m_bar_labs)).astype(int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    p_cls = cross_val_predict(LogisticRegression(C=0.5, max_iter=500), z_sub, high_lab, cv=skf, method="predict_proba")[:, 1]
    probe_auc = float(roc_auc_score(high_lab, p_cls))
    return {
        "Benchmark": bench, "Seed": seed, "Representation": tag,
        "Direct_nHSIC_Mbar24": nhsic_mbar, "Direct_nHSIC_LabRate": nhsic_labs,
        "Probe_LabRate_R2": probe_r2, "Probe_HighLowLab_AUROC": probe_auc,
    }


def forward_fill_and_delta(X_n: np.ndarray, X_raw: np.ndarray, M_new: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recomputes standardized carry-forward X_n, raw carry-forward X_last, and Delta cleanly from updated M_new."""
    N, T, C = X_raw.shape
    X_raw_new = np.where(M_new == 1, X_raw, np.nan).astype(np.float32)
    X_last_new = np.full_like(X_raw_new, np.nan)
    X_n_new = np.zeros_like(X_n)
    D_new = np.zeros((N, T, C), dtype=np.float32)

    last_raw = np.full((N, C), np.nan, dtype=np.float32)
    last_n = np.zeros((N, C), dtype=np.float32)
    cur_d = np.zeros((N, C), dtype=np.float32)

    for t in range(T):
        if t > 0:
            prev_m = M_new[:, t - 1, :]
            cur_d = np.where(prev_m == 1, 1.0, cur_d + 1.0)
        D_new[:, t, :] = cur_d
        m_t = M_new[:, t, :] == 1
        last_raw = np.where(m_t, X_raw_new[:, t, :], last_raw)
        last_n = np.where(m_t, X_n[:, t, :], last_n)
        X_last_new[:, t, :] = last_raw
        X_n_new[:, t, :] = last_n

    return X_n_new, X_last_new, D_new


def compute_delta_only(M_new: np.ndarray) -> np.ndarray:
    N, T, C = M_new.shape
    D_new = np.zeros((N, T, C), dtype=np.float32)
    cur_d = np.zeros((N, C), dtype=np.float32)
    for t in range(T):
        if t > 0:
            cur_d = np.where(M_new[:, t - 1, :] == 1, 1.0, cur_d + 1.0)
        D_new[:, t, :] = cur_d
    return D_new


def make_redundant_thinning_mask(X_raw: np.ndarray, M: np.ndarray, stds: np.ndarray, seed: int = 42) -> np.ndarray:
    """
    Intervention A: Remove redundant intermediate measurements (prob 0.60) whenever value
    remains within ±0.20 SD of previously kept reading on that channel.
    """
    rng = np.random.RandomState(seed + 1000)
    N, T, C = M.shape
    M_thin = M.copy()
    band = 0.20 * stds.reshape(1, C)
    rand_u = rng.rand(N, T, C)
    kept_val = np.full((N, C), np.nan, dtype=np.float32)

    for t in range(T):
        m_t = M[:, t, :] == 1
        has_prev = ~np.isnan(kept_val)
        diff = np.abs(X_raw[:, t, :] - kept_val)
        redundant = m_t & has_prev & (diff <= band) & (rand_u[:, t, :] < 0.60)
        M_thin[:, t, :] = np.where(redundant, 0, M[:, t, :]).astype(np.uint8)
        kept_val = np.where(M_thin[:, t, :] == 1, X_raw[:, t, :], kept_val)
    return M_thin


def make_pure_mask_perturbation(M: np.ndarray, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Intervention B: Drop 50% of post-first-observation indicators M cleanly and recompute Delta."""
    rng = np.random.RandomState(seed + 2000)
    seen_cnt = np.cumsum(M, axis=1)
    eligible = (M == 1) & (seen_cnt > 1)
    drop = eligible & (rng.rand(*M.shape) < 0.50)
    M_b = np.where(drop, 0, M).astype(np.uint8)
    D_b = compute_delta_only(M_b)
    return M_b, D_b


def predict_bundle_probs(model_name: str, bundle: Dict, X_n: np.ndarray, M_m: np.ndarray, D_m: np.ndarray, S_n: np.ndarray,
                         X_raw_m: np.ndarray, X_last_m: np.ndarray, S_raw: np.ndarray,
                         fixed_sp: Optional[np.ndarray] = None) -> np.ndarray:
    cal = LRConformalCalibrator()
    if bundle["kind"] == "deep":
        cal.fit_calibration(bundle["val_logits"], bundle["y_val"])
        inf_out = exp02._infer_deep(bundle["model"], None, bundle["is_dit"], X_n, M_m, D_m, S_n, sp=fixed_sp)
        return cal.predict_proba(inf_out["logits"])
    else:
        cal.fit_calibration(bundle["val_logits"], bundle["y_val"])
        feat = exp02.build_tabular_summary(X_raw_m, X_last_m, M_m, S_raw, include_missing_rate=bundle["include_missing_rate"])
        if not bundle["include_missing_rate"]:
            feat = feat[:, :146]
        feat_i = bundle["imp"].transform(feat)
        p_raw = np.clip(bundle["clf"].predict_proba(feat_i)[:, 1], 1e-6, 1.0 - 1e-6)
        logits = np.log(p_raw / (1.0 - p_raw))
        return cal.predict_proba(logits)


# ─── BOOTSTRAP CI, ENSEMBLE DELONG & ALERT OPERATING METRICS ────────────────────

def stratified_bootstrap_ci(y: np.ndarray, p: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Dict[str, float]:
    rng = np.random.RandomState(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    aucs, auprs = [], []
    for _ in range(n_boot):
        bp = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        bn = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([bp, bn])
        yi, pi = y[idx], p[idx]
        aucs.append(roc_auc_score(yi, pi))
        auprs.append(average_precision_score(yi, pi))
    return {
        "Ens_AUROC": float(roc_auc_score(y, p)),
        "AUROC_CI_Lo": float(np.percentile(aucs, 2.5)),
        "AUROC_CI_Hi": float(np.percentile(aucs, 97.5)),
        "Ens_AUPRC": float(average_precision_score(y, p)),
        "AUPRC_CI_Lo": float(np.percentile(auprs, 2.5)),
        "AUPRC_CI_Hi": float(np.percentile(auprs, 97.5)),
    }


def hospital_clustered_bootstrap_ci(y: np.ndarray, p: np.ndarray, hosp_ids: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Dict[str, float]:
    rng = np.random.RandomState(seed + 99)
    uniq_h = np.unique(hosp_ids)
    h_map = {h: np.where(hosp_ids == h)[0] for h in uniq_h}
    n_h = len(uniq_h)
    aucs, auprs = [], []
    while len(aucs) < n_boot:
        drawn = rng.choice(uniq_h, size=n_h, replace=True)
        idx = np.concatenate([h_map[h] for h in drawn])
        yi = y[idx]
        if yi.sum() == 0 or yi.sum() == len(yi):
            continue
        pi = p[idx]
        aucs.append(roc_auc_score(yi, pi))
        auprs.append(average_precision_score(yi, pi))
    return {
        "Clust_AUROC_CI_Lo": float(np.percentile(aucs, 2.5)),
        "Clust_AUROC_CI_Hi": float(np.percentile(aucs, 97.5)),
        "Clust_AUPRC_CI_Lo": float(np.percentile(auprs, 2.5)),
        "Clust_AUPRC_CI_Hi": float(np.percentile(auprs, 97.5)),
    }


def alert_metrics_at_spec(y: np.ndarray, p: np.ndarray, target_spec: float) -> Dict[str, float]:
    neg_scores = p[y == 0]
    thr = float(np.quantile(neg_scores, target_spec))
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    ppv = tp / max(tp + fp, 1)
    nne = (1.0 / ppv) if ppv > 0 else float("inf")
    return {"Threshold": thr, "Sensitivity": sens, "Specificity": spec, "PPV": ppv, "NNE": nne, "TP": tp, "FP": fp}


# ─── MAIN SUITE ──────────────────────────────────────────────────────────────────

def main() -> None:
    t_start = time.perf_counter()
    print("=" * 78)
    print(f" 02d · CANONICAL V7 BENCHMARK, PARITY & STATISTICAL AUDIT SUITE | DEVICE={DEVICE}")
    print("=" * 78)

    d4 = np.load(DATA_PROC / "physionet2019_h4.npz")
    d6 = np.load(DATA_PROC / "physionet2019_h6.npz")
    d12 = np.load(DATA_PROC / "physionet2019_h12.npz")
    p12 = np.load(DATA_PROC / "physionet2012_48h.npz")
    eicu = np.load(DATA_PROC / "eicu_demo_48h.npz")
    pt_eicu = pd.read_csv(DATA_RAW / "eicu_demo" / "patient.csv.gz")
    pt_eicu = pt_eicu[pt_eicu["hospitaldischargestatus"].isin(["Alive", "Expired"])].copy()

    # ── 0. STAY-LENGTH (<48h) & HOSPITAL DENSITY AUDIT ──────────────────────────
    stay_rows = []
    for cname, M_c, y_c, los_h in [
        ("PhysioNet2012_All", p12["M"], p12["y"], p12["los"] * 24.0),
        ("eICU_CRD_Demo", eicu["M"], eicu["y"], pt_eicu["unitdischargeoffset"].values / 60.0),
    ]:
        has_obs = M_c.any(axis=2)
        last_hr = np.where(has_obs.any(axis=1), 47 - np.argmax(has_obs[:, ::-1], axis=1), 0)
        span_h = last_hr + 1
        valid_l = np.isfinite(los_h) & (los_h >= 0)
        stay_rows.append({
            "Cohort": cname, "N": len(y_c), "Deaths": int(y_c.sum()),
            "Mean_Chart_Span_h": float(span_h.mean()),
            "Chart_Span_lt48h_Pct": float((span_h < 48).mean() * 100.0),
            "Corr_ChartSpan_Y": float(np.corrcoef(span_h, y_c)[0, 1]),
            "Valid_LOS_N": int(valid_l.sum()),
            "LOS_lt48h_Pct": float((los_h[valid_l] < 48.0).mean() * 100.0),
            "Cases_LOS_lt48h_Pct": float((los_h[valid_l & (y_c == 1)] < 48.0).mean() * 100.0),
            "Ctrls_LOS_lt48h_Pct": float((los_h[valid_l & (y_c == 0)] < 48.0).mean() * 100.0),
            "Corr_Clipped_LOS48_Y": float(np.corrcoef(np.clip(los_h[valid_l], 0, 48.0), y_c[valid_l])[0, 1]),
        })
    pd.DataFrame(stay_rows).to_csv(TAB_DIR / "T0b_v7_staylength_and_hospital_audit.csv", index=False)
    print("  [0/7] Saved T0b_v7_staylength_and_hospital_audit.csv")

    all_deep = [
        "DITNet", "TimeTransformer_uPhys", "GRUD_uPhys", "GRUD",
        "GRUD_DANN", "GRUD_IRM", "GRUD_VREx", "TCN", "TimeTransformer",
    ]
    stress_models = [
        "DITNet", "TimeTransformer_uPhys", "GRUD_uPhys", "GRUD",
        "XGBoost", "XGBoost_PhysOnly", "LightGBM", "LightGBM_PhysOnly",
    ]
    mask_models = ["DITNet", "GRUD", "GRUD_uPhys", "TimeTransformer_uPhys", "XGBoost", "XGBoost_PhysOnly"]
    probe_models = ["DITNet", "TimeTransformer_uPhys", "GRUD_uPhys", "GRUD"]

    t1_rows, runtime_rows, stress_rows, mask_rows, probe_rows, conformal_rows, ha_rows = [], [], [], [], [], [], []
    preds_store: Dict[str, Dict[str, List[np.ndarray]]] = {
        "BIDMC_to_Emory": {}, "Emory_to_BIDMC": {}, "P12_to_eICU": {},
    }

    # ── 1. PHYSIONET 2019 (h=6 CANONICAL, BOTH DIRECTIONS, 5 SEEDS) ─────────────
    print("\n  [1/7] Running PhysioNet 2019 (h=6h, BIDMC <-> Emory, 14 models x 5 seeds)...")
    for dir_name, src_id, tgt_id in [("BIDMC_to_Emory", 0, 1), ("Emory_to_BIDMC", 1, 0)]:
        src_idx = np.where(d6["domain"] == src_id)[0]
        tgt_idx = np.where(d6["domain"] == tgt_id)[0]
        X_raw_tgt, X_last_tgt, M_tgt, D_tgt, S_raw_tgt, y_tgt = (
            d6["X_raw"][tgt_idx], d6["X_last"][tgt_idx], d6["M"][tgt_idx],
            d6["Delta"][tgt_idx], d6["static"][tgt_idx], d6["y"][tgt_idx],
        )

        for seed in SEEDS:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
            tr_rel, val_rel = next(sss.split(src_idx, d6["y"][src_idx]))
            tr_i, val_i = src_idx[tr_rel], src_idx[val_rel]

            means, stds = exp02.get_channel_stats(d6["X_last"][tr_i], d6["M"][tr_i])
            X_tr_n, S_tr_n, [X_val_n, X_tgt_n], [S_val_n, S_tgt_n] = exp02.standardize_tensors(
                d6["X_last"][tr_i], d6["M"][tr_i], d6["static"][tr_i],
                [d6["X_last"][val_i], X_last_tgt], [d6["M"][val_i], M_tgt], [d6["static"][val_i], S_raw_tgt],
            )
            env_tr = exp02.infer_neutral_envs(d6["static"][tr_i], n_envs=3)
            y_val = d6["y"][val_i]
            healthy_std = torch.from_numpy(np.clip((HEALTHY_NORM_RAW - means) / stds, -8.0, 8.0).astype(np.float32))

            seed_bundles: Dict[str, Dict[str, Any]] = {}

            tab_res = run_tabular_suite(
                d6["X_raw"][tr_i], d6["X_last"][tr_i], d6["M"][tr_i], d6["static"][tr_i], d6["y"][tr_i],
                d6["X_raw"][val_i], d6["X_last"][val_i], d6["M"][val_i], d6["static"][val_i], y_val,
                {"tgt": (X_raw_tgt, X_last_tgt, M_tgt, S_raw_tgt)}, seed=seed,
            )
            for mname, tres in tab_res.items():
                cal = LRConformalCalibrator()
                cal.fit_calibration(tres["val_logits"], y_val)
                p_val = cal.predict_proba(tres["val_logits"])
                p_tgt = cal.predict_proba(tres["test_logits"]["tgt"])
                t1_rows.append({"Direction": dir_name, "Seed": seed, "Model": mname, "Split": "Source_Val", **exp02.eval_binary(y_val, p_val)})
                t1_rows.append({"Direction": dir_name, "Seed": seed, "Model": mname, "Split": "Target_ZeroShot", **exp02.eval_binary(y_tgt, p_tgt)})
                runtime_rows.append({"Benchmark": dir_name, "Seed": seed, "Model": mname, "n_params": tres["n_params"], "Train_Time_s": tres["train_time_s"], "Inf_ms": tres["inf_ms"]})
                preds_store[dir_name].setdefault(mname, []).append(p_tgt)
                if mname != "LogisticRegression":
                    seed_bundles[mname] = {"kind": "tab", "val_logits": tres["val_logits"], "y_val": y_val, **tres}

            for mname in all_deep:
                kw = DITNET_CFG if mname == "DITNet" else {}
                dres = exp02.train_and_predict_deep(
                    mname, X_tr_n, d6["M"][tr_i], d6["Delta"][tr_i], S_tr_n, d6["y"][tr_i], env_tr,
                    X_val_n, d6["M"][val_i], d6["Delta"][val_i], S_val_n, y_val,
                    {"tgt": (X_tgt_n, M_tgt, D_tgt, S_tgt_n)}, seed=seed, epochs=25, **kw,
                )
                cal = LRConformalCalibrator()
                cal.fit_calibration(dres["val"]["logits"], y_val)
                p_val = cal.predict_proba(dres["val"]["logits"])
                p_tgt = cal.predict_proba(dres["tests"]["tgt"]["logits"])
                t1_rows.append({"Direction": dir_name, "Seed": seed, "Model": mname, "Split": "Source_Val", **exp02.eval_binary(y_val, p_val)})
                t1_rows.append({"Direction": dir_name, "Seed": seed, "Model": mname, "Split": "Target_ZeroShot", **exp02.eval_binary(y_tgt, p_tgt)})
                runtime_rows.append({"Benchmark": dir_name, "Seed": seed, "Model": mname, "n_params": dres["n_params"], "Train_Time_s": dres["train_time_s"], "Inf_ms": dres["inf_ms"]})
                preds_store[dir_name].setdefault(mname, []).append(p_tgt)

                if mname in stress_models or mname in mask_models or mname in probe_models:
                    seed_bundles[mname] = {
                        "kind": "deep", "model": dres["model"], "is_dit": mname == "DITNet",
                        "val_logits": dres["val"]["logits"], "y_val": y_val,
                        "z_val": dres["val"]["z_phys"], "z_tgt": dres["tests"]["tgt"]["z_phys"],
                        "logits_tgt": dres["tests"]["tgt"]["logits"], "p_orig": p_tgt,
                    }

            if dir_name == "BIDMC_to_Emory":
                if seed == 42:
                    u_tgt_144 = compute_phys_summary(X_tgt_n, M_tgt)
                    probe_rows.append(eval_posthoc_probe(u_tgt_144, M_tgt, "Raw_uPhys_144", "BIDMC_to_Emory", seed))
                for pm in probe_models:
                    probe_rows.append(eval_posthoc_probe(seed_bundles[pm]["z_tgt"], M_tgt, pm, "BIDMC_to_Emory", seed))

                # Audited LR-CP (class-balanced domain clf, NO N_cal/N_tgt double count!) & 6-group HA-Attr
                bd = seed_bundles["DITNet"]
                for mode in ("Standard_CP", "LR_Weighted_CP"):
                    for alpha in (0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25):
                        cp = LRConformalCalibrator(alpha=alpha)
                        cp.fit_calibration(bd["val_logits"], y_val)
                        cp.fit_conformal_weights(
                            bd["z_val"], bd["val_logits"], y_val,
                            z_target_unlabeled=(bd["z_tgt"] if mode == "LR_Weighted_CP" else None),
                            pi_target=None,
                        )
                        _, in_0, in_1 = cp.predict_sets(bd["logits_tgt"], pi_target=None)
                        cov = np.where(y_tgt == 1, in_1, in_0)
                        sing = (in_0.astype(int) + in_1.astype(int)) == 1
                        conformal_rows.append({
                            "Benchmark": "PhysioNet2019_BIDMC_to_Emory", "Seed": seed, "Method": mode,
                            "Target_Coverage": 1.0 - alpha, "Empirical_Coverage": float(cov.mean()),
                            "Cov_Y1": float(cov[y_tgt == 1].mean()), "Cov_Y0": float(cov[y_tgt == 0].mean()),
                            "Singleton_Rate": float(sing.mean()), "Abstain_Rate": float((in_0 & in_1).mean()),
                            "Empty_Rate": float(((~in_0) & (~in_1)).mean()),
                            "Singleton_Accuracy": float((np.where(in_1[sing], 1, 0) == y_tgt[sing]).mean()) if sing.sum() else np.nan,
                        })

                attr = compute_organ_counterfactuals(
                    bd["model"], torch.from_numpy(X_tgt_n).to(DEVICE), torch.from_numpy(M_tgt.astype(np.float32)).to(DEVICE),
                    torch.from_numpy(D_tgt).to(DEVICE), torch.from_numpy(S_tgt_n).to(DEVICE), healthy_std=healthy_std,
                )
                for organ, deltas in attr.items():
                    pd_, nd_ = deltas[y_tgt == 1], deltas[y_tgt == 0]
                    ha_rows.append({
                        "Cohort": "PhysioNet2019_Emory", "Seed": seed, "Organ_System": organ,
                        "Cases_Abs_CF": float(np.abs(pd_).mean()), "Controls_Abs_CF": float(np.abs(nd_).mean()),
                        "Cases_Mean_Risk_Reduction": float(pd_.mean()), "Controls_Mean_Risk_Delta": float(nd_.mean()),
                    })

                # 80% Lab Dropout Stress (consistent Platt calibration across ALL 8 models!)
                rng_st = np.random.RandomState(4200 + seed)
                for p_drop in (0.0, 0.2, 0.4, 0.6, 0.8):
                    if p_drop == 0.0:
                        Xp, Mp, Dp, Xrp, Xlp = X_tgt_n, M_tgt, D_tgt, X_raw_tgt, X_last_tgt
                    else:
                        keep = rng_st.rand(*M_tgt[:, :, 7:].shape) >= p_drop
                        Mp = M_tgt.copy()
                        Mp[:, :, 7:] = M_tgt[:, :, 7:] * keep.astype(np.uint8)
                        Xp, Xlp, Dp = forward_fill_and_delta(X_tgt_n, X_raw_tgt, Mp)
                        Xrp = np.where(Mp == 1, X_raw_tgt, np.nan).astype(np.float32)
                        # preserve original vitals X_n/X_last/Delta on channels 0..6 identically
                        Xp[:, :, :7] = X_tgt_n[:, :, :7]
                        Xlp[:, :, :7] = X_last_tgt[:, :, :7]
                        Dp[:, :, :7] = D_tgt[:, :, :7]
                        Xrp[:, :, :7] = X_raw_tgt[:, :, :7]
                    for sm in stress_models:
                        pr = predict_bundle_probs(sm, seed_bundles[sm], Xp, Mp, Dp, S_tgt_n, Xrp, Xlp, S_raw_tgt)
                        stress_rows.append({"Benchmark": "BIDMC_to_Emory", "Seed": seed, "Model": sm, "p_drop": p_drop, **exp02.eval_binary(y_tgt, pr)})

                # Mask-Intervention Test (Intervention A, B1, B2)
                M_thin = make_redundant_thinning_mask(X_raw_tgt, M_tgt, stds, seed=seed)
                Xt_a, Xl_a, Dt_a = forward_fill_and_delta(X_tgt_n, X_raw_tgt, M_thin)
                Xr_a = np.where(M_thin == 1, X_raw_tgt, np.nan).astype(np.float32)
                M_b, D_b = make_pure_mask_perturbation(M_tgt, seed=seed)
                Xr_b = np.where(M_b == 1, X_raw_tgt, np.nan).astype(np.float32)
                fixed_sp = compute_phys_summary(X_tgt_n, M_tgt)

                for mm in mask_models:
                    p0 = predict_bundle_probs(mm, seed_bundles[mm], X_tgt_n, M_tgt, D_tgt, S_tgt_n, X_raw_tgt, X_last_tgt, S_raw_tgt)
                    auc0 = float(roc_auc_score(y_tgt, p0))
                    tests_mi = [
                        ("Intervention_A_RedundantThin", Xt_a, M_thin, Dt_a, Xr_a, Xl_a, None),
                        ("Intervention_B1_PureMask_RecompSumm", X_tgt_n, M_b, D_b, Xr_b, X_last_tgt, None),
                    ]
                    if seed_bundles[mm]["kind"] == "deep":
                        tests_mi.append(("Intervention_B2_PureGate_FixedSumm", X_tgt_n, M_b, D_b, X_raw_tgt, X_last_tgt, fixed_sp))
                    else:
                        # For tabular models with fixed u_phys (PhysOnly = 0 shift; Full shifts only via M_bar!)
                        if mm == "XGBoost_PhysOnly":
                            tests_mi.append(("Intervention_B2_PureGate_FixedSumm", X_tgt_n, M_b, D_b, X_raw_tgt, X_last_tgt, None))
                        else:
                            # Hold summary stats fixed on X_raw_tgt, replace only M_bar with M_b.mean(1)
                            cal_t = LRConformalCalibrator()
                            cal_t.fit_calibration(seed_bundles[mm]["val_logits"], y_val)
                            feat_orig = exp02.build_tabular_summary(X_raw_tgt, X_last_tgt, M_tgt, S_raw_tgt, include_missing_rate=True)
                            feat_b2 = feat_orig.copy()
                            feat_b2[:, 146:] = M_b.mean(axis=1).astype(np.float32)
                            pb2_raw = np.clip(seed_bundles[mm]["clf"].predict_proba(seed_bundles[mm]["imp"].transform(feat_b2))[:, 1], 1e-6, 1 - 1e-6)
                            pb2 = cal_t.predict_proba(np.log(pb2_raw / (1.0 - pb2_raw)))
                            diff_b2 = np.abs(p0 - pb2)
                            rho_b2 = float(stats.spearmanr(p0, pb2).statistic)
                            mask_rows.append({
                                "Benchmark": "BIDMC_to_Emory", "Seed": seed, "Model": mm,
                                "Intervention": "Intervention_B2_PureGate_FixedSumm",
                                "Mean_Abs_Shift": float(diff_b2.mean()), "P95_Abs_Shift": float(np.percentile(diff_b2, 95)),
                                "Spearman_Rho": rho_b2, "AUROC_Orig": auc0, "AUROC_Shift": float(roc_auc_score(y_tgt, pb2)),
                            })
                    for iname, Xi, Mi, Di, Xri, Xli, fsp in tests_mi:
                        pi = predict_bundle_probs(mm, seed_bundles[mm], Xi, Mi, Di, S_tgt_n, Xri, Xli, S_raw_tgt, fixed_sp=fsp)
                        diff = np.abs(p0 - pi)
                        rho = float(stats.spearmanr(p0, pi).statistic)
                        mask_rows.append({
                            "Benchmark": "BIDMC_to_Emory", "Seed": seed, "Model": mm, "Intervention": iname,
                            "Mean_Abs_Shift": float(diff.mean()), "P95_Abs_Shift": float(np.percentile(diff, 95)),
                            "Spearman_Rho": rho, "AUROC_Orig": auc0, "AUROC_Shift": float(roc_auc_score(y_tgt, pi)),
                        })

        print(f"    [{dir_name}] 5 seeds complete")

    pd.DataFrame(t1_rows).to_csv(TAB_DIR / "T1_v7_physionet2019_h6.csv", index=False)

    # ── 2. MULTI-HORIZON SWEEP (h=4, 12 at epochs=25; h=6 COPIED FROM CANONICAL T1) ──
    print("\n  [2/7] Running PhysioNet 2019 Multi-Horizon (h=4h, 12h; h=6h locked to T1)...")
    hor_rows = []
    # Lock h=6h identically from canonical T1_v7 Target_ZeroShot rows
    h6_models = {"DITNet", "TimeTransformer_uPhys", "TimeTransformer", "GRUD_uPhys", "GRUD", "XGBoost", "XGBoost_PhysOnly", "LightGBM", "LightGBM_PhysOnly"}
    for r in t1_rows:
        if r["Direction"] == "BIDMC_to_Emory" and r["Split"] == "Target_ZeroShot" and r["Model"] in h6_models:
            hor_rows.append({"Horizon_h": 6, **{k: r[k] for k in ["Seed", "Model", "AUROC", "AUPRC", "Brier", "BSS", "ECE", "LogLoss"]}})

    for h, dh in [(4, d4), (12, d12)]:
        src_i, tgt_i = np.where(dh["domain"] == 0)[0], np.where(dh["domain"] == 1)[0]
        for seed in SEEDS:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
            tr_r, val_r = next(sss.split(src_i, dh["y"][src_i]))
            tr_i, val_i = src_i[tr_r], src_i[val_r]
            X_tr_n, S_tr_n, [X_val_n, X_tgt_n], [S_val_n, S_tgt_n] = exp02.standardize_tensors(
                dh["X_last"][tr_i], dh["M"][tr_i], dh["static"][tr_i],
                [dh["X_last"][val_i], dh["X_last"][tgt_i]], [dh["M"][val_i], dh["M"][tgt_i]], [dh["static"][val_i], dh["static"][tgt_i]],
            )
            env_tr = exp02.infer_neutral_envs(dh["static"][tr_i], n_envs=3)
            yv, yt = dh["y"][val_i], dh["y"][tgt_i]
            tab_h = run_tabular_suite(
                dh["X_raw"][tr_i], dh["X_last"][tr_i], dh["M"][tr_i], dh["static"][tr_i], dh["y"][tr_i],
                dh["X_raw"][val_i], dh["X_last"][val_i], dh["M"][val_i], dh["static"][val_i], yv,
                {"tgt": (dh["X_raw"][tgt_i], dh["X_last"][tgt_i], dh["M"][tgt_i], dh["static"][tgt_i])}, seed=seed,
            )
            for mn in ("XGBoost", "XGBoost_PhysOnly", "LightGBM", "LightGBM_PhysOnly"):
                if mn in tab_h:
                    c = LRConformalCalibrator()
                    c.fit_calibration(tab_h[mn]["val_logits"], yv)
                    pt = c.predict_proba(tab_h[mn]["test_logits"]["tgt"])
                    hor_rows.append({"Horizon_h": h, "Seed": seed, "Model": mn, **exp02.eval_binary(yt, pt)})
            for mn in ("DITNet", "TimeTransformer_uPhys", "TimeTransformer", "GRUD_uPhys", "GRUD"):
                kw = DITNET_CFG if mn == "DITNet" else {}
                dres = exp02.train_and_predict_deep(
                    mn, X_tr_n, dh["M"][tr_i], dh["Delta"][tr_i], S_tr_n, dh["y"][tr_i], env_tr,
                    X_val_n, dh["M"][val_i], dh["Delta"][val_i], S_val_n, yv,
                    {"tgt": (X_tgt_n, dh["M"][tgt_i], dh["Delta"][tgt_i], S_tgt_n)}, seed=seed, epochs=25, **kw,
                )
                c = LRConformalCalibrator()
                c.fit_calibration(dres["val"]["logits"], yv)
                pt = c.predict_proba(dres["tests"]["tgt"]["logits"])
                hor_rows.append({"Horizon_h": h, "Seed": seed, "Model": mn, **exp02.eval_binary(yt, pt)})
    pd.DataFrame(hor_rows).to_csv(TAB_DIR / "T2_v7_physionet2019_multi_horizon.csv", index=False)
    print("  Saved T2_v7_physionet2019_multi_horizon.csv")

    # ── 3. PHYSIONET 2012 LEAVE-ONE-ICU-OUT (ALL 14 MODELS x 5 SEEDS) ───────────
    print("\n  [3/7] Running PhysioNet 2012 LOTO (14 models x 4 ICUs x 5 seeds)...")
    loto_rows = []
    icu_names = {1: "CCU", 2: "CSRU", 3: "MICU", 4: "SICU"}
    for holdout_icu in (1, 2, 3, 4):
        src_idx = np.where(p12["icu_type"] != holdout_icu)[0]
        tgt_idx = np.where(p12["icu_type"] == holdout_icu)[0]
        vs = p12["sofa"][tgt_idx] >= 0
        if vs.sum() > 20:
            loto_rows.append({"Holdout_ICU": icu_names[holdout_icu], "Seed": 0, "Model": "Clinical_SOFA", "AUROC": float(roc_auc_score(p12["y"][tgt_idx][vs], p12["sofa"][tgt_idx][vs])), "AUPRC": float(average_precision_score(p12["y"][tgt_idx][vs], p12["sofa"][tgt_idx][vs]))})
        vp = p12["saps1"][tgt_idx] >= 0
        if vp.sum() > 20:
            loto_rows.append({"Holdout_ICU": icu_names[holdout_icu], "Seed": 0, "Model": "Clinical_SAPS1", "AUROC": float(roc_auc_score(p12["y"][tgt_idx][vp], p12["saps1"][tgt_idx][vp])), "AUPRC": float(average_precision_score(p12["y"][tgt_idx][vp], p12["saps1"][tgt_idx][vp]))})

        for seed in SEEDS:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
            tr_r, val_r = next(sss.split(src_idx, p12["y"][src_idx]))
            tr_i, val_i = src_idx[tr_r], src_idx[val_r]
            X_tr_n, S_tr_n, [X_val_n, X_tgt_n], [S_val_n, S_tgt_n] = exp02.standardize_tensors(
                p12["X_last"][tr_i], p12["M"][tr_i], p12["static"][tr_i],
                [p12["X_last"][val_i], p12["X_last"][tgt_idx]], [p12["M"][val_i], p12["M"][tgt_idx]], [p12["static"][val_i], p12["static"][tgt_idx]],
            )
            uniq_ic = sorted(np.unique(p12["icu_type"][tr_i]).tolist())
            ic_map = {k: idx for idx, k in enumerate(uniq_ic)}
            env_tr = np.array([ic_map[k] for k in p12["icu_type"][tr_i]], dtype=np.int64)
            yv, yt = p12["y"][val_i], p12["y"][tgt_idx]

            tab_l = run_tabular_suite(
                p12["X_raw"][tr_i], p12["X_last"][tr_i], p12["M"][tr_i], p12["static"][tr_i], p12["y"][tr_i],
                p12["X_raw"][val_i], p12["X_last"][val_i], p12["M"][val_i], p12["static"][val_i], yv,
                {"tgt": (p12["X_raw"][tgt_idx], p12["X_last"][tgt_idx], p12["M"][tgt_idx], p12["static"][tgt_idx])}, seed=seed,
            )
            for mn, tres in tab_l.items():
                c = LRConformalCalibrator()
                c.fit_calibration(tres["val_logits"], yv)
                pt = c.predict_proba(tres["test_logits"]["tgt"])
                loto_rows.append({"Holdout_ICU": icu_names[holdout_icu], "Seed": seed, "Model": mn, **exp02.eval_binary(yt, pt)})
            for mn in all_deep:
                kw = DITNET_CFG if mn == "DITNet" else {}
                dres = exp02.train_and_predict_deep(
                    mn, X_tr_n, p12["M"][tr_i], p12["Delta"][tr_i], S_tr_n, p12["y"][tr_i], env_tr,
                    X_val_n, p12["M"][val_i], p12["Delta"][val_i], S_val_n, yv,
                    {"tgt": (X_tgt_n, p12["M"][tgt_idx], p12["Delta"][tgt_idx], S_tgt_n)}, seed=seed, epochs=25, **kw,
                )
                c = LRConformalCalibrator()
                c.fit_calibration(dres["val"]["logits"], yv)
                pt = c.predict_proba(dres["tests"]["tgt"]["logits"])
                loto_rows.append({"Holdout_ICU": icu_names[holdout_icu], "Seed": seed, "Model": mn, **exp02.eval_binary(yt, pt)})
        print(f"    LOTO {icu_names[holdout_icu]} complete")
    pd.DataFrame(loto_rows).to_csv(TAB_DIR / "T3_v7_physionet2012_loto_icu.csv", index=False)

    # ── 4. CROSS-DATABASE P12 -> eICU (ALL 14 MODELS x 5 SEEDS + STRESS + MASK + PROBE + CP + HA) ──
    print("\n  [4/7] Running P12 -> eICU External Transfer + Stress + Mask Interventions + Probes + CP + HA-Attr...")
    t4_rows = []
    y_e = eicu["y"]
    sep_mask = eicu["is_sepsis"] == 1
    ap_mask = (~np.isnan(eicu["apache_prob"])) & (eicu["apache_prob"] >= 0)
    ap_sep = ap_mask & sep_mask
    for cname, mk in [("eICU_All_186Hosp", ap_mask), ("eICU_Sepsis_Subgroup", ap_sep), ("eICU_APACHE_Matched_All", ap_mask), ("eICU_APACHE_Matched_Sepsis", ap_sep)]:
        t4_rows.append({"Cohort": cname, "Seed": 0, "Model": "Clinical_APACHE_IVa", **exp02.eval_binary(y_e[mk], np.clip(eicu["apache_prob"][mk], 1e-4, 1 - 1e-4))})

    for seed in SEEDS:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
        tr_i, val_i = next(sss.split(p12["X_last"], p12["y"]))
        means, stds = exp02.get_channel_stats(p12["X_last"][tr_i], p12["M"][tr_i])
        X_tr_n, S_tr_n, [X_val_n, X_e_n], [S_val_n, S_e_n] = exp02.standardize_tensors(
            p12["X_last"][tr_i], p12["M"][tr_i], p12["static"][tr_i],
            [p12["X_last"][val_i], eicu["X_last"]], [p12["M"][val_i], eicu["M"]], [p12["static"][val_i], eicu["static"]],
        )
        env_tr = p12["icu_type"][tr_i] - 1
        y_val = p12["y"][val_i]
        healthy_std = torch.from_numpy(np.clip((HEALTHY_NORM_RAW - means) / stds, -8.0, 8.0).astype(np.float32))
        seed_bundles: Dict[str, Dict[str, Any]] = {}

        tab_e = run_tabular_suite(
            p12["X_raw"][tr_i], p12["X_last"][tr_i], p12["M"][tr_i], p12["static"][tr_i], p12["y"][tr_i],
            p12["X_raw"][val_i], p12["X_last"][val_i], p12["M"][val_i], p12["static"][val_i], y_val,
            {"eicu": (eicu["X_raw"], eicu["X_last"], eicu["M"], eicu["static"])}, seed=seed,
        )
        for mname, tres in tab_e.items():
            cal = LRConformalCalibrator()
            cal.fit_calibration(tres["val_logits"], y_val)
            pe = cal.predict_proba(tres["test_logits"]["eicu"])
            t4_rows.append({"Cohort": "eICU_All_186Hosp", "Seed": seed, "Model": mname, **exp02.eval_binary(y_e, pe)})
            t4_rows.append({"Cohort": "eICU_Sepsis_Subgroup", "Seed": seed, "Model": mname, **exp02.eval_binary(y_e[sep_mask], pe[sep_mask])})
            t4_rows.append({"Cohort": "eICU_APACHE_Matched_All", "Seed": seed, "Model": mname, **exp02.eval_binary(y_e[ap_mask], pe[ap_mask])})
            t4_rows.append({"Cohort": "eICU_APACHE_Matched_Sepsis", "Seed": seed, "Model": mname, **exp02.eval_binary(y_e[ap_sep], pe[ap_sep])})
            runtime_rows.append({"Benchmark": "P12_to_eICU", "Seed": seed, "Model": mname, "n_params": tres["n_params"], "Train_Time_s": tres["train_time_s"], "Inf_ms": tres["inf_ms"]})
            preds_store["P12_to_eICU"].setdefault(mname, []).append(pe)
            if mname != "LogisticRegression":
                seed_bundles[mname] = {"kind": "tab", "val_logits": tres["val_logits"], "y_val": y_val, **tres}

        for mname in all_deep:
            kw = DITNET_CFG if mname == "DITNet" else {}
            dres = exp02.train_and_predict_deep(
                mname, X_tr_n, p12["M"][tr_i], p12["Delta"][tr_i], S_tr_n, p12["y"][tr_i], env_tr,
                X_val_n, p12["M"][val_i], p12["Delta"][val_i], S_val_n, y_val,
                {"eicu": (X_e_n, eicu["M"], eicu["Delta"], S_e_n)}, seed=seed, epochs=25, **kw,
            )
            cal = LRConformalCalibrator()
            cal.fit_calibration(dres["val"]["logits"], y_val)
            pe = cal.predict_proba(dres["tests"]["eicu"]["logits"])
            pe_adj = cal.predict_proba(dres["tests"]["eicu"]["logits"], pi_target=float(y_e.mean()))
            t4_rows.append({"Cohort": "eICU_All_186Hosp", "Seed": seed, "Model": mname, **exp02.eval_binary(y_e, pe)})
            t4_rows.append({"Cohort": "eICU_All_PriorAdj", "Seed": seed, "Model": mname, **exp02.eval_binary(y_e, pe_adj)})
            t4_rows.append({"Cohort": "eICU_Sepsis_Subgroup", "Seed": seed, "Model": mname, **exp02.eval_binary(y_e[sep_mask], pe[sep_mask])})
            t4_rows.append({"Cohort": "eICU_APACHE_Matched_All", "Seed": seed, "Model": mname, **exp02.eval_binary(y_e[ap_mask], pe[ap_mask])})
            t4_rows.append({"Cohort": "eICU_APACHE_Matched_Sepsis", "Seed": seed, "Model": mname, **exp02.eval_binary(y_e[ap_sep], pe[ap_sep])})
            runtime_rows.append({"Benchmark": "P12_to_eICU", "Seed": seed, "Model": mname, "n_params": dres["n_params"], "Train_Time_s": dres["train_time_s"], "Inf_ms": dres["inf_ms"]})
            preds_store["P12_to_eICU"].setdefault(mname, []).append(pe)
            if mname == "DITNet":
                preds_store["P12_to_eICU"].setdefault("DITNet_PriorAdj", []).append(pe_adj)

            if mname in stress_models or mname in mask_models or mname in probe_models:
                seed_bundles[mname] = {
                    "kind": "deep", "model": dres["model"], "is_dit": mname == "DITNet",
                    "val_logits": dres["val"]["logits"], "y_val": y_val,
                    "z_val": dres["val"]["z_phys"], "z_tgt": dres["tests"]["eicu"]["z_phys"],
                    "logits_tgt": dres["tests"]["eicu"]["logits"], "p_orig": pe,
                }

        if seed == 42:
            u_eicu_144 = compute_phys_summary(X_e_n, eicu["M"])
            probe_rows.append(eval_posthoc_probe(u_eicu_144, eicu["M"], "Raw_uPhys_144", "P12_to_eICU", seed))
        for pm in probe_models:
            probe_rows.append(eval_posthoc_probe(seed_bundles[pm]["z_tgt"], eicu["M"], pm, "P12_to_eICU", seed))

        bd = seed_bundles["DITNet"]
        for mode in ("Standard_CP", "LR_Weighted_CP"):
            for alpha in (0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25):
                cp = LRConformalCalibrator(alpha=alpha)
                cp.fit_calibration(bd["val_logits"], y_val)
                cp.fit_conformal_weights(
                    bd["z_val"], bd["val_logits"], y_val,
                    z_target_unlabeled=(bd["z_tgt"] if mode == "LR_Weighted_CP" else None),
                    pi_target=None,
                )
                _, in_0, in_1 = cp.predict_sets(bd["logits_tgt"], pi_target=None)
                cov = np.where(y_e == 1, in_1, in_0)
                sing = (in_0.astype(int) + in_1.astype(int)) == 1
                conformal_rows.append({
                    "Benchmark": "CrossDB_P12_to_eICU", "Seed": seed, "Method": mode,
                    "Target_Coverage": 1.0 - alpha, "Empirical_Coverage": float(cov.mean()),
                    "Cov_Y1": float(cov[y_e == 1].mean()), "Cov_Y0": float(cov[y_e == 0].mean()),
                    "Singleton_Rate": float(sing.mean()), "Abstain_Rate": float((in_0 & in_1).mean()),
                    "Empty_Rate": float(((~in_0) & (~in_1)).mean()),
                    "Singleton_Accuracy": float((np.where(in_1[sing], 1, 0) == y_e[sing]).mean()) if sing.sum() else np.nan,
                })

        attr = compute_organ_counterfactuals(
            bd["model"], torch.from_numpy(X_e_n).to(DEVICE), torch.from_numpy(eicu["M"].astype(np.float32)).to(DEVICE),
            torch.from_numpy(eicu["Delta"]).to(DEVICE), torch.from_numpy(S_e_n).to(DEVICE), healthy_std=healthy_std,
        )
        for organ, deltas in attr.items():
            pd_, nd_ = deltas[y_e == 1], deltas[y_e == 0]
            ha_rows.append({
                "Cohort": "eICU_MultiHospital", "Seed": seed, "Organ_System": organ,
                "Cases_Abs_CF": float(np.abs(pd_).mean()), "Controls_Abs_CF": float(np.abs(nd_).mean()),
                "Cases_Mean_Risk_Reduction": float(pd_.mean()), "Controls_Mean_Risk_Delta": float(nd_.mean()),
            })

        rng_se = np.random.RandomState(5200 + seed)
        for p_drop in (0.0, 0.2, 0.4, 0.6, 0.8):
            if p_drop == 0.0:
                Xp, Mp, Dp, Xrp, Xlp = X_e_n, eicu["M"], eicu["Delta"], eicu["X_raw"], eicu["X_last"]
            else:
                keep = rng_se.rand(*eicu["M"][:, :, 7:].shape) >= p_drop
                Mp = eicu["M"].copy()
                Mp[:, :, 7:] = eicu["M"][:, :, 7:] * keep.astype(np.uint8)
                Xp, Xlp, Dp = forward_fill_and_delta(X_e_n, eicu["X_raw"], Mp)
                Xrp = np.where(Mp == 1, eicu["X_raw"], np.nan).astype(np.float32)
                Xp[:, :, :7] = X_e_n[:, :, :7]
                Xlp[:, :, :7] = eicu["X_last"][:, :, :7]
                Dp[:, :, :7] = eicu["Delta"][:, :, :7]
                Xrp[:, :, :7] = eicu["X_raw"][:, :, :7]
            for sm in stress_models:
                pr = predict_bundle_probs(sm, seed_bundles[sm], Xp, Mp, Dp, S_e_n, Xrp, Xlp, eicu["static"])
                stress_rows.append({"Benchmark": "P12_to_eICU", "Seed": seed, "Model": sm, "p_drop": p_drop, **exp02.eval_binary(y_e, pr)})

        M_thin = make_redundant_thinning_mask(eicu["X_raw"], eicu["M"], stds, seed=seed)
        Xt_a, Xl_a, Dt_a = forward_fill_and_delta(X_e_n, eicu["X_raw"], M_thin)
        Xr_a = np.where(M_thin == 1, eicu["X_raw"], np.nan).astype(np.float32)
        M_b, D_b = make_pure_mask_perturbation(eicu["M"], seed=seed)
        Xr_b = np.where(M_b == 1, eicu["X_raw"], np.nan).astype(np.float32)
        fixed_sp = compute_phys_summary(X_e_n, eicu["M"])

        for mm in mask_models:
            p0 = predict_bundle_probs(mm, seed_bundles[mm], X_e_n, eicu["M"], eicu["Delta"], S_e_n, eicu["X_raw"], eicu["X_last"], eicu["static"])
            auc0 = float(roc_auc_score(y_e, p0))
            tests_mi = [
                ("Intervention_A_RedundantThin", Xt_a, M_thin, Dt_a, Xr_a, Xl_a, None),
                ("Intervention_B1_PureMask_RecompSumm", X_e_n, M_b, D_b, Xr_b, eicu["X_last"], None),
            ]
            if seed_bundles[mm]["kind"] == "deep":
                tests_mi.append(("Intervention_B2_PureGate_FixedSumm", X_e_n, M_b, D_b, eicu["X_raw"], eicu["X_last"], fixed_sp))
            else:
                if mm == "XGBoost_PhysOnly":
                    tests_mi.append(("Intervention_B2_PureGate_FixedSumm", X_e_n, M_b, D_b, eicu["X_raw"], eicu["X_last"], None))
                else:
                    cal_t = LRConformalCalibrator()
                    cal_t.fit_calibration(seed_bundles[mm]["val_logits"], y_val)
                    feat_orig = exp02.build_tabular_summary(eicu["X_raw"], eicu["X_last"], eicu["M"], eicu["static"], include_missing_rate=True)
                    feat_b2 = feat_orig.copy()
                    feat_b2[:, 146:] = M_b.mean(axis=1).astype(np.float32)
                    pb2_raw = np.clip(seed_bundles[mm]["clf"].predict_proba(seed_bundles[mm]["imp"].transform(feat_b2))[:, 1], 1e-6, 1 - 1e-6)
                    pb2 = cal_t.predict_proba(np.log(pb2_raw / (1.0 - pb2_raw)))
                    diff_b2 = np.abs(p0 - pb2)
                    rho_b2 = float(stats.spearmanr(p0, pb2).statistic)
                    mask_rows.append({
                        "Benchmark": "P12_to_eICU", "Seed": seed, "Model": mm,
                        "Intervention": "Intervention_B2_PureGate_FixedSumm",
                        "Mean_Abs_Shift": float(diff_b2.mean()), "P95_Abs_Shift": float(np.percentile(diff_b2, 95)),
                        "Spearman_Rho": rho_b2, "AUROC_Orig": auc0, "AUROC_Shift": float(roc_auc_score(y_e, pb2)),
                    })
            for iname, Xi, Mi, Di, Xri, Xli, fsp in tests_mi:
                pi = predict_bundle_probs(mm, seed_bundles[mm], Xi, Mi, Di, S_e_n, Xri, Xli, eicu["static"], fixed_sp=fsp)
                diff = np.abs(p0 - pi)
                rho = float(stats.spearmanr(p0, pi).statistic)
                mask_rows.append({
                    "Benchmark": "P12_to_eICU", "Seed": seed, "Model": mm, "Intervention": iname,
                    "Mean_Abs_Shift": float(diff.mean()), "P95_Abs_Shift": float(np.percentile(diff, 95)),
                    "Spearman_Rho": rho, "AUROC_Orig": auc0, "AUROC_Shift": float(roc_auc_score(y_e, pi)),
                })

        print(f"    [P12 -> eICU] Seed {seed} complete")

    pd.DataFrame(t4_rows).to_csv(TAB_DIR / "T4_v7_cross_db_p12_to_eicu.csv", index=False)
    pd.DataFrame(runtime_rows).to_csv(TAB_DIR / "T11_v7_complexity_and_runtime.csv", index=False)
    pd.DataFrame(stress_rows).to_csv(TAB_DIR / "T6_v7_missingness_stress_test.csv", index=False)
    pd.DataFrame(mask_rows).to_csv(TAB_DIR / "T18_v7_mask_intervention_stability.csv", index=False)
    pd.DataFrame(conformal_rows).to_csv(TAB_DIR / "T7_v7_conformal_pareto_frontier.csv", index=False)
    pd.DataFrame(ha_rows).to_csv(TAB_DIR / "T9_v7_organ_sensitivity_ha_attr.csv", index=False)

    # ── 5. ABLATIONS WITH ALL nHSIC CELLS FILLED + REMAINING POST-HOC PROBES ────
    print("\n  [5/7] Running Complete Ablations (All nHSIC filled + +V-REx comparison) & Remaining Probes...")
    abl_rows = []
    # 7 variants: canonical DITNet (no V-REx) vs +V-REx vs w/o u_phys vs w/o PracticeDrop vs w/o C-MMD vs w/o Dis&Aux vs Unprotected
    abl_specs = [
        ("DITNet_Proposed", "DITNet", dict(lambda_dis=0.08, lambda_cmmd=0.12, lambda_vrex=0.0, lambda_aux=0.10, practice_drop_p=0.5, use_unprotected_obs=False)),
        ("DITNet_plus_VREx", "DITNet", dict(lambda_dis=0.08, lambda_cmmd=0.12, lambda_vrex=0.08, lambda_aux=0.10, practice_drop_p=0.5, use_unprotected_obs=False)),
        ("DITNet_wo_uPhys", "DITNet_wo_uPhys", dict(lambda_dis=0.08, lambda_cmmd=0.12, lambda_vrex=0.0, lambda_aux=0.10, practice_drop_p=0.5, use_unprotected_obs=False)),
        ("DITNet_wo_PracticeDrop", "DITNet", dict(lambda_dis=0.08, lambda_cmmd=0.12, lambda_vrex=0.0, lambda_aux=0.10, practice_drop_p=0.0, use_unprotected_obs=False)),
        ("DITNet_wo_CMMD", "DITNet", dict(lambda_dis=0.08, lambda_cmmd=0.0, lambda_vrex=0.0, lambda_aux=0.10, practice_drop_p=0.5, use_unprotected_obs=False)),
        ("DITNet_wo_DisAux", "DITNet", dict(lambda_dis=0.0, lambda_cmmd=0.12, lambda_vrex=0.0, lambda_aux=0.0, practice_drop_p=0.5, use_unprotected_obs=False)),
        ("DITNet_Unprotected", "DITNet", dict(lambda_dis=0.0, lambda_cmmd=0.0, lambda_vrex=0.0, lambda_aux=0.0, practice_drop_p=0.0, use_unprotected_obs=True)),
    ]
    probe_abls = {"DITNet_wo_DisAux", "DITNet_Unprotected"}
    for bench in ("P12_to_eICU", "BIDMC_to_Emory"):
        for seed in SEEDS:
            if bench == "P12_to_eICU":
                sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
                tr_i, val_i = next(sss.split(p12["X_last"], p12["y"]))
                X_tr_n, S_tr_n, [X_val_n, X_t_n], [S_val_n, S_t_n] = exp02.standardize_tensors(
                    p12["X_last"][tr_i], p12["M"][tr_i], p12["static"][tr_i],
                    [p12["X_last"][val_i], eicu["X_last"]], [p12["M"][val_i], eicu["M"]], [p12["static"][val_i], eicu["static"]],
                )
                M_tr, D_tr, y_tr, env_tr = p12["M"][tr_i], p12["Delta"][tr_i], p12["y"][tr_i], p12["icu_type"][tr_i] - 1
                M_val, D_val, y_val = p12["M"][val_i], p12["Delta"][val_i], p12["y"][val_i]
                M_t, D_t, y_t = eicu["M"], eicu["Delta"], eicu["y"]
            else:
                src_i, tgt_i = np.where(d6["domain"] == 0)[0], np.where(d6["domain"] == 1)[0]
                sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
                tr_r, val_r = next(sss.split(src_i, d6["y"][src_i]))
                tr_i, val_i = src_i[tr_r], src_i[val_r]
                X_tr_n, S_tr_n, [X_val_n, X_t_n], [S_val_n, S_t_n] = exp02.standardize_tensors(
                    d6["X_last"][tr_i], d6["M"][tr_i], d6["static"][tr_i],
                    [d6["X_last"][val_i], d6["X_last"][tgt_i]], [d6["M"][val_i], d6["M"][tgt_i]], [d6["static"][val_i], d6["static"][tgt_i]],
                )
                M_tr, D_tr, y_tr = d6["M"][tr_i], d6["Delta"][tr_i], d6["y"][tr_i]
                env_tr = exp02.infer_neutral_envs(d6["static"][tr_i], n_envs=3)
                M_val, D_val, y_val = d6["M"][val_i], d6["Delta"][val_i], d6["y"][val_i]
                M_t, D_t, y_t = d6["M"][tgt_i], d6["Delta"][tgt_i], d6["y"][tgt_i]

            for vname, arch, kw in abl_specs:
                dres = exp02.train_and_predict_deep(
                    arch, X_tr_n, M_tr, D_tr, S_tr_n, y_tr, env_tr,
                    X_val_n, M_val, D_val, S_val_n, y_val,
                    {"tgt": (X_t_n, M_t, D_t, S_t_n)}, seed=seed, epochs=25, **kw,
                )
                cal = LRConformalCalibrator()
                cal.fit_calibration(dres["val"]["logits"], y_val)
                pt = cal.predict_proba(dres["tests"]["tgt"]["logits"])
                zp = torch.from_numpy(dres["tests"]["tgt"]["z_phys"][:2048]).to(DEVICE)
                zo = torch.from_numpy(dres["tests"]["tgt"]["z_obs"][:2048]).to(DEVICE)
                with torch.no_grad():
                    nhsic = float(normalized_hsic_loss(zp, zo).item())
                abl_rows.append({"Benchmark": bench, "Seed": seed, "Variant": vname, "Emp_nHSIC": nhsic, **exp02.eval_binary(y_t, pt)})
                if vname in probe_abls:
                    probe_rows.append(eval_posthoc_probe(dres["tests"]["tgt"]["z_phys"], M_t, vname, bench, seed))

    pd.DataFrame(abl_rows).to_csv(TAB_DIR / "T5_v7_ablations_and_hsic.csv", index=False)
    pd.DataFrame(probe_rows).to_csv(TAB_DIR / "T15_v7_posthoc_leakage_probe.csv", index=False)

    # ── 6. 3-SEED PHASE SURFACE (V-REx REMOVED: lambda_vrex = 0.0) ──────────────
    print("\n  [6/7] Running 3-seed x 25-epoch Hyperparameter Phase Grid (lambda_vrex=0.0)...")
    phase_rows = []
    for seed in SEEDS[:3]:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
        tr_i, val_i = next(sss.split(p12["X_last"], p12["y"]))
        X_tr_n, S_tr_n, [X_val_n, X_e_n], [S_val_n, S_e_n] = exp02.standardize_tensors(
            p12["X_last"][tr_i], p12["M"][tr_i], p12["static"][tr_i],
            [p12["X_last"][val_i], eicu["X_last"]], [p12["M"][val_i], eicu["M"]], [p12["static"][val_i], eicu["static"]],
        )
        env_tr = p12["icu_type"][tr_i] - 1
        for l_dis in (0.0, 0.04, 0.08, 0.16, 0.32):
            for l_inv in (0.0, 0.05, 0.12, 0.25, 0.50):
                dres = exp02.train_and_predict_deep(
                    "DITNet", X_tr_n, p12["M"][tr_i], p12["Delta"][tr_i], S_tr_n, p12["y"][tr_i], env_tr,
                    X_val_n, p12["M"][val_i], p12["Delta"][val_i], S_val_n, p12["y"][val_i],
                    {"eicu": (X_e_n, eicu["M"], eicu["Delta"], S_e_n)},
                    seed=seed, epochs=25, lambda_dis=l_dis, lambda_cmmd=l_inv, lambda_vrex=0.0,
                )
                cal = LRConformalCalibrator()
                cal.fit_calibration(dres["val"]["logits"], p12["y"][val_i])
                pe = cal.predict_proba(dres["tests"]["eicu"]["logits"], pi_target=None)
                zp = torch.from_numpy(dres["tests"]["eicu"]["z_phys"][:2048]).to(DEVICE)
                zo = torch.from_numpy(dres["tests"]["eicu"]["z_obs"][:2048]).to(DEVICE)
                with torch.no_grad():
                    nhsic = float(normalized_hsic_loss(zp, zo).item())
                phase_rows.append({"Seed": seed, "lambda_dis": l_dis, "lambda_inv": l_inv, "Emp_nHSIC": nhsic, **exp02.eval_binary(eicu["y"], pe)})
    pd.DataFrame(phase_rows).to_csv(TAB_DIR / "T8_v7_hyperparam_phase_grid.csv", index=False)

    # ── 7. SAVE CANONICAL PREDICTIONS, BOOTSTRAP 95% CIs, VALID DELONG, ALERTS, SUBGROUPS & DCA ──
    print("\n  [7/7] Computing 2,000-resample Bootstrap CIs, Seed-Averaged DeLong, Alert PPV/NNE, Subgroups & DCA...")
    save_npz: Dict[str, np.ndarray] = {}
    emory_idx = np.where(d6["domain"] == 1)[0]
    bidmc_idx = np.where(d6["domain"] == 0)[0]
    save_npz["emory_y"] = d6["y"][emory_idx]
    save_npz["bidmc_y"] = d6["y"][bidmc_idx]
    save_npz["eicu_y"] = eicu["y"]
    save_npz["eicu_hosp"] = eicu["hospital_id"]
    save_npz["eicu_sep"] = sep_mask.astype(np.uint8)
    save_npz["eicu_ap_mask"] = ap_mask.astype(np.uint8)
    save_npz["eicu_ap_prob"] = np.clip(eicu["apache_prob"], 1e-4, 1 - 1e-4)

    for bname, mdict in preds_store.items():
        for mn, plist in mdict.items():
            save_npz[f"{bname}__{mn}"] = np.stack(plist, axis=0)  # [5, N]
    np.savez_compressed(CACHE_DIR / "v7_predictions_cache.npz", **save_npz)

    # Bootstrap CIs & Seed-Averaged DeLong Tests
    boot_rows, delong_rows = [], []
    eval_cfgs = [
        ("BIDMC_to_Emory", d6["y"][emory_idx], None, "BIDMC_to_Emory"),
        ("Emory_to_BIDMC", d6["y"][bidmc_idx], None, "Emory_to_BIDMC"),
        ("P12_to_eICU_All", eicu["y"], eicu["hospital_id"], "P12_to_eICU"),
        ("P12_to_eICU_Sepsis", eicu["y"][sep_mask], eicu["hospital_id"][sep_mask], "P12_to_eICU"),
        ("P12_to_eICU_MatchedAll", eicu["y"][ap_mask], eicu["hospital_id"][ap_mask], "P12_to_eICU"),
        ("P12_to_eICU_MatchedSep", eicu["y"][ap_sep], eicu["hospital_id"][ap_sep], "P12_to_eICU"),
    ]
    mask_map = {
        "BIDMC_to_Emory": slice(None),
        "Emory_to_BIDMC": slice(None),
        "P12_to_eICU_All": slice(None),
        "P12_to_eICU_Sepsis": sep_mask,
        "P12_to_eICU_MatchedAll": ap_mask,
        "P12_to_eICU_MatchedSep": ap_sep,
    }
    for ename, y_sub, h_sub, store_k in eval_cfgs:
        sl = mask_map[ename]
        for mn, plist in preds_store[store_k].items():
            if mn == "DITNet_PriorAdj":
                continue
            mat = np.stack(plist, axis=0)[:, sl]  # [5, N_sub]
            ens_p = mat.mean(axis=0)
            row = {"Eval": ename, "Model": mn, **stratified_bootstrap_ci(y_sub, ens_p, n_boot=2000, seed=42)}
            if h_sub is not None:
                row.update(hospital_clustered_bootstrap_ci(y_sub, ens_p, h_sub, n_boot=2000, seed=42))
            boot_rows.append(row)
        if ename in ("P12_to_eICU_MatchedAll", "P12_to_eICU_MatchedSep"):
            ap_sub = np.clip(eicu["apache_prob"][sl], 1e-4, 1 - 1e-4)
            row_ap = {"Eval": ename, "Model": "Clinical_APACHE_IVa", **stratified_bootstrap_ci(y_sub, ap_sub, n_boot=2000, seed=42)}
            row_ap.update(hospital_clustered_bootstrap_ci(y_sub, ap_sub, h_sub, n_boot=2000, seed=42))
            boot_rows.append(row_ap)

    # Valid DeLong tests on per-patient 5-seed mean probabilities + single-seed median (min-max)
    for bname, y_eval, key in [("BIDMC_to_Emory", d6["y"][emory_idx], "BIDMC_to_Emory"), ("P12_to_eICU", eicu["y"], "P12_to_eICU")]:
        mat_dit = np.stack(preds_store[key]["DITNet"], axis=0)
        ens_dit = mat_dit.mean(axis=0)
        for comp in ("GRUD", "GRUD_uPhys", "TimeTransformer_uPhys", "XGBoost", "XGBoost_PhysOnly"):
            mat_c = np.stack(preds_store[key][comp], axis=0)
            ens_c = mat_c.mean(axis=0)
            p_ens = exp02.delong_p_value(y_eval, ens_dit, ens_c)
            p_seeds = [exp02.delong_p_value(y_eval, mat_dit[s], mat_c[s]) for s in range(len(SEEDS))]
            delong_rows.append({
                "Benchmark": bname, "N": len(y_eval), "Ref_Model": "DITNet", "Comp_Model": comp,
                "Ens_DITNet_AUROC": float(roc_auc_score(y_eval, ens_dit)),
                "Ens_Comp_AUROC": float(roc_auc_score(y_eval, ens_c)),
                "Ens_DeLong_P": float(p_ens),
                "Seed_Median_P": float(np.median(p_seeds)),
                "Seed_Min_P": float(np.min(p_seeds)),
                "Seed_Max_P": float(np.max(p_seeds)),
            })
    pd.DataFrame(boot_rows).to_csv(TAB_DIR / "T19_v7_bootstrap_cis.csv", index=False)
    pd.DataFrame(delong_rows).to_csv(TAB_DIR / "T10_v7_delong_tests.csv", index=False)

    # Clinical Alert-Level Operating Metrics (80% & 90% Specificity on eICU & Emory)
    alert_rows = []
    for cname, y_eval, key in [("eICU_Mortality", eicu["y"], "P12_to_eICU"), ("Emory_PreLabel_Sepsis", d6["y"][emory_idx], "BIDMC_to_Emory")]:
        for mn in ("DITNet", "TimeTransformer_uPhys", "GRUD_uPhys", "GRUD", "XGBoost", "XGBoost_PhysOnly"):
            ens_p = np.stack(preds_store[key][mn], axis=0).mean(axis=0)
            for sp_tgt in (0.80, 0.90):
                alert_rows.append({"Cohort": cname, "Model": mn, "Target_Spec": sp_tgt, **alert_metrics_at_spec(y_eval, ens_p, sp_tgt)})
    pd.DataFrame(alert_rows).to_csv(TAB_DIR / "T17_v7_alert_operating_metrics.csv", index=False)

    # Subgroup Fairness (evaluated cleanly on 5-seed ensemble predictions over N=2,492 eICU & N=8,173 Emory)
    sub_rows = []
    for cname, y_c, M_c, S_c, sep_c, key in [
        ("eICU_Mortality_Ens", eicu["y"], eicu["M"], eicu["static"], sep_mask, "P12_to_eICU"),
        ("Emory_Sepsis_Ens", d6["y"][emory_idx], d6["M"][emory_idx], d6["static"][emory_idx], None, "BIDMC_to_Emory"),
    ]:
        lab_dens = M_c[:, :, 7:].mean(axis=(1, 2))
        lab_med = np.median(lab_dens)
        strata = [
            ("Overall", np.ones(len(y_c), dtype=bool)),
            ("Low_Lab_Density", lab_dens <= lab_med),
            ("High_Lab_Density", lab_dens > lab_med),
            ("Age_<65", S_c[:, 0] < 65),
            ("Age_>=65", S_c[:, 0] >= 65),
            ("Sex_Female", S_c[:, 1] == 0),
            ("Sex_Male", S_c[:, 1] == 1),
        ]
        if sep_c is not None:
            strata.append(("Sepsis_Subgroup", sep_c))
        for sname, mk in strata:
            for mn in ("DITNet", "TimeTransformer_uPhys", "GRUD_uPhys", "GRUD", "XGBoost", "XGBoost_PhysOnly"):
                ens_p = np.stack(preds_store[key][mn], axis=0).mean(axis=0)[mk]
                yi = y_c[mk]
                sub_rows.append({
                    "Cohort": cname, "Subgroup": sname, "N": int(mk.sum()), "Positives": int(yi.sum()),
                    "Model": mn, "AUROC": float(roc_auc_score(yi, ens_p)),
                    "AUPRC": float(average_precision_score(yi, ens_p)), "ECE": exp02.compute_ece(yi, ens_p),
                })
    pd.DataFrame(sub_rows).to_csv(TAB_DIR / "T12_v7_subgroups.csv", index=False)

    # Canonical Decision Curve Analysis over uniform p_t in [0.02, 0.35]
    dca_rows = []
    thresholds = np.round(np.arange(0.02, 0.355, 0.01), 2)
    for cname, y_c, key in [("eICU_186Hosp", eicu["y"], "P12_to_eICU"), ("Emory_h6h", d6["y"][emory_idx], "BIDMC_to_Emory")]:
        prev = float(y_c.mean())
        for pt in thresholds:
            dca_rows.append({"Cohort": cname, "Threshold": float(pt), "Strategy": "Treat_All", "Net_Benefit": float(prev - (1.0 - prev) * (pt / (1.0 - pt)))})
            dca_rows.append({"Cohort": cname, "Threshold": float(pt), "Strategy": "Treat_None", "Net_Benefit": 0.0})
            for mn in ("DITNet", "TimeTransformer_uPhys", "GRUD", "XGBoost", "XGBoost_PhysOnly"):
                ens_p = np.stack(preds_store[key][mn], axis=0).mean(axis=0)
                pred = ens_p >= pt
                tp = ((pred) & (y_c == 1)).sum()
                fp = ((pred) & (y_c == 0)).sum()
                nb = (tp / len(y_c)) - (fp / len(y_c)) * (pt / (1.0 - pt))
                dca_rows.append({"Cohort": cname, "Threshold": float(pt), "Strategy": mn, "Net_Benefit": float(nb)})
    pd.DataFrame(dca_rows).to_csv(TAB_DIR / "T13_v7_decision_curve_analysis.csv", index=False)

    elapsed = (time.perf_counter() - t_start) / 60.0
    print(f"\n✅ CANONICAL V7 BENCHMARK SUITE COMPLETED IN {elapsed:.1f} MIN!")


if __name__ == "__main__":
    main()
