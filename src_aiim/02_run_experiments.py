#!/usr/bin/env python3
"""
02_run_experiments.py
=====================
Comprehensive, leak-free, multi-seed AIIM benchmark & ablation suite on GPU.

Experiments:
  Exp 1: PhysioNet 2019 Cross-Hospital Transfer (BIDMC <-> Emory) at h=6h
         + Multi-Horizon Sweep (h in {4h, 6h, 12h}) across multiple seeds
  Exp 2: PhysioNet 2012 Leave-One-ICU-Type-Out (CCU, CSRU, MICU, SICU)
         Mortality Prediction + Clinical Score Baselines (SAPS-I, SOFA)
  Exp 3: Cross-Database Zero-Shot External Transfer
         (PhysioNet 2012 Boston MIMIC-II -> eICU-CRD 186 US Hospitals)
         + Comparison vs APACHE IVa & Sepsis Subgroup Analysis
  Exp 4: Systematic Ablation Study & Normalized HSIC Disentanglement Audit
  Exp 5: Missingness-Shortcut Perturbation Stress Test (p_drop in 0..0.8)
  Exp 6: Conformal Risk-Coverage Pareto Frontier, Calibration (ECE/BSS),
         Hyperparameter Phase Diagram, Runtime/Complexity, DeLong Tests,
         & Homeostasis-Anchored Organ Perturbation Attribution (HA-Attr).
"""

from __future__ import annotations

import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import (
    DITNet,
    GRUD,
    HEALTHY_NORM_RAW,
    LRConformalCalibrator,
    TCNModel,
    TimeTransformer,
    compute_organ_counterfactuals,
    compute_phys_summary,
    conditional_mmd_loss,
    normalized_hsic_loss,
    orthogonality_loss,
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
DATA_PROC = BASE_DIR / "data" / "aiim_processed"
TAB_DIR = BASE_DIR / "results_aiim" / "tables"
CACHE_DIR = BASE_DIR / "results_aiim" / "cache"

TAB_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = [42, 101, 202, 303, 404]


# ─── METRICS & SIGNIFICANCE ─────────────────────────────────────────────────────

def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (y_prob >= edges[i]) & (y_prob < edges[i + 1]) if i < n_bins - 1 else (y_prob >= edges[i]) & (y_prob <= edges[i + 1])
        if mask.sum() > 0:
            ece += (mask.sum() / len(y_true)) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def compute_bss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    brier = brier_score_loss(y_true, y_prob)
    prev = float(y_true.mean())
    ref = brier_score_loss(y_true, np.full_like(y_prob, prev, dtype=float))
    return float(1.0 - brier / max(ref, 1e-10))


def eval_binary(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    y_prob = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    return {
        "AUROC": float(roc_auc_score(y_true, y_prob)),
        "AUPRC": float(average_precision_score(y_true, y_prob)),
        "Brier": float(brier_score_loss(y_true, y_prob)),
        "BSS": compute_bss(y_true, y_prob),
        "ECE": compute_ece(y_true, y_prob),
        "LogLoss": float(log_loss(y_true, y_prob)),
    }


def delong_p_value(y_true: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
    pos = y_true == 1
    neg = y_true == 0
    if pos.sum() < 5 or neg.sum() < 5:
        return np.nan

    def _placements(p):
        s_pos = p[pos][:, None]
        s_neg = p[neg][None, :]
        cmp = (s_pos > s_neg).astype(float) + 0.5 * (s_pos == s_neg).astype(float)
        return cmp.mean(axis=1), cmp.mean(axis=0)

    v1p, v1n = _placements(p1)
    v2p, v2n = _placements(p2)
    auc1, auc2 = v1p.mean(), v2p.mean()
    n1, n0 = pos.sum(), neg.sum()
    s10 = np.cov(v1p, v2p) / n1
    s01 = np.cov(v1n, v2n) / n0
    S = s10 + s01
    var_diff = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    if var_diff <= 1e-12:
        return 1.0
    z = (auc1 - auc2) / math.sqrt(var_diff)
    from scipy import stats
    return float(2.0 * (1.0 - stats.norm.cdf(abs(z))))


# ─── PREPROCESSING & TABULAR FEATURES ───────────────────────────────────────────

def get_channel_stats(X_last_tr: np.ndarray, M_tr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    C = X_last_tr.shape[-1]
    means = np.zeros(C, dtype=np.float32)
    stds = np.ones(C, dtype=np.float32)
    for c in range(C):
        obs_vals = X_last_tr[:, :, c][M_tr[:, :, c] == 1]
        if len(obs_vals) > 10:
            means[c] = float(np.nanmean(obs_vals))
            stds[c] = float(max(np.nanstd(obs_vals), 1e-4))
    return means, stds


def standardize_tensors(
    X_last_tr: np.ndarray,
    M_tr: np.ndarray,
    static_tr: np.ndarray,
    X_last_others: List[np.ndarray],
    M_others: List[np.ndarray],
    static_others: List[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], List[np.ndarray]]:
    C = X_last_tr.shape[-1]
    means, stds = get_channel_stats(X_last_tr, M_tr)

    def _norm_x(arr: np.ndarray) -> np.ndarray:
        out = (arr - means.reshape(1, 1, C)) / stds.reshape(1, 1, C)
        out[np.isnan(out)] = 0.0
        return np.clip(out, -8.0, 8.0).astype(np.float32)

    s_mean = np.nanmean(static_tr, axis=0, keepdims=True)
    s_std = np.maximum(np.nanstd(static_tr, axis=0, keepdims=True), 1e-4)

    def _norm_s(arr: np.ndarray) -> np.ndarray:
        out = (arr - s_mean) / s_std
        out[np.isnan(out)] = 0.0
        return out.astype(np.float32)

    return (
        _norm_x(X_last_tr),
        _norm_s(static_tr),
        [_norm_x(x) for x in X_last_others],
        [_norm_s(s) for s in static_others],
    )


def build_tabular_summary(
    X_raw: np.ndarray,
    X_last: np.ndarray,
    M: np.ndarray,
    static: np.ndarray,
    include_missing_rate: bool = True,
) -> np.ndarray:
    N, T, C = X_raw.shape
    half = T // 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        c_mean = np.nanmean(X_raw, axis=1)
        c_std = np.nanstd(X_raw, axis=1)
        c_min = np.nanmin(X_raw, axis=1)
        c_max = np.nanmax(X_raw, axis=1)
        c_last = X_last[:, -1, :]
        h1 = np.nanmean(X_raw[:, :half, :], axis=1)
        h2 = np.nanmean(X_raw[:, half:, :], axis=1)
        c_trend = h2 - h1

    feats = [c_mean, c_std, c_min, c_max, c_last, c_trend, static]
    if include_missing_rate:
        feats.append(M.mean(axis=1).astype(np.float32))
    return np.hstack(feats).astype(np.float32)


def infer_neutral_envs(static: np.ndarray, n_envs: int = 3) -> np.ndarray:
    """Split training hospital into neutral demographic age tertiles (unconfounded with lab counts)."""
    ages = static[:, 0]
    qs = np.quantile(ages, np.linspace(0, 1, n_envs + 1))
    return np.digitize(ages, qs[1:-1]).astype(np.int64)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ─── PYTORCH TRAINING & INFERENCE ───────────────────────────────────────────────

def train_and_predict_deep(
    arch_name: str,
    X_tr: np.ndarray, M_tr: np.ndarray, D_tr: np.ndarray, S_tr: np.ndarray, y_tr: np.ndarray, env_tr: np.ndarray,
    X_val: np.ndarray, M_val: np.ndarray, D_val: np.ndarray, S_val: np.ndarray, y_val: np.ndarray,
    test_sets: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    seed: int = 42,
    epochs: int = 25,
    batch_size: int = 256,
    lr: float = 1.2e-3,
    lambda_dis: float = 0.08,
    lambda_cmmd: float = 0.12,
    lambda_vrex: float = 0.08,
    lambda_aux: float = 0.10,
    practice_drop_p: float = 0.5,
    use_unprotected_obs: bool = False,
) -> Dict[str, Any]:
    set_seed(seed)
    n_envs = int(max(env_tr.max() + 1, 2))
    c_dim = X_tr.shape[-1]
    is_dit = arch_name.startswith("DITNet")
    use_ps = arch_name in ("GRUD_uPhys", "TimeTransformer_uPhys")

    if is_dit:
        sp_tr = compute_phys_summary(X_tr, M_tr)
        sp_val = compute_phys_summary(X_val, M_val)
        sp_tests = {k: compute_phys_summary(v[0], v[1]) for k, v in test_sets.items()}
        model = DITNet(c_dim=c_dim, static_dim=S_tr.shape[-1], d_phys=64, d_obs=32, n_envs=n_envs, dropout=0.30).to(DEVICE)
        if arch_name == "DITNet_wo_uPhys":
            model.disable_u_phys = True
        extra_head = nn.Linear(64 + 32, 1).to(DEVICE) if use_unprotected_obs else None
        weight_decay = 1.5e-3
    elif arch_name.startswith("GRUD"):
        sp_tr = compute_phys_summary(X_tr, M_tr) if use_ps else np.zeros((len(X_tr), 1), dtype=np.float32)
        sp_val = compute_phys_summary(X_val, M_val) if use_ps else np.zeros((len(X_val), 1), dtype=np.float32)
        sp_tests = {k: (compute_phys_summary(v[0], v[1]) if use_ps else np.zeros((len(v[0]), 1), dtype=np.float32)) for k, v in test_sets.items()}
        model = GRUD(c_dim=c_dim, static_dim=S_tr.shape[-1], hidden_dim=64, n_envs=n_envs, dropout=0.25, use_phys_summ=use_ps).to(DEVICE)
        extra_head = None
        weight_decay = 2e-4
    elif arch_name == "TCN":
        sp_tr = np.zeros((len(X_tr), 1), dtype=np.float32)
        sp_val = np.zeros((len(X_val), 1), dtype=np.float32)
        sp_tests = {k: np.zeros((len(v[0]), 1), dtype=np.float32) for k, v in test_sets.items()}
        model = TCNModel(c_dim=c_dim, static_dim=S_tr.shape[-1], hidden_dim=64, dropout=0.25).to(DEVICE)
        extra_head = None
        weight_decay = 2e-4
    elif arch_name.startswith("TimeTransformer"):
        sp_tr = compute_phys_summary(X_tr, M_tr) if use_ps else np.zeros((len(X_tr), 1), dtype=np.float32)
        sp_val = compute_phys_summary(X_val, M_val) if use_ps else np.zeros((len(X_val), 1), dtype=np.float32)
        sp_tests = {k: (compute_phys_summary(v[0], v[1]) if use_ps else np.zeros((len(v[0]), 1), dtype=np.float32)) for k, v in test_sets.items()}
        model = TimeTransformer(c_dim=c_dim, static_dim=S_tr.shape[-1], d_model=64, nhead=4, t_max=X_tr.shape[1], dropout=0.25, use_phys_summ=use_ps).to(DEVICE)
        extra_head = None
        weight_decay = 2e-4
    else:
        raise ValueError(f"Unknown arch: {arch_name}")

    params = list(model.parameters()) + (list(extra_head.parameters()) if extra_head is not None else [])
    n_params = sum(p.numel() for p in params if p.requires_grad)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    bce_none = nn.BCEWithLogitsLoss(reduction="none")
    ce_loss = nn.CrossEntropyLoss()

    ds_tr = TensorDataset(
        torch.from_numpy(X_tr), torch.from_numpy(M_tr.astype(np.float32)),
        torch.from_numpy(D_tr), torch.from_numpy(S_tr), torch.from_numpy(sp_tr),
        torch.from_numpy(y_tr.astype(np.float32)), torch.from_numpy(env_tr),
    )
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=False)

    best_val_auc = -1.0
    best_state = None
    best_extra = None
    t0 = time.perf_counter()

    for ep in range(epochs):
        model.train()
        if extra_head is not None:
            extra_head.train()
        grl_alpha = min(1.0, (ep + 1) / max(1, epochs * 0.5))

        for xb, mb, db, sb, pb, yb, eb in dl_tr:
            xb, mb, db, sb, pb, yb, eb = (
                xb.to(DEVICE), mb.to(DEVICE), db.to(DEVICE), sb.to(DEVICE),
                pb.to(DEVICE), yb.to(DEVICE), eb.to(DEVICE),
            )
            optimizer.zero_grad()

            if is_dit:
                out = model(xb, mb, db, sb, pb, practice_drop_p=(0.0 if use_unprotected_obs else practice_drop_p))
                logits = extra_head(torch.cat([out["z_phys"], out["z_obs"]], dim=-1)).squeeze(-1) if extra_head is not None else out["logits_train"]
            elif arch_name.startswith("GRUD"):
                out = model(xb, mb, db, sb, grl_alpha=grl_alpha, phys_summ=(pb if use_ps else None))
                logits = out["logits"]
            else:
                out = model(xb, mb, db, sb, phys_summ=pb) if use_ps else model(xb, mb, db, sb)
                logits = out["logits"]

            losses_vec = bce_none(logits, yb)
            total_loss = losses_vec.mean()

            if (is_dit and lambda_vrex > 0) or arch_name == "GRUD_VREx":
                env_losses = [losses_vec[eb == e_id].mean() for e_id in torch.unique(eb) if (eb == e_id).sum() >= 4]
                if len(env_losses) >= 2:
                    total_loss = total_loss + (lambda_vrex if is_dit else 0.3) * torch.var(torch.stack(env_losses), unbiased=False)

            if arch_name == "GRUD_IRM":
                scale = torch.tensor(1.0, device=DEVICE, requires_grad=True)
                irm_losses = []
                for e_id in torch.unique(eb):
                    em = eb == e_id
                    if em.sum() >= 4:
                        l_e = bce_none(logits[em] * scale, yb[em]).mean()
                        g = torch.autograd.grad(l_e, [scale], create_graph=True)[0]
                        irm_losses.append((g ** 2).sum())
                if irm_losses:
                    total_loss = total_loss + 0.5 * torch.stack(irm_losses).mean()

            if arch_name == "GRUD_DANN":
                total_loss = total_loss + 0.3 * ce_loss(out["env_logits_phys_adv"], eb)

            if is_dit:
                if lambda_dis > 0:
                    total_loss = total_loss + lambda_dis * (
                        normalized_hsic_loss(out["z_phys"], out["z_obs"])
                        + orthogonality_loss(out["z_phys"], out["z_obs"])
                    )
                if lambda_cmmd > 0:
                    total_loss = total_loss + lambda_cmmd * conditional_mmd_loss(out["z_phys"], yb.long(), eb)
                if lambda_aux > 0:
                    total_loss = total_loss + lambda_aux * ce_loss(out["env_logits_obs"], eb)

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            optimizer.step()

        scheduler.step()

        val_out = _infer_deep(model, extra_head, is_dit, X_val, M_val, D_val, S_val, sp_val)
        val_auc = roc_auc_score(y_val, val_out["logits"])
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_extra = {k: v.detach().cpu().clone() for k, v in extra_head.state_dict().items()} if extra_head is not None else None

    train_time = time.perf_counter() - t0
    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    if extra_head is not None and best_extra is not None:
        extra_head.load_state_dict({k: v.to(DEVICE) for k, v in best_extra.items()})

    t_inf0 = time.perf_counter()
    val_res = _infer_deep(model, extra_head, is_dit, X_val, M_val, D_val, S_val, sp_val)
    test_res = {
        k: _infer_deep(model, extra_head, is_dit, Xt, Mt, Dt, St, sp_tests[k])
        for k, (Xt, Mt, Dt, St) in test_sets.items()
    }
    inf_ms = ((time.perf_counter() - t_inf0) * 1000.0) / max(len(X_val) + sum(len(v[0]) for v in test_sets.values()), 1)

    return {
        "model": model,
        "extra_head": extra_head,
        "val": val_res,
        "tests": test_res,
        "n_params": n_params,
        "train_time_s": train_time,
        "inf_ms": inf_ms,
    }


@torch.no_grad()
def _infer_deep(
    model: nn.Module,
    extra_head: Optional[nn.Module],
    is_dit: bool,
    X: np.ndarray, M: np.ndarray, D: np.ndarray, S: np.ndarray, sp: Optional[np.ndarray] = None,
    batch_size: int = 512,
) -> Dict[str, np.ndarray]:
    model.eval()
    if extra_head is not None:
        extra_head.eval()
    use_ps = bool(getattr(model, "use_phys_summ", False))
    if sp is None:
        sp = compute_phys_summary(X, M) if (is_dit or use_ps) else np.zeros((len(X), 1), dtype=np.float32)
    ds = TensorDataset(
        torch.from_numpy(X), torch.from_numpy(M.astype(np.float32)),
        torch.from_numpy(D), torch.from_numpy(S), torch.from_numpy(sp),
    )
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False)
    logits_all, zp_all, zo_all = [], [], []
    for xb, mb, db, sb, pb in dl:
        xb, mb, db, sb, pb = xb.to(DEVICE), mb.to(DEVICE), db.to(DEVICE), sb.to(DEVICE), pb.to(DEVICE)
        if is_dit:
            out = model(xb, mb, db, sb, pb)
            lg = extra_head(torch.cat([out["z_phys"], out["z_obs"]], dim=-1)).squeeze(-1) if extra_head is not None else out["logits"]
        else:
            out = model(xb, mb, db, sb, phys_summ=pb) if use_ps else model(xb, mb, db, sb)
            lg = out["logits"]
        logits_all.append(lg.cpu().numpy())
        zp_all.append(out["z_phys"].cpu().numpy())
        if "z_obs" in out:
            zo_all.append(out["z_obs"].cpu().numpy())

    res = {"logits": np.concatenate(logits_all), "z_phys": np.vstack(zp_all)}
    if zo_all:
        res["z_obs"] = np.vstack(zo_all)
    return res


# ─── TABULAR BASELINES ──────────────────────────────────────────────────────────

def run_tabular_baselines(
    X_raw_tr: np.ndarray, X_last_tr: np.ndarray, M_tr: np.ndarray, S_tr: np.ndarray, y_tr: np.ndarray,
    X_raw_val: np.ndarray, X_last_val: np.ndarray, M_val: np.ndarray, S_val: np.ndarray, y_val: np.ndarray,
    test_dict: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    seed: int = 42,
) -> Dict[str, Dict[str, Any]]:
    tr_feat = build_tabular_summary(X_raw_tr, X_last_tr, M_tr, S_tr, include_missing_rate=True)
    val_feat = build_tabular_summary(X_raw_val, X_last_val, M_val, S_val, include_missing_rate=True)

    imp = SimpleImputer(strategy="median")
    tr_imp = imp.fit_transform(tr_feat)
    val_imp = imp.transform(val_feat)
    sc = StandardScaler()
    tr_sc = sc.fit_transform(tr_imp)
    val_sc = sc.transform(val_imp)

    test_feats = {}
    for k, (Xr, Xl, Mt, St) in test_dict.items():
        tf = build_tabular_summary(Xr, Xl, Mt, St, include_missing_rate=True)
        ti = imp.transform(tf)
        test_feats[k] = (ti, sc.transform(ti))

    out = {}

    t0 = time.perf_counter()
    lr_clf = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=seed)
    lr_clf.fit(tr_sc, y_tr)
    lr_tr_time = time.perf_counter() - t0
    t_inf0 = time.perf_counter()
    lr_val_logits = lr_clf.decision_function(val_sc)
    lr_test_logits = {k: lr_clf.decision_function(v[1]) for k, v in test_feats.items()}
    lr_inf_ms = ((time.perf_counter() - t_inf0) * 1000.0) / max(len(val_sc) + sum(len(v[1]) for v in test_feats.values()), 1)
    out["LogisticRegression"] = {
        "val_logits": lr_val_logits,
        "test_logits": lr_test_logits,
        "train_time_s": lr_tr_time,
        "inf_ms": float(lr_inf_ms),
        "n_params": tr_sc.shape[1] + 1,
    }

    if HAS_XGB:
        t0 = time.perf_counter()
        xgb_clf = xgb.XGBClassifier(
            n_estimators=400, max_depth=4, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.8,
            tree_method="hist", device="cuda" if torch.cuda.is_available() else "cpu",
            eval_metric="auc", early_stopping_rounds=25, random_state=seed,
        )
        xgb_clf.fit(tr_imp, y_tr, eval_set=[(val_imp, y_val)], verbose=False)
        xgb_tr_time = time.perf_counter() - t0
        def _xgb_logit(m, X_):
            p = np.clip(m.predict_proba(X_)[:, 1], 1e-6, 1 - 1e-6)
            return np.log(p / (1.0 - p))
        t_inf0 = time.perf_counter()
        x_val_l = _xgb_logit(xgb_clf, val_imp)
        x_test_l = {k: _xgb_logit(xgb_clf, v[0]) for k, v in test_feats.items()}
        xgb_inf_ms = ((time.perf_counter() - t_inf0) * 1000.0) / max(len(val_imp) + sum(len(v[0]) for v in test_feats.values()), 1)
        xgb_nodes = int(len(xgb_clf.get_booster().trees_to_dataframe()))
        out["XGBoost"] = {
            "val_logits": x_val_l,
            "test_logits": x_test_l,
            "train_time_s": xgb_tr_time,
            "inf_ms": float(xgb_inf_ms),
            "n_params": xgb_nodes,
            "clf": xgb_clf, "imp": imp,
        }

    if HAS_LGB:
        t0 = time.perf_counter()
        lgb_clf = lgb.LGBMClassifier(
            n_estimators=400, max_depth=4, num_leaves=15, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.8,
            random_state=seed, verbose=-1, n_jobs=16,
        )
        lgb_clf.fit(tr_imp, y_tr, eval_set=[(val_imp, y_val)], callbacks=[lgb.early_stopping(25, verbose=False)])
        lgb_tr_time = time.perf_counter() - t0
        def _lgb_logit(m, X_):
            p = np.clip(m.predict_proba(X_)[:, 1], 1e-6, 1 - 1e-6)
            return np.log(p / (1.0 - p))
        t_inf0 = time.perf_counter()
        l_val_l = _lgb_logit(lgb_clf, val_imp)
        l_test_l = {k: _lgb_logit(lgb_clf, v[0]) for k, v in test_feats.items()}
        lgb_inf_ms = ((time.perf_counter() - t_inf0) * 1000.0) / max(len(val_imp) + sum(len(v[0]) for v in test_feats.values()), 1)
        lgb_nodes = int(len(lgb_clf.booster_.trees_to_dataframe()))
        out["LightGBM"] = {
            "val_logits": l_val_l,
            "test_logits": l_test_l,
            "train_time_s": lgb_tr_time,
            "inf_ms": float(lgb_inf_ms),
            "n_params": lgb_nodes,
        }

    return out


# ─── EXP 1: PHYSIONET 2019 CROSS-HOSPITAL + MULTI-HORIZON ───────────────────────

def run_exp1_physionet2019() -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    print("\n" + "=" * 72)
    print(" EXP 1: PHYSIONET 2019 CROSS-HOSPITAL & MULTI-HORIZON BENCHMARK")
    print("=" * 72)

    records = []
    horizon_records = []
    saved_cache: Dict[str, Any] = {}

    d6 = np.load(DATA_PROC / "physionet2019_h6.npz")
    X_raw, X_last, M, D, S, y, dom = (
        d6["X_raw"], d6["X_last"], d6["M"], d6["Delta"], d6["static"], d6["y"], d6["domain"]
    )
    models_to_run = ["DITNet", "GRUD", "GRUD_DANN", "GRUD_IRM", "GRUD_VREx", "TCN", "TimeTransformer"]

    for dir_name, src_id, tgt_id in [("BIDMC_to_Emory", 0, 1), ("Emory_to_BIDMC", 1, 0)]:
        src_idx = np.where(dom == src_id)[0]
        tgt_idx = np.where(dom == tgt_id)[0]

        for seed in SEEDS:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
            tr_rel, val_rel = next(sss.split(src_idx, y[src_idx]))
            tr_i, val_i = src_idx[tr_rel], src_idx[val_rel]

            X_tr_n, S_tr_n, [X_val_n, X_tgt_n], [S_val_n, S_tgt_n] = standardize_tensors(
                X_last[tr_i], M[tr_i], S[tr_i],
                [X_last[val_i], X_last[tgt_idx]], [M[val_i], M[tgt_idx]], [S[val_i], S[tgt_idx]],
            )
            env_tr = infer_neutral_envs(S[tr_i], n_envs=3)

            tab_res = run_tabular_baselines(
                X_raw[tr_i], X_last[tr_i], M[tr_i], S[tr_i], y[tr_i],
                X_raw[val_i], X_last[val_i], M[val_i], S[val_i], y[val_i],
                {"target": (X_raw[tgt_idx], X_last[tgt_idx], M[tgt_idx], S[tgt_idx])}, seed=seed,
            )
            for mname, tres in tab_res.items():
                cal = LRConformalCalibrator(alpha=0.10)
                cal.fit_calibration(tres["val_logits"], y[val_i])
                p_val = cal.predict_proba(tres["val_logits"])
                p_tgt = cal.predict_proba(tres["test_logits"]["target"])
                records.append({"Direction": dir_name, "Seed": seed, "Model": mname, "Split": "Source_Val", **eval_binary(y[val_i], p_val), "Train_Time_s": tres["train_time_s"], "n_params": tres["n_params"], "Inf_ms": tres["inf_ms"]})
                records.append({"Direction": dir_name, "Seed": seed, "Model": mname, "Split": "Target_ZeroShot", **eval_binary(y[tgt_idx], p_tgt), "Train_Time_s": tres["train_time_s"], "n_params": tres["n_params"], "Inf_ms": tres["inf_ms"]})
                if dir_name == "BIDMC_to_Emory" and seed == 42 and mname == "XGBoost":
                    saved_cache["p19_xgb_bundle"] = tres

            dit_auc = 0.0
            for mname in models_to_run:
                dres = train_and_predict_deep(
                    mname, X_tr_n, M[tr_i], D[tr_i], S_tr_n, y[tr_i], env_tr,
                    X_val_n, M[val_i], D[val_i], S_val_n, y[val_i],
                    {"target": (X_tgt_n, M[tgt_idx], D[tgt_idx], S_tgt_n)}, seed=seed, epochs=25,
                )
                cal = LRConformalCalibrator(alpha=0.10)
                cal.fit_calibration(dres["val"]["logits"], y[val_i])
                p_val = cal.predict_proba(dres["val"]["logits"])
                p_tgt = cal.predict_proba(dres["tests"]["target"]["logits"])
                m_tgt = eval_binary(y[tgt_idx], p_tgt)
                if mname == "DITNet":
                    dit_auc = m_tgt["AUROC"]
                records.append({"Direction": dir_name, "Seed": seed, "Model": mname, "Split": "Source_Val", **eval_binary(y[val_i], p_val), "Train_Time_s": dres["train_time_s"], "n_params": dres["n_params"], "Inf_ms": dres["inf_ms"]})
                records.append({"Direction": dir_name, "Seed": seed, "Model": mname, "Split": "Target_ZeroShot", **m_tgt, "Train_Time_s": dres["train_time_s"], "n_params": dres["n_params"], "Inf_ms": dres["inf_ms"]})

                if dir_name == "BIDMC_to_Emory" and seed == 42 and mname in ("DITNet", "GRUD"):
                    saved_cache[f"p19_{mname}"] = {
                        "dres": dres, "y_val": y[val_i], "y_tgt": y[tgt_idx],
                        "X_tgt_n": X_tgt_n, "M_tgt": M[tgt_idx], "D_tgt": D[tgt_idx], "S_tgt_n": S_tgt_n,
                        "X_raw_tgt": X_raw[tgt_idx], "X_last_tgt": X_last[tgt_idx], "S_raw_tgt": S[tgt_idx],
                        "p_tgt": p_tgt,
                    }

            print(f"  [{dir_name}] Seed {seed} complete | Target AUROC DITNet={dit_auc:.4f}")

    # Multi-horizon sweep h in {4, 6, 12} for BIDMC -> Emory (3 seeds)
    for h in (4, 6, 12):
        dh = np.load(DATA_PROC / f"physionet2019_h{h}.npz")
        Xr, Xl, Mh, Dh, Sh, yh, domh = dh["X_raw"], dh["X_last"], dh["M"], dh["Delta"], dh["static"], dh["y"], dh["domain"]
        src_i, tgt_i = np.where(domh == 0)[0], np.where(domh == 1)[0]
        for seed in SEEDS[:3]:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
            tr_r, val_r = next(sss.split(src_i, yh[src_i]))
            tr_i, val_i = src_i[tr_r], src_i[val_r]
            X_tr_n, S_tr_n, [X_val_n, X_tgt_n], [S_val_n, S_tgt_n] = standardize_tensors(
                Xl[tr_i], Mh[tr_i], Sh[tr_i], [Xl[val_i], Xl[tgt_i]], [Mh[val_i], Mh[tgt_i]], [Sh[val_i], Sh[tgt_i]]
            )
            env_tr = infer_neutral_envs(Sh[tr_i], n_envs=3)
            for mn in ["DITNet", "GRUD", "TimeTransformer"]:
                dres = train_and_predict_deep(
                    mn, X_tr_n, Mh[tr_i], Dh[tr_i], S_tr_n, yh[tr_i], env_tr,
                    X_val_n, Mh[val_i], Dh[val_i], S_val_n, yh[val_i],
                    {"target": (X_tgt_n, Mh[tgt_i], Dh[tgt_i], S_tgt_n)}, seed=seed, epochs=24,
                )
                cal = LRConformalCalibrator()
                cal.fit_calibration(dres["val"]["logits"], yh[val_i])
                p_tgt = cal.predict_proba(dres["tests"]["target"]["logits"])
                horizon_records.append({"Horizon_h": h, "Seed": seed, "Model": mn, **eval_binary(yh[tgt_i], p_tgt)})

            tab_h = run_tabular_baselines(
                Xr[tr_i], Xl[tr_i], Mh[tr_i], Sh[tr_i], yh[tr_i],
                Xr[val_i], Xl[val_i], Mh[val_i], Sh[val_i], yh[val_i],
                {"target": (Xr[tgt_i], Xl[tgt_i], Mh[tgt_i], Sh[tgt_i])}, seed=seed,
            )
            for mn in ["XGBoost", "LightGBM"]:
                if mn in tab_h:
                    cal = LRConformalCalibrator()
                    cal.fit_calibration(tab_h[mn]["val_logits"], yh[val_i])
                    p_tgt = cal.predict_proba(tab_h[mn]["test_logits"]["target"])
                    horizon_records.append({"Horizon_h": h, "Seed": seed, "Model": mn, **eval_binary(yh[tgt_i], p_tgt)})

    df1 = pd.DataFrame(records)
    df1_hor = pd.DataFrame(horizon_records)
    df1.to_csv(TAB_DIR / "T1_physionet2019_cross_hospital_raw.csv", index=False)
    df1_hor.to_csv(TAB_DIR / "T2_physionet2019_multi_horizon.csv", index=False)
    return df1, df1_hor, saved_cache


# ─── EXP 2 & 3: PHYSIONET 2012 LEAVE-ONE-ICU-OUT -> eICU MULTI-HOSPITAL ─────────

def run_exp2_and_exp3_mortality() -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    print("\n" + "=" * 72)
    print(" EXP 2 & 3: PHYSIONET 2012 LEAVE-ONE-ICU-OUT & eICU CROSS-DATABASE")
    print("=" * 72)

    p12 = np.load(DATA_PROC / "physionet2012_48h.npz")
    X_raw, X_last, M, D, S, y, icu_type, saps1, sofa = (
        p12["X_raw"], p12["X_last"], p12["M"], p12["Delta"], p12["static"],
        p12["y"], p12["icu_type"], p12["saps1"], p12["sofa"],
    )
    icu_names = {1: "CCU", 2: "CSRU", 3: "MICU", 4: "SICU"}
    eicu = np.load(DATA_PROC / "eicu_demo_48h.npz")
    print(f"  Loaded eICU external validation: N={len(eicu['y']):,} across {len(np.unique(eicu['hospital_id']))} hospitals")

    loto_records = []
    deep_models = ["DITNet", "GRUD", "GRUD_DANN", "GRUD_IRM", "GRUD_VREx", "TCN", "TimeTransformer"]

    for holdout_icu in (1, 2, 3, 4):
        src_idx = np.where(icu_type != holdout_icu)[0]
        tgt_idx = np.where(icu_type == holdout_icu)[0]

        valid_sofa = sofa[tgt_idx] >= 0
        if valid_sofa.sum() > 20:
            loto_records.append({"Holdout_ICU": icu_names[holdout_icu], "Seed": 0, "Model": "Clinical_SOFA", "AUROC": float(roc_auc_score(y[tgt_idx][valid_sofa], sofa[tgt_idx][valid_sofa])), "AUPRC": float(average_precision_score(y[tgt_idx][valid_sofa], sofa[tgt_idx][valid_sofa]))})
        valid_saps = saps1[tgt_idx] >= 0
        if valid_saps.sum() > 20:
            loto_records.append({"Holdout_ICU": icu_names[holdout_icu], "Seed": 0, "Model": "Clinical_SAPS1", "AUROC": float(roc_auc_score(y[tgt_idx][valid_saps], saps1[tgt_idx][valid_saps])), "AUPRC": float(average_precision_score(y[tgt_idx][valid_saps], saps1[tgt_idx][valid_saps]))})

        for seed in SEEDS[:3]:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
            tr_r, val_r = next(sss.split(src_idx, y[src_idx]))
            tr_i, val_i = src_idx[tr_r], src_idx[val_r]

            X_tr_n, S_tr_n, [X_val_n, X_tgt_n], [S_val_n, S_tgt_n] = standardize_tensors(
                X_last[tr_i], M[tr_i], S[tr_i], [X_last[val_i], X_last[tgt_idx]], [M[val_i], M[tgt_idx]], [S[val_i], S[tgt_idx]],
            )
            uniq_ic = sorted(np.unique(icu_type[tr_i]).tolist())
            ic_map = {k: idx for idx, k in enumerate(uniq_ic)}
            env_tr = np.array([ic_map[k] for k in icu_type[tr_i]], dtype=np.int64)

            tab_res = run_tabular_baselines(
                X_raw[tr_i], X_last[tr_i], M[tr_i], S[tr_i], y[tr_i],
                X_raw[val_i], X_last[val_i], M[val_i], S[val_i], y[val_i],
                {"target": (X_raw[tgt_idx], X_last[tgt_idx], M[tgt_idx], S[tgt_idx])}, seed=seed,
            )
            for mn, tres in tab_res.items():
                cal = LRConformalCalibrator()
                cal.fit_calibration(tres["val_logits"], y[val_i])
                p_tgt = cal.predict_proba(tres["test_logits"]["target"])
                loto_records.append({"Holdout_ICU": icu_names[holdout_icu], "Seed": seed, "Model": mn, **eval_binary(y[tgt_idx], p_tgt)})

            for mn in deep_models:
                dres = train_and_predict_deep(
                    mn, X_tr_n, M[tr_i], D[tr_i], S_tr_n, y[tr_i], env_tr,
                    X_val_n, M[val_i], D[val_i], S_val_n, y[val_i],
                    {"target": (X_tgt_n, M[tgt_idx], D[tgt_idx], S_tgt_n)}, seed=seed, epochs=25,
                )
                cal = LRConformalCalibrator()
                cal.fit_calibration(dres["val"]["logits"], y[val_i])
                p_tgt = cal.predict_proba(dres["tests"]["target"]["logits"])
                loto_records.append({"Holdout_ICU": icu_names[holdout_icu], "Seed": seed, "Model": mn, **eval_binary(y[tgt_idx], p_tgt)})

        icu_lbl = icu_names[holdout_icu]
        dit_loto_mean = np.mean([r["AUROC"] for r in loto_records if r["Holdout_ICU"] == icu_lbl and r["Model"] == "DITNet"])
        print(f"  [LOTO {icu_lbl}] complete | DITNet mean AUROC={dit_loto_mean:.4f}")

    # Exp 3: PhysioNet 2012 -> eICU-CRD (5 seeds)
    cross_db_records = []
    cross_db_cache = {}
    y_e = eicu["y"]
    sep_mask = eicu["is_sepsis"] == 1
    ap_mask = ~np.isnan(eicu["apache_prob"]) & (eicu["apache_prob"] >= 0)
    if ap_mask.sum() > 50:
        cross_db_records.append({
            "Cohort": "eICU_All_186Hosp", "Seed": 0, "Model": "Clinical_APACHE_IVa",
            **eval_binary(y_e[ap_mask], np.clip(eicu["apache_prob"][ap_mask], 1e-4, 1 - 1e-4)),
        })
    ap_sep = ap_mask & sep_mask
    if ap_sep.sum() > 20:
        cross_db_records.append({
            "Cohort": "eICU_Sepsis_Subgroup", "Seed": 0, "Model": "Clinical_APACHE_IVa",
            **eval_binary(y_e[ap_sep], np.clip(eicu["apache_prob"][ap_sep], 1e-4, 1 - 1e-4)),
        })

    for seed in SEEDS:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
        tr_i, val_i = next(sss.split(X_last, y))

        X_tr_n, S_tr_n, [X_val_n, X_eicu_n], [S_val_n, S_eicu_n] = standardize_tensors(
            X_last[tr_i], M[tr_i], S[tr_i],
            [X_last[val_i], eicu["X_last"]], [M[val_i], eicu["M"]], [S[val_i], eicu["static"]],
        )
        env_tr = icu_type[tr_i] - 1

        tab_res = run_tabular_baselines(
            X_raw[tr_i], X_last[tr_i], M[tr_i], S[tr_i], y[tr_i],
            X_raw[val_i], X_last[val_i], M[val_i], S[val_i], y[val_i],
            {"eicu": (eicu["X_raw"], eicu["X_last"], eicu["M"], eicu["static"])}, seed=seed,
        )
        for mn, tres in tab_res.items():
            cal = LRConformalCalibrator()
            cal.fit_calibration(tres["val_logits"], y[val_i])
            p_e_raw = cal.predict_proba(tres["test_logits"]["eicu"])
            p_e_adj = cal.predict_proba(tres["test_logits"]["eicu"], pi_target=float(y_e.mean()))
            cross_db_records.append({"Cohort": "eICU_All_186Hosp", "Seed": seed, "Model": mn, **eval_binary(y_e, p_e_raw)})
            cross_db_records.append({"Cohort": "eICU_All_PriorAdj", "Seed": seed, "Model": mn, **eval_binary(y_e, p_e_adj)})
            cross_db_records.append({"Cohort": "eICU_Sepsis_Subgroup", "Seed": seed, "Model": mn, **eval_binary(y_e[sep_mask], p_e_raw[sep_mask])})
            if seed == 42 and mn == "XGBoost":
                cross_db_cache["eicu_xgb_bundle"] = tres

        dit_auc = 0.0
        for mn in deep_models:
            dres = train_and_predict_deep(
                mn, X_tr_n, M[tr_i], D[tr_i], S_tr_n, y[tr_i], env_tr,
                X_val_n, M[val_i], D[val_i], S_val_n, y[val_i],
                {"eicu": (X_eicu_n, eicu["M"], eicu["Delta"], S_eicu_n)}, seed=seed, epochs=25,
            )
            cal = LRConformalCalibrator()
            cal.fit_calibration(dres["val"]["logits"], y[val_i])
            p_e_raw = cal.predict_proba(dres["tests"]["eicu"]["logits"])
            p_e_adj = cal.predict_proba(dres["tests"]["eicu"]["logits"], pi_target=float(y_e.mean()))
            m_e = eval_binary(y_e, p_e_raw)
            if mn == "DITNet":
                dit_auc = m_e["AUROC"]
            cross_db_records.append({"Cohort": "eICU_All_186Hosp", "Seed": seed, "Model": mn, **m_e})
            cross_db_records.append({"Cohort": "eICU_All_PriorAdj", "Seed": seed, "Model": mn, **eval_binary(y_e, p_e_adj)})
            cross_db_records.append({"Cohort": "eICU_Sepsis_Subgroup", "Seed": seed, "Model": mn, **eval_binary(y_e[sep_mask], p_e_raw[sep_mask])})

            if seed == 42 and mn in ("DITNet", "GRUD"):
                cross_db_cache[f"eicu_{mn}"] = {
                    "dres": dres, "y_val": y[val_i], "y_eicu": y_e,
                    "X_eicu_n": X_eicu_n, "M_eicu": eicu["M"], "D_eicu": eicu["Delta"], "S_eicu_n": S_eicu_n,
                    "X_raw_eicu": eicu["X_raw"], "X_last_eicu": eicu["X_last"], "S_raw_eicu": eicu["static"],
                    "p_e_raw": p_e_raw, "p_e_adj": p_e_adj,
                }

        print(f"  [Cross-DB P12 -> eICU] Seed {seed} complete | DITNet eICU AUROC={dit_auc:.4f}")

    df2 = pd.DataFrame(loto_records)
    df3 = pd.DataFrame(cross_db_records)
    df2.to_csv(TAB_DIR / "T3_physionet2012_loto_icu.csv", index=False)
    df3.to_csv(TAB_DIR / "T4_cross_db_p12_to_eicu.csv", index=False)
    return df2, df3, cross_db_cache


# ─── EXP 4-6: ABLATIONS, STRESS TESTS, CONFORMAL, PHASE, COUNTERFACTUALS ───────

def run_ablations_stress_and_mechanisms(p19_cache: Dict, eicu_cache: Dict) -> None:
    print("\n" + "=" * 72)
    print(" EXP 4-6: ABLATIONS, MISSINGNESS STRESS, CONFORMAL PARETO, PHASE & CF")
    print("=" * 72)

    # ── Exp 4: Ablation & HSIC Audit on BOTH BIDMC->Emory and P12->eICU (5 seeds) ──
    ablation_configs = [
        ("DITNet_Full", dict(lambda_dis=0.08, lambda_cmmd=0.12, lambda_vrex=0.08, lambda_aux=0.10, practice_drop_p=0.5, use_unprotected_obs=False)),
        ("Abl_wo_Disentanglement", dict(lambda_dis=0.0, lambda_cmmd=0.12, lambda_vrex=0.08, lambda_aux=0.0, practice_drop_p=0.5, use_unprotected_obs=False)),
        ("Abl_wo_CMMD", dict(lambda_dis=0.08, lambda_cmmd=0.0, lambda_vrex=0.08, lambda_aux=0.10, practice_drop_p=0.5, use_unprotected_obs=False)),
        ("Abl_wo_VREx", dict(lambda_dis=0.08, lambda_cmmd=0.12, lambda_vrex=0.0, lambda_aux=0.10, practice_drop_p=0.5, use_unprotected_obs=False)),
        ("Abl_Unprotected_ObsConcat", dict(lambda_dis=0.0, lambda_cmmd=0.0, lambda_vrex=0.0, lambda_aux=0.0, practice_drop_p=0.0, use_unprotected_obs=True)),
    ]

    p12 = np.load(DATA_PROC / "physionet2012_48h.npz")
    eicu = np.load(DATA_PROC / "eicu_demo_48h.npz")
    d6 = np.load(DATA_PROC / "physionet2019_h6.npz")

    abl_rows = []
    # Run ablations on P12 -> eICU (strongest cross-database benchmark) & BIDMC -> Emory
    for bench_name in ["P12_to_eICU", "BIDMC_to_Emory"]:
        for seed in SEEDS:
            if bench_name == "P12_to_eICU":
                y_src, icu = p12["y"], p12["icu_type"]
                sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
                tr_i, val_i = next(sss.split(p12["X_last"], y_src))
                X_tr_n, S_tr_n, [X_val_n, X_tgt_n], [S_val_n, S_tgt_n] = standardize_tensors(
                    p12["X_last"][tr_i], p12["M"][tr_i], p12["static"][tr_i],
                    [p12["X_last"][val_i], eicu["X_last"]], [p12["M"][val_i], eicu["M"]], [p12["static"][val_i], eicu["static"]],
                )
                M_tr, D_tr, y_tr, env_tr = p12["M"][tr_i], p12["Delta"][tr_i], y_src[tr_i], icu[tr_i] - 1
                M_val, D_val, y_val = p12["M"][val_i], p12["Delta"][val_i], y_src[val_i]
                M_tgt, D_tgt, y_tgt = eicu["M"], eicu["Delta"], eicu["y"]
            else:
                dom = d6["domain"]
                src_i, tgt_i = np.where(dom == 0)[0], np.where(dom == 1)[0]
                sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
                tr_r, val_r = next(sss.split(src_i, d6["y"][src_i]))
                tr_i, val_i = src_i[tr_r], src_i[val_r]
                X_tr_n, S_tr_n, [X_val_n, X_tgt_n], [S_val_n, S_tgt_n] = standardize_tensors(
                    d6["X_last"][tr_i], d6["M"][tr_i], d6["static"][tr_i],
                    [d6["X_last"][val_i], d6["X_last"][tgt_i]], [d6["M"][val_i], d6["M"][tgt_i]], [d6["static"][val_i], d6["static"][tgt_i]],
                )
                M_tr, D_tr, y_tr = d6["M"][tr_i], d6["Delta"][tr_i], d6["y"][tr_i]
                env_tr = infer_neutral_envs(d6["static"][tr_i], n_envs=3)
                M_val, D_val, y_val = d6["M"][val_i], d6["Delta"][val_i], d6["y"][val_i]
                M_tgt, D_tgt, y_tgt = d6["M"][tgt_i], d6["Delta"][tgt_i], d6["y"][tgt_i]

            for cfg_name, kw in ablation_configs:
                dres = train_and_predict_deep(
                    "DITNet", X_tr_n, M_tr, D_tr, S_tr_n, y_tr, env_tr,
                    X_val_n, M_val, D_val, S_val_n, y_val,
                    {"target": (X_tgt_n, M_tgt, D_tgt, S_tgt_n)}, seed=seed, epochs=25, **kw,
                )
                cal = LRConformalCalibrator()
                cal.fit_calibration(dres["val"]["logits"], y_val)
                p_tgt = cal.predict_proba(dres["tests"]["target"]["logits"])
                metrics = eval_binary(y_tgt, p_tgt)

                zp_t = torch.from_numpy(dres["tests"]["target"]["z_phys"][:2048]).to(DEVICE)
                zo_t = torch.from_numpy(dres["tests"]["target"]["z_obs"][:2048]).to(DEVICE)
                with torch.no_grad():
                    emp_hsic = float(normalized_hsic_loss(zp_t, zo_t).item())

                abl_rows.append({"Benchmark": bench_name, "Seed": seed, "Variant": cfg_name, "Emp_nHSIC": emp_hsic, **metrics})

    pd.DataFrame(abl_rows).to_csv(TAB_DIR / "T5_ablation_and_hsic.csv", index=False)
    print("  Saved T5_ablation_and_hsic.csv")

    # ── Exp 5: Missingness-Shortcut Perturbation Stress Test (on BOTH P19 Emory & eICU) ──
    stress_rows = []
    for bench_label, deep_dit, deep_grud, xgb_b, tgt_key, y_key, x_n_k, m_k, d_k, s_n_k, xr_k, xl_k, sr_k in [
        ("BIDMC_to_Emory", p19_cache.get("p19_DITNet"), p19_cache.get("p19_GRUD"), p19_cache.get("p19_xgb_bundle"),
         "target", "y_tgt", "X_tgt_n", "M_tgt", "D_tgt", "S_tgt_n", "X_raw_tgt", "X_last_tgt", "S_raw_tgt"),
        ("P12_to_eICU", eicu_cache.get("eicu_DITNet"), eicu_cache.get("eicu_GRUD"), eicu_cache.get("eicu_xgb_bundle"),
         "eicu", "y_eicu", "X_eicu_n", "M_eicu", "D_eicu", "S_eicu_n", "X_raw_eicu", "X_last_eicu", "S_raw_eicu"),
    ]:
        if deep_dit is None or deep_grud is None:
            continue
        Xt, Mt, Dt, St = deep_dit[x_n_k], deep_dit[m_k], deep_dit[d_k], deep_dit[s_n_k]
        yt = deep_dit[y_key]
        Xr_t, Xl_t, Sr_t = deep_dit[xr_k], deep_dit[xl_k], deep_dit[sr_k]

        rng = np.random.RandomState(42)
        for p_drop in [0.0, 0.2, 0.4, 0.6, 0.8]:
            if p_drop == 0.0:
                M_pert, D_pert, X_pert = Mt.copy(), Dt.copy(), Xt.copy()
                Xr_pert, Xl_pert = Xr_t.copy(), Xl_t.copy()
            else:
                keep_mask = rng.rand(*Mt[:, :, 7:].shape) >= p_drop
                M_pert = Mt.copy()
                M_pert[:, :, 7:] = Mt[:, :, 7:] * keep_mask.astype(np.uint8)
                X_pert = Xt.copy()
                Xr_pert = Xr_t.copy()
                Xr_pert[:, :, 7:] = np.where(keep_mask, Xr_pert[:, :, 7:], np.nan)
                Xl_pert = Xr_pert.copy()
                D_pert = Dt.copy()
                for i in range(len(M_pert)):
                    for c in range(7, 24):
                        last_s, last_r = 0.0, np.nan
                        for t in range(48):
                            if t > 0:
                                D_pert[i, t, c] = 1.0 if M_pert[i, t - 1, c] == 1 else (D_pert[i, t - 1, c] + 1.0)
                            if M_pert[i, t, c] == 1:
                                last_s, last_r = Xt[i, t, c], Xr_pert[i, t, c]
                            else:
                                X_pert[i, t, c], Xl_pert[i, t, c] = last_s, last_r

            for name, bundle, is_d in [("DITNet", deep_dit, True), ("GRUD", deep_grud, False)]:
                inf_out = _infer_deep(bundle["dres"]["model"], None, is_d, X_pert, M_pert, D_pert, St)
                cal = LRConformalCalibrator()
                cal.fit_calibration(bundle["dres"]["val"]["logits"], bundle["y_val"])
                p = cal.predict_proba(inf_out["logits"])
                stress_rows.append({"Benchmark": bench_label, "Model": name, "p_drop": p_drop, **eval_binary(yt, p)})

            if xgb_b is not None:
                feat_p = build_tabular_summary(Xr_pert, Xl_pert, M_pert, Sr_t, include_missing_rate=True)
                feat_p = xgb_b["imp"].transform(feat_p)
                p_xgb = xgb_b["clf"].predict_proba(feat_p)[:, 1]
                stress_rows.append({"Benchmark": bench_label, "Model": "XGBoost", "p_drop": p_drop, **eval_binary(yt, p_xgb)})

    pd.DataFrame(stress_rows).to_csv(TAB_DIR / "T6_missingness_stress_test.csv", index=False)
    print("  Saved T6_missingness_stress_test.csv")

    # ── Exp 6A: Conformal Risk-Coverage Pareto Frontier ──
    pareto_rows = []
    for bench_name, bundle, tgt_key, y_key in [
        ("PhysioNet2019_BIDMC_to_Emory", p19_cache.get("p19_DITNet"), "target", "y_tgt"),
        ("CrossDB_P12_to_eICU", eicu_cache.get("eicu_DITNet"), "eicu", "y_eicu"),
    ]:
        if bundle is None:
            continue
        dres = bundle["dres"]
        y_val, y_tgt = bundle["y_val"], bundle[y_key]
        logits_val, z_val = dres["val"]["logits"], dres["val"]["z_phys"]
        logits_tgt, z_tgt = dres["tests"][tgt_key]["logits"], dres["tests"][tgt_key]["z_phys"]

        for mode in ["Standard_CP", "LR_Weighted_CP"]:
            for alpha in [0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25]:
                cal = LRConformalCalibrator(alpha=alpha)
                cal.fit_calibration(logits_val, y_val)
                # Strictly target-label-free deployment (pi_target=None)
                cal.fit_conformal_weights(
                    z_val, logits_val, y_val,
                    z_target_unlabeled=(z_tgt if mode == "LR_Weighted_CP" else None),
                    pi_target=None,
                )
                probs, in_0, in_1 = cal.predict_sets(logits_tgt, pi_target=None)
                covered = np.where(y_tgt == 1, in_1, in_0).mean()
                singleton = (in_0.astype(int) + in_1.astype(int)) == 1
                abstain = (in_0 & in_1).mean()
                empty_r = ((~in_0) & (~in_1)).mean()
                sel_err = 1.0 - (np.where(in_1[singleton], 1, 0) == y_tgt[singleton]).mean() if singleton.sum() > 0 else np.nan
                pareto_rows.append({
                    "Benchmark": bench_name, "Method": mode, "Target_Coverage": 1.0 - alpha,
                    "Empirical_Coverage": float(covered), "Singleton_Rate": float(singleton.mean()),
                    "Abstain_Rate": float(abstain), "Empty_Rate": float(empty_r),
                    "Singleton_Error": float(sel_err),
                    "Singleton_Accuracy": float(1.0 - sel_err) if not np.isnan(sel_err) else np.nan,
                    "Test_ECE": compute_ece(y_tgt, probs), "Test_BSS": compute_bss(y_tgt, probs),
                })

    pd.DataFrame(pareto_rows).to_csv(TAB_DIR / "T7_conformal_pareto_frontier.csv", index=False)
    print("  Saved T7_conformal_pareto_frontier.csv")

    # ── Exp 6B: Hyperparameter Phase Sensitivity Grid (P12 -> eICU) ──
    phase_rows = []
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    tr_i, val_i = next(sss.split(p12["X_last"], p12["y"]))
    X_tr_n, S_tr_n, [X_val_n, X_e_n], [S_val_n, S_e_n] = standardize_tensors(
        p12["X_last"][tr_i], p12["M"][tr_i], p12["static"][tr_i],
        [p12["X_last"][val_i], eicu["X_last"]], [p12["M"][val_i], eicu["M"]], [p12["static"][val_i], eicu["static"]],
    )
    env_tr = p12["icu_type"][tr_i] - 1

    for l_dis in [0.0, 0.04, 0.08, 0.16, 0.32]:
        for l_inv in [0.0, 0.05, 0.12, 0.25, 0.50]:
            dres = train_and_predict_deep(
                "DITNet", X_tr_n, p12["M"][tr_i], p12["Delta"][tr_i], S_tr_n, p12["y"][tr_i], env_tr,
                X_val_n, p12["M"][val_i], p12["Delta"][val_i], S_val_n, p12["y"][val_i],
                {"eicu": (X_e_n, eicu["M"], eicu["Delta"], S_e_n)},
                seed=42, epochs=22, lambda_dis=l_dis, lambda_cmmd=l_inv, lambda_vrex=l_inv * 0.67,
            )
            cal = LRConformalCalibrator()
            cal.fit_calibration(dres["val"]["logits"], p12["y"][val_i])
            p_e = cal.predict_proba(dres["tests"]["eicu"]["logits"], pi_target=float(eicu["y"].mean()))
            zp_t = torch.from_numpy(dres["tests"]["eicu"]["z_phys"][:2048]).to(DEVICE)
            zo_t = torch.from_numpy(dres["tests"]["eicu"]["z_obs"][:2048]).to(DEVICE)
            with torch.no_grad():
                nhsic = float(normalized_hsic_loss(zp_t, zo_t).item())
            phase_rows.append({"lambda_dis": l_dis, "lambda_inv": l_inv, "Emp_nHSIC": nhsic, **eval_binary(eicu["y"], p_e)})

    pd.DataFrame(phase_rows).to_csv(TAB_DIR / "T8_hyperparam_phase_grid.csv", index=False)
    print("  Saved T8_hyperparam_phase_grid.csv")

    # ── Exp 6C: Homeostasis-Anchored Organ Perturbation Attribution (HA-Attr) ──
    cf_rows = []
    for bench_name, bundle, k_x, k_m, k_d, k_s, k_y in [
        ("PhysioNet2019_Emory", p19_cache.get("p19_DITNet"), "X_tgt_n", "M_tgt", "D_tgt", "S_tgt_n", "y_tgt"),
        ("eICU_MultiHospital", eicu_cache.get("eicu_DITNet"), "X_eicu_n", "M_eicu", "D_eicu", "S_eicu_n", "y_eicu"),
    ]:
        if bundle is None:
            continue
        model = bundle["dres"]["model"]
        yt_cf = bundle[k_y]
        Xt_cf = torch.from_numpy(bundle[k_x]).to(DEVICE)
        Mt_cf = torch.from_numpy(bundle[k_m].astype(np.float32)).to(DEVICE)
        Dt_cf = torch.from_numpy(bundle[k_d]).to(DEVICE)
        St_cf = torch.from_numpy(bundle[k_s]).to(DEVICE)
        attr = compute_organ_counterfactuals(model, Xt_cf, Mt_cf, Dt_cf, St_cf)
        for organ, deltas in attr.items():
            pos_deltas = deltas[yt_cf == 1]
            neg_deltas = deltas[yt_cf == 0]
            cf_rows.append({
                "Cohort": bench_name, "Organ_System": organ,
                "Mean_Abs_CF_Delta": float(np.abs(deltas).mean()),
                "Cases_Mean_Risk_Reduction": float(pos_deltas.mean()),
                "Controls_Mean_Risk_Delta": float(neg_deltas.mean()),
                "Cases_Abs_CF": float(np.abs(pos_deltas).mean()),
                "Controls_Abs_CF": float(np.abs(neg_deltas).mean()),
            })
    pd.DataFrame(cf_rows).to_csv(TAB_DIR / "T9_organ_counterfactual_attr.csv", index=False)
    print("  Saved T9_organ_counterfactual_attr.csv")

    # ── Exp 6D: Save prediction cache & DeLong tests ──
    cache_save = {}
    if "p19_DITNet" in p19_cache and "p19_GRUD" in p19_cache:
        cache_save["p19_y_tgt"] = p19_cache["p19_DITNet"]["y_tgt"]
        cache_save["p19_dit_prob"] = p19_cache["p19_DITNet"]["p_tgt"]
        cache_save["p19_grud_prob"] = p19_cache["p19_GRUD"]["p_tgt"]
        if "p19_xgb_bundle" in p19_cache:
            lg_x = p19_cache["p19_xgb_bundle"]["test_logits"]["target"]
            cache_save["p19_xgb_prob"] = 1.0 / (1.0 + np.exp(-np.clip(lg_x, -30, 30)))
    if "eicu_DITNet" in eicu_cache and "eicu_GRUD" in eicu_cache:
        cache_save["eicu_y"] = eicu_cache["eicu_DITNet"]["y_eicu"]
        cache_save["eicu_dit_raw"] = eicu_cache["eicu_DITNet"]["p_e_raw"]
        cache_save["eicu_dit_adj"] = eicu_cache["eicu_DITNet"]["p_e_adj"]
        cache_save["eicu_grud_raw"] = eicu_cache["eicu_GRUD"]["p_e_raw"]
        cache_save["eicu_grud_adj"] = eicu_cache["eicu_GRUD"]["p_e_adj"]
        if "eicu_xgb_bundle" in eicu_cache:
            lg_ex = eicu_cache["eicu_xgb_bundle"]["test_logits"]["eicu"]
            cache_save["eicu_xgb_raw"] = 1.0 / (1.0 + np.exp(-np.clip(lg_ex, -30, 30)))
    if cache_save:
        np.savez_compressed(CACHE_DIR / "plot_predictions_cache.npz", **cache_save)
        print("  Saved plot_predictions_cache.npz")

    delong_rows = []
    if "p19_y_tgt" in cache_save:
        y_t, p_dit = cache_save["p19_y_tgt"], cache_save["p19_dit_prob"]
        for k_other, label in [("p19_grud_prob", "GRUD"), ("p19_xgb_prob", "XGBoost")]:
            if k_other in cache_save:
                delong_rows.append({
                    "Benchmark": "BIDMC_to_Emory_h6", "Ref_Model": "DITNet", "Comp_Model": label,
                    "DITNet_AUROC": float(roc_auc_score(y_t, p_dit)),
                    "Comp_AUROC": float(roc_auc_score(y_t, cache_save[k_other])),
                    "DeLong_P": delong_p_value(y_t, p_dit, cache_save[k_other]),
                })
    if "eicu_y" in cache_save:
        y_e, p_dit = cache_save["eicu_y"], cache_save["eicu_dit_raw"]
        for k_other, label in [("eicu_grud_raw", "GRUD"), ("eicu_xgb_raw", "XGBoost")]:
            if k_other in cache_save:
                delong_rows.append({
                    "Benchmark": "PhysioNet2012_to_eICU", "Ref_Model": "DITNet", "Comp_Model": label,
                    "DITNet_AUROC": float(roc_auc_score(y_e, p_dit)),
                    "Comp_AUROC": float(roc_auc_score(y_e, cache_save[k_other])),
                    "DeLong_P": delong_p_value(y_e, p_dit, cache_save[k_other]),
                })
    if delong_rows:
        pd.DataFrame(delong_rows).to_csv(TAB_DIR / "T10_delong_tests.csv", index=False)
        print("  Saved T10_delong_tests.csv")


if __name__ == "__main__":
    print("=" * 72)
    print(f" AIIM EXPERIMENTAL SUITE | DEVICE={DEVICE}")
    print("=" * 72)
    df1, df1_hor, p19_cache = run_exp1_physionet2019()
    df2, df3, eicu_cache = run_exp2_and_exp3_mortality()
    run_ablations_stress_and_mechanisms(p19_cache, eicu_cache)
    print("\n✅ ALL AIIM EXPERIMENTS COMPLETED SUCCESSFULLY!")
