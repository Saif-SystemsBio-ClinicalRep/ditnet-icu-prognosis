#!/usr/bin/env python3
"""
models.py
=========
PyTorch implementations of:
  1. DIT-Net (Proposed): Disentangled Invariant Temporal Network
     - Continuous-Time Exponential-Decay Physiological Encoder E_phys
       (1-layer Causal GRU + Attention Pool fused with strictly observed-only
       multi-scale physiological summary statistics: mean, std, max, min, last, trend)
     - Observation-Practice Cadence Encoder E_obs(M, log(1+Delta), obs_rate)
     - PracticeDrop stochastic residual training (decouples practice shortcuts)
     - Normalized RBF-HSIC + Cross-Covariance Orthogonality Disentanglement
     - Fast Vectorized Class-Conditional MMD (C-MMD) + V-REx Invariance
  2. Competitive AI Literature Baselines:
     - GRU-D (Che et al., Sci Rep 2018): Decay + concatenated mask & delta
     - TCN (Temporal Convolutional Network with dilated causal convolutions)
     - TimeTransformer (Sinusoidal time encoding + Causal Multi-Head Attention)
     - Domain-Generalization variants on GRU-D: ERM, DANN (GRL), IRM, V-REx
  3. Post-Hoc Uncertainty & Shift Adaptation:
     - Platt + Bayesian Prior-Odds Recalibration
     - Density-Ratio Weighted Split Conformal Predictor (LR-CP)
  4. Homeostasis-Anchored Organ Perturbation Attribution (HA-Attr)
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression


# ─── KERNEL & DISENTANGLEMENT LOSSES ────────────────────────────────────────────

def _pairwise_sq_dists(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    xx = (X ** 2).sum(dim=1, keepdim=True)
    yy = (Y ** 2).sum(dim=1, keepdim=True).t()
    return torch.clamp(xx + yy - 2.0 * (X @ Y.t()), min=0.0)


def _rbf_kernel(X: torch.Tensor, Y: Optional[torch.Tensor] = None, sigma: Optional[float] = None) -> torch.Tensor:
    if Y is None:
        Y = X
    dists = _pairwise_sq_dists(X, Y)
    if sigma is None:
        with torch.no_grad():
            pos = dists[dists > 0]
            med = torch.median(pos) if len(pos) > 0 else torch.tensor(1.0, device=X.device)
            gamma = 1.0 / (2.0 * torch.clamp(med, min=1e-4))
    else:
        gamma = 1.0 / (2.0 * (sigma ** 2) + 1e-8)
    return torch.exp(-gamma * dists)


def normalized_hsic_loss(z_phys: torch.Tensor, z_obs: torch.Tensor) -> torch.Tensor:
    """Normalized Hilbert-Schmidt Independence Criterion (nHSIC) in [0, 1]."""
    B = z_phys.size(0)
    if B < 8:
        return torch.tensor(0.0, device=z_phys.device)

    Kp = _rbf_kernel(z_phys)
    Ko = _rbf_kernel(z_obs)

    Kp_c = Kp - Kp.mean(dim=1, keepdim=True) - Kp.mean(dim=0, keepdim=True) + Kp.mean()
    Ko_c = Ko - Ko.mean(dim=1, keepdim=True) - Ko.mean(dim=0, keepdim=True) + Ko.mean()

    hsic_po = (Kp_c * Ko_c).sum()
    hsic_pp = (Kp_c * Kp_c).sum()
    hsic_oo = (Ko_c * Ko_c).sum()
    return hsic_po / torch.sqrt(torch.clamp(hsic_pp * hsic_oo, min=1e-8))


def orthogonality_loss(z_phys: torch.Tensor, z_obs: torch.Tensor) -> torch.Tensor:
    """Frobenius cross-covariance orthogonality penalty between standardized embeddings."""
    if z_phys.size(0) < 4:
        return torch.tensor(0.0, device=z_phys.device)
    zp = (z_phys - z_phys.mean(dim=0, keepdim=True)) / (z_phys.std(dim=0, keepdim=True) + 1e-6)
    zo = (z_obs - z_obs.mean(dim=0, keepdim=True)) / (z_obs.std(dim=0, keepdim=True) + 1e-6)
    cov = (zp.t() @ zo) / float(z_phys.size(0))
    return (cov ** 2).mean()


def conditional_mmd_loss(
    z_phys: torch.Tensor,
    y: torch.Tensor,
    env: torch.Tensor,
    sigmas: Tuple[float, ...] = (0.5, 1.0, 2.0, 5.0),
) -> torch.Tensor:
    """
    Fast vectorized Class-Conditional Multi-Kernel MMD (C-MMD):
    Single pairwise distance computation per batch, sliced across (y, env) strata.
    """
    envs = torch.unique(env)
    if len(envs) < 2:
        return torch.tensor(0.0, device=z_phys.device)

    d2 = _pairwise_sq_dists(z_phys, z_phys)
    K_all = sum(torch.exp(-d2 / (2.0 * s * s)) for s in sigmas) / float(len(sigmas))

    total_mmd = torch.tensor(0.0, device=z_phys.device)
    count = 0

    for cls in (0, 1):
        cls_mask = y == cls
        if cls_mask.sum() < 4:
            continue
        for i in range(len(envs)):
            mi = cls_mask & (env == envs[i])
            if mi.sum() < 2:
                continue
            for j in range(i + 1, len(envs)):
                mj = cls_mask & (env == envs[j])
                if mj.sum() < 2:
                    continue
                Kii = K_all[mi][:, mi].mean()
                Kjj = K_all[mj][:, mj].mean()
                Kij = K_all[mi][:, mj].mean()
                total_mmd = total_mmd + torch.clamp(Kii + Kjj - 2.0 * Kij, min=0.0)
                count += 1

    return total_mmd / max(count, 1)


class GradientReversalFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.alpha * grad_output, None


def grad_reverse(x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    return GradientReversalFn.apply(x, alpha)


# ─── HELPER: CAUSAL MULTI-SCALE PHYSIOLOGICAL SUMMARY (ZERO MISSINGNESS COUNTS) ─

def compute_phys_summary(x_norm: np.ndarray, m: np.ndarray) -> np.ndarray:
    """
    Computes strictly observed-only physiological summaries [mean, std, max, min, last, trend]
    without any missingness-count or ordering-frequency shortcuts.
    """
    m_f = m.astype(np.float32)
    cnt = m_f.sum(axis=1)
    obs_any = (cnt > 0).astype(np.float32)

    mean_v = (x_norm * m_f).sum(axis=1) / np.maximum(cnt, 1.0)
    sq_diff = ((x_norm - mean_v[:, None, :]) ** 2) * m_f
    std_v = np.sqrt(sq_diff.sum(axis=1) / np.maximum(cnt, 1.0))

    max_v = np.where(obs_any > 0, np.where(m_f > 0, x_norm, -1e4).max(axis=1), 0.0)
    min_v = np.where(obs_any > 0, np.where(m_f > 0, x_norm, 1e4).min(axis=1), 0.0)

    h = x_norm.shape[1] // 2
    m1, m2 = m_f[:, :h], m_f[:, h:]
    v1 = (x_norm[:, :h] * m1).sum(axis=1) / np.maximum(m1.sum(axis=1), 1.0)
    v2 = (x_norm[:, h:] * m2).sum(axis=1) / np.maximum(m2.sum(axis=1), 1.0)
    trend_v = np.where((m1.sum(axis=1) > 0) & (m2.sum(axis=1) > 0), v2 - v1, 0.0)
    last_v = x_norm[:, -1, :]

    return np.hstack([mean_v, std_v, max_v, min_v, last_v, trend_v]).astype(np.float32)


# ─── ATTENTION POOLING ──────────────────────────────────────────────────────────

class TemporalAttentionPool(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        scores = self.attn(h).squeeze(-1)
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)
        pooled = (h * weights).sum(dim=1)
        last = h[:, -1, :]
        return 0.5 * pooled + 0.5 * last


# ─── 1. PROPOSED MODEL: DIT-NET ─────────────────────────────────────────────────

class DITNet(nn.Module):
    """
    Disentangled Invariant Temporal Network (DIT-Net).

    Decomposes irregular multivariate EHR trajectories into:
      1) Continuous-time decay-smoothed physiological state + multi-scale observed
         trajectory summary -> z_phys (completely free of missingness-count shortcuts)
      2) Clinician observation-practice cadence -> z_obs(M, log(1+Delta), obs_rate)
    Trained with PracticeDrop stochastic shortcut decoupling, nHSIC + Orthogonality,
    and Class-Conditional MMD + V-REx invariance.
    """

    def __init__(
        self,
        c_dim: int = 24,
        static_dim: int = 2,
        d_phys: int = 64,
        d_obs: int = 32,
        n_envs: int = 4,
        dropout: float = 0.30,
    ):
        super().__init__()
        self.c_dim = c_dim
        self.d_phys = d_phys
        self.d_obs = d_obs

        self.decay_w = nn.Parameter(torch.ones(c_dim) * 0.5)
        self.decay_b = nn.Parameter(torch.zeros(c_dim))

        # Stream 1A: Temporal Decay GRU-Attention on physiology
        self.phys_proj = nn.Sequential(
            nn.Linear(c_dim, d_phys),
            nn.LayerNorm(d_phys),
            nn.GELU(),
        )
        self.phys_gru = nn.GRU(d_phys, d_phys, num_layers=1, batch_first=True)
        self.phys_pool = TemporalAttentionPool(d_phys)

        # Stream 1B: Observed-only multi-scale physiological summary branch
        self.summ_net = nn.Sequential(
            nn.Linear(6 * c_dim + static_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, d_phys),
            nn.LayerNorm(d_phys),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.fuse_phys = nn.Sequential(
            nn.Linear(2 * d_phys, d_phys),
            nn.LayerNorm(d_phys),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Flag allowing clean ablation without u_phys summary branch
        self.disable_u_phys = False

        # Stream 2: Observation-practice encoder E_obs(M, log(1+Delta), obs_rate)
        self.obs_gru = nn.GRU(2 * c_dim, d_obs, num_layers=1, batch_first=True)
        self.obs_pool = TemporalAttentionPool(d_obs)
        self.obs_proj = nn.Sequential(
            nn.Linear(d_obs + c_dim, d_obs),
            nn.LayerNorm(d_obs),
            nn.GELU(),
        )

        # Invariant predictor g_theta(z_phys)
        self.classifier = nn.Sequential(
            nn.Linear(d_phys, d_phys // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_phys // 2, 1),
        )
        # PracticeDrop residual head (active stochastically during training only)
        self.obs_res_head = nn.Linear(d_obs, 1)
        self.obs_env_head = nn.Linear(d_obs, max(n_envs, 2))

    def encode_phys_input(self, x_last: torch.Tensor, m: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        delta_log = torch.log1p(torch.clamp(delta, min=0.0))
        rate = F.relu(self.decay_w.view(1, 1, -1) * delta_log + self.decay_b.view(1, 1, -1))
        gamma = torch.exp(-rate)
        return m * x_last + (1.0 - m) * (gamma * x_last)

    def forward(
        self,
        x_last: torch.Tensor,
        m: torch.Tensor,
        delta: torch.Tensor,
        static: torch.Tensor,
        phys_summ: Optional[torch.Tensor] = None,
        practice_drop_p: float = 0.5,
    ) -> Dict[str, torch.Tensor]:
        if phys_summ is None:
            # Differentiable fallback (used during counterfactual interventions on x_last)
            m_f = m
            cnt = torch.clamp(m_f.sum(dim=1), min=1.0)
            obs_any = (m_f.sum(dim=1) > 0).float()
            mean_v = (x_last * m_f).sum(dim=1) / cnt
            sq_diff = ((x_last - mean_v.unsqueeze(1)) ** 2) * m_f
            std_v = torch.sqrt(sq_diff.sum(dim=1) / cnt)
            max_v = obs_any * torch.where(m_f > 0, x_last, torch.full_like(x_last, -1e4)).max(dim=1).values
            min_v = obs_any * torch.where(m_f > 0, x_last, torch.full_like(x_last, 1e4)).min(dim=1).values
            h = x_last.size(1) // 2
            m1, m2 = m_f[:, :h], m_f[:, h:]
            v1 = (x_last[:, :h] * m1).sum(dim=1) / torch.clamp(m1.sum(dim=1), min=1.0)
            v2 = (x_last[:, h:] * m2).sum(dim=1) / torch.clamp(m2.sum(dim=1), min=1.0)
            trend_v = torch.where((m1.sum(dim=1) > 0) & (m2.sum(dim=1) > 0), v2 - v1, torch.zeros_like(v1))
            last_v = x_last[:, -1, :]
            phys_summ = torch.cat([mean_v, std_v, max_v, min_v, last_v, trend_v], dim=-1)

        x_decayed = self.encode_phys_input(x_last, m, delta)
        h_seq, _ = self.phys_gru(self.phys_proj(x_decayed))
        h_temp = self.phys_pool(h_seq)
        if getattr(self, "disable_u_phys", False):
            phys_summ_eff = torch.zeros_like(phys_summ)
        else:
            phys_summ_eff = phys_summ
        h_summ = self.summ_net(torch.cat([phys_summ_eff, static], dim=-1))
        z_phys = self.fuse_phys(torch.cat([h_temp, h_summ], dim=-1))

        delta_log = torch.log1p(torch.clamp(delta, min=0.0)) / 4.0
        obs_in = torch.cat([m, delta_log], dim=-1)
        o_seq, _ = self.obs_gru(obs_in)
        z_obs = self.obs_proj(torch.cat([self.obs_pool(o_seq), m.mean(dim=1)], dim=-1))

        logits_inv = self.classifier(z_phys).squeeze(-1)
        if self.training and practice_drop_p > 0.0:
            keep = (torch.rand(logits_inv.size(0), device=logits_inv.device) >= practice_drop_p).float()
            logits_train = logits_inv + keep * self.obs_res_head(z_obs).squeeze(-1)
        else:
            logits_train = logits_inv

        return {
            "logits": logits_inv,
            "logits_train": logits_train,
            "z_phys": z_phys,
            "z_obs": z_obs,
            "env_logits_obs": self.obs_env_head(z_obs),
        }


# ─── 2. BASELINE: GRU-D (Che et al., Sci Rep 2018) ──────────────────────────────

class GRUD(nn.Module):
    def __init__(self, c_dim: int = 24, static_dim: int = 2, hidden_dim: int = 64, n_envs: int = 4, dropout: float = 0.25, use_phys_summ: bool = False):
        super().__init__()
        self.use_phys_summ = use_phys_summ
        self.decay_w = nn.Parameter(torch.ones(c_dim) * 0.5)
        self.decay_b = nn.Parameter(torch.zeros(c_dim))
        self.proj = nn.Sequential(nn.Linear(3 * c_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=2, batch_first=True, dropout=dropout)
        self.pool = TemporalAttentionPool(hidden_dim)
        if use_phys_summ:
            self.summ_net = nn.Sequential(
                nn.Linear(6 * c_dim + static_dim, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(128, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.repr_proj = nn.Sequential(
                nn.Linear(2 * hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout)
            )
        else:
            self.static_proj = nn.Sequential(nn.Linear(static_dim, 16), nn.GELU())
            self.repr_proj = nn.Sequential(
                nn.Linear(hidden_dim + 16, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout)
            )
        self.head = nn.Linear(hidden_dim, 1)
        self.domain_head = nn.Linear(hidden_dim, max(n_envs, 2))

    def forward(self, x_last: torch.Tensor, m: torch.Tensor, delta: torch.Tensor, static: torch.Tensor, grl_alpha: float = 0.5, phys_summ: Optional[torch.Tensor] = None):
        delta_log = torch.log1p(torch.clamp(delta, min=0.0))
        gamma = torch.exp(-F.relu(self.decay_w.view(1, 1, -1) * delta_log + self.decay_b.view(1, 1, -1)))
        x_dec = m * x_last + (1.0 - m) * (gamma * x_last)
        inp = torch.cat([x_dec, m, delta_log / 4.0], dim=-1)
        h_seq, _ = self.gru(self.proj(inp))
        h_pool = self.pool(h_seq)
        if self.use_phys_summ and phys_summ is not None:
            h_summ = self.summ_net(torch.cat([phys_summ, static], dim=-1))
            z = self.repr_proj(torch.cat([h_pool, h_summ], dim=-1))
        else:
            z = self.repr_proj(torch.cat([h_pool, self.static_proj(static)], dim=-1))
        logits = self.head(z).squeeze(-1)
        dom_logits = self.domain_head(grad_reverse(z, grl_alpha))
        return {"logits": logits, "z_phys": z, "env_logits_phys_adv": dom_logits}


# ─── 3. BASELINE: DILATED CAUSAL TCN ────────────────────────────────────────────

class CausalConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.2):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation, padding=self.pad)
        self.norm1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, dilation=dilation, padding=self.pad)
        self.norm2 = nn.BatchNorm1d(out_ch)
        self.drop = nn.Dropout(dropout)
        self.res = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.size(-1)
        out = F.gelu(self.norm1(self.conv1(x)[:, :, :T]))
        out = self.drop(out)
        out = F.gelu(self.norm2(self.conv2(out)[:, :, :T]))
        out = self.drop(out)
        return out + self.res(x)


class TCNModel(nn.Module):
    def __init__(self, c_dim: int = 24, static_dim: int = 2, hidden_dim: int = 64, dropout: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            CausalConvBlock(2 * c_dim, hidden_dim, kernel_size=3, dilation=1, dropout=dropout),
            CausalConvBlock(hidden_dim, hidden_dim, kernel_size=3, dilation=2, dropout=dropout),
            CausalConvBlock(hidden_dim, hidden_dim, kernel_size=3, dilation=4, dropout=dropout),
        )
        self.pool = TemporalAttentionPool(hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + static_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x_last: torch.Tensor, m: torch.Tensor, delta: torch.Tensor, static: torch.Tensor):
        inp = torch.cat([x_last, m], dim=-1).transpose(1, 2)
        h = self.net(inp).transpose(1, 2)
        z = self.pool(h)
        logits = self.head(torch.cat([z, static], dim=-1)).squeeze(-1)
        return {"logits": logits, "z_phys": z}


# ─── 4. BASELINE: TIME-AWARE CAUSAL TRANSFORMER ─────────────────────────────────

class TimeTransformer(nn.Module):
    def __init__(self, c_dim: int = 24, static_dim: int = 2, d_model: int = 64, nhead: int = 4, t_max: int = 48, dropout: float = 0.25, use_phys_summ: bool = False):
        super().__init__()
        self.use_phys_summ = use_phys_summ
        self.proj = nn.Linear(3 * c_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, t_max, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.pool = TemporalAttentionPool(d_model)
        if use_phys_summ:
            self.summ_net = nn.Sequential(
                nn.Linear(6 * c_dim + static_dim, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(128, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.head = nn.Sequential(
                nn.Linear(2 * d_model, d_model // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model // 2, 1),
            )
        else:
            self.head = nn.Sequential(
                nn.Linear(d_model + static_dim, d_model // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model // 2, 1),
            )

    def forward(self, x_last: torch.Tensor, m: torch.Tensor, delta: torch.Tensor, static: torch.Tensor, phys_summ: Optional[torch.Tensor] = None):
        T = x_last.size(1)
        inp = torch.cat([x_last, m, torch.log1p(torch.clamp(delta, min=0.0)) / 4.0], dim=-1)
        h = self.proj(inp) + self.pos_emb[:, :T, :]
        causal_mask = torch.triu(torch.ones(T, T, device=h.device, dtype=torch.bool), diagonal=1)
        h = self.encoder(h, mask=causal_mask)
        z = self.pool(h)
        if self.use_phys_summ and phys_summ is not None:
            h_summ = self.summ_net(torch.cat([phys_summ, static], dim=-1))
            logits = self.head(torch.cat([z, h_summ], dim=-1)).squeeze(-1)
            return {"logits": logits, "z_phys": z}
        logits = self.head(torch.cat([z, static], dim=-1)).squeeze(-1)
        return {"logits": logits, "z_phys": z}


# ─── 5. PLATT + PRIOR-SHIFT + LIKELIHOOD-RATIO WEIGHTED CONFORMAL (LR-CP) ───────

class LRConformalCalibrator:
    """
    Combines:
      1) 2-parameter Platt Logistic Calibration on held-out source validation logits
      2) Bayesian prior-odds shift adjustment when target prevalence pi_t is known
      3) Covariate-shift density-ratio weighted split conformal prediction (Tibshirani et al.)
    """

    def __init__(self, alpha: float = 0.10):
        self.alpha = alpha
        self.platt = LogisticRegression(C=1e4, max_iter=1000)
        self.pi_source = 0.5
        self.q_hat = 0.5
        self.domain_clf: Optional[LogisticRegression] = None

    def fit_calibration(self, logits_cal: np.ndarray, y_cal: np.ndarray) -> None:
        self.pi_source = float(np.clip(y_cal.mean(), 1e-4, 1 - 1e-4))
        self.platt.fit(np.clip(logits_cal, -30, 30).reshape(-1, 1), y_cal)

    def predict_proba(self, logits: np.ndarray, pi_target: Optional[float] = None) -> np.ndarray:
        p = np.clip(self.platt.predict_proba(np.clip(logits, -30, 30).reshape(-1, 1))[:, 1], 1e-6, 1 - 1e-6)
        if pi_target is not None:
            pi_t = float(np.clip(pi_target, 1e-4, 1 - 1e-4))
            logit_p = np.log(p / (1.0 - p))
            logit_adj = logit_p + math.log((pi_t / (1.0 - pi_t)) / (self.pi_source / (1.0 - self.pi_source)))
            p = 1.0 / (1.0 + np.exp(-np.clip(logit_adj, -30, 30)))
        return p

    def fit_conformal_weights(
        self,
        z_cal: np.ndarray,
        logits_cal: np.ndarray,
        y_cal: np.ndarray,
        z_target_unlabeled: Optional[np.ndarray] = None,
        pi_target: Optional[float] = None,
    ) -> None:
        probs_cal = self.predict_proba(logits_cal, pi_target=pi_target)
        scores = np.where(y_cal == 1, 1.0 - probs_cal, probs_cal)

        if z_target_unlabeled is not None and len(z_target_unlabeled) >= 20:
            X_dom = np.vstack([z_cal, z_target_unlabeled])
            y_dom = np.concatenate([np.zeros(len(z_cal)), np.ones(len(z_target_unlabeled))])
            clf = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced", random_state=42)
            clf.fit(X_dom, y_dom)
            self.domain_clf = clf
            p_tgt = np.clip(clf.predict_proba(z_cal)[:, 1], 0.05, 0.95)
            w = np.clip(p_tgt / (1.0 - p_tgt), 0.2, 5.0)
        else:
            w = np.ones_like(scores)

        w_norm = w / (w.sum() + w.max())
        order = np.argsort(scores)
        sorted_scores = scores[order]
        cum_w = np.cumsum(w_norm[order])
        idx = min(int(np.searchsorted(cum_w, 1.0 - self.alpha, side="left")), len(sorted_scores) - 1)
        self.q_hat = float(sorted_scores[idx])

    def predict_sets(
        self,
        logits_test: np.ndarray,
        pi_target: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        probs = self.predict_proba(logits_test, pi_target=pi_target)
        in_1 = (1.0 - probs) <= self.q_hat
        in_0 = probs <= self.q_hat
        return probs, in_0, in_1


# ─── 6. HOMEOSTASIS-ANCHORED ORGAN PERTURBATION ATTRIBUTION (HA-Attr) ──────────

ORGAN_GROUPS: Dict[str, List[int]] = {
    "Cardiovascular (HR, SBP, MAP, DBP)": [0, 3, 4, 5],
    "Respiratory (O2Sat, Resp, FiO2, pH, PaCO2)": [1, 6, 7, 8, 9],
    "Metabolic/Perfusion (Lactate, Glucose, HCO3)": [10, 15, 16],
    "Renal/Electrolyte (BUN, Creatinine, Mg, K)": [12, 14, 17, 18],
    "Hepatic/Heme/Cardiac Labs (AST, ALP, Bili, Hct, WBC, Plt, TropI)": [11, 13, 19, 20, 21, 22, 23],
    "Thermoregulatory (Temp)": [2],
}

# Clinically anchored physiological homeostasis baselines in raw units (aligned with CHANNELS order)
HEALTHY_NORM_RAW = np.array([
    75.0,   # HR (bpm)
    98.0,   # O2Sat (%)
    36.8,   # Temp (C)
    118.0,  # SBP (mmHg)
    82.0,   # MAP (mmHg)
    74.0,   # DBP (mmHg)
    16.0,   # Resp (breaths/min)
    0.21,   # FiO2 (room air)
    7.40,   # pH
    40.0,   # PaCO2 (mmHg)
    24.0,   # HCO3 (mEq/L)
    22.0,   # AST (U/L)
    14.0,   # BUN (mg/dL)
    70.0,   # ALP (U/L)
    0.9,    # Creatinine (mg/dL)
    95.0,   # Glucose (mg/dL)
    1.0,    # Lactate (mmol/L)
    2.0,    # Magnesium (mg/dL)
    4.1,    # Potassium (mEq/L)
    0.6,    # Bilirubin (mg/dL)
    41.0,   # Hct (%)
    7.5,    # WBC (10^3/uL)
    240.0,  # Platelets (10^3/uL)
    0.01,   # TroponinI (ng/mL)
], dtype=np.float32)


@torch.no_grad()
def compute_organ_counterfactuals(
    model: DITNet,
    x_last: torch.Tensor,
    m: torch.Tensor,
    delta: torch.Tensor,
    static: torch.Tensor,
    healthy_std: Optional[torch.Tensor] = None,
) -> Dict[str, np.ndarray]:
    """
    Evaluates Homeostasis-Anchored Organ Perturbation Attribution (HA-Attr):
    Hold observation practice (m, delta) fixed and replace post-first-observation entries
    in organ group G_k with clinically anchored homeostasis norms x_healthy(G_k),
    measuring marginal risk sensitivity Delta R_k = P(Y=1 | obs) - P(Y=1 | Perturb(X_group = baseline)).
    """
    model.eval()
    base_prob = torch.sigmoid(model(x_last, m, delta, static, phys_summ=None)["logits"]).cpu().numpy()
    ever_obs = (torch.cumsum(m, dim=1) > 0)

    if healthy_std is None:
        base_vals = torch.zeros(x_last.size(-1), device=x_last.device, dtype=x_last.dtype)
    else:
        base_vals = healthy_std.to(device=x_last.device, dtype=x_last.dtype)

    attr: Dict[str, np.ndarray] = {}
    for gname, ch_idxs in ORGAN_GROUPS.items():
        x_cf = x_last.clone()
        target_tensor = base_vals[ch_idxs].view(1, 1, -1).expand(x_cf.size(0), x_cf.size(1), -1)
        x_cf[:, :, ch_idxs] = torch.where(ever_obs[:, :, ch_idxs], target_tensor, x_cf[:, :, ch_idxs])
        cf_prob = torch.sigmoid(model(x_cf, m, delta, static, phys_summ=None)["logits"]).cpu().numpy()
        attr[gname] = base_prob - cf_prob
    return attr
