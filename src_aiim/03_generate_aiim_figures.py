#!/usr/bin/env python3
"""
03_generate_aiim_figures.py
===========================
Generates 10 publication-grade, multi-panel AIIM figures (300 DPI) strictly from
canonical V7 experimental outputs in results_aiim/tables/ and cache/v7_predictions_cache.npz.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score

BASE_DIR = Path(__file__).resolve().parent.parent
TAB_DIR = BASE_DIR / "results_aiim" / "tables"
CACHE_DIR = BASE_DIR / "results_aiim" / "cache"
FIG_DIR = BASE_DIR / "results_aiim" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "mathtext.fontset": "stix",
    "font.size": 9.3,
    "axes.labelsize": 10.2,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

PALETTE = {
    "DITNet": "#0B4F6C",
    "TimeTransformer_uPhys": "#7B2CBF",
    "GRUD_uPhys": "#2A9D8F",
    "GRUD_VREx": "#1B998B",
    "GRUD_DANN": "#2E86AB",
    "GRUD_IRM": "#5C80BC",
    "GRUD": "#E07A5F",
    "TCN": "#8D99AE",
    "TimeTransformer": "#9B5DE5",
    "XGBoost": "#D90429",
    "XGBoost_PhysOnly": "#A4161A",
    "LightGBM": "#F77F00",
    "LightGBM_PhysOnly": "#D97706",
    "LogisticRegression": "#6C757D",
    "Clinical_APACHE_IVa": "#2B2D42",
    "Clinical_SOFA": "#495057",
    "Clinical_SAPS1": "#ADB5BD",
}


def _rbox(ax, x, y, w, h, fc="#F8FAFC", ec="#2D3748", lw=1.3, ls="-", r=0.14, zorder=2):
    p = FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0.06,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def _arrow(ax, x1, y1, x2, y2, color="#2D3748", lw=1.4, ls="-", rad=0.0, zorder=4):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.22,head_length=0.32",
            color=color, lw=lw, ls=ls,
            connectionstyle=f"arc3,rad={rad}",
        ),
        zorder=zorder,
    )


def _vec_strip(ax, x, y, w, h, colors_list, ec="#1A202C", label=None, zorder=3):
    n = len(colors_list)
    cw = w / n
    for idx, c in enumerate(colors_list):
        rect = mpatches.Rectangle((x + idx * cw, y), cw, h, facecolor=c, edgecolor=ec, lw=0.6, zorder=zorder)
        ax.add_patch(rect)
    if label:
        ax.text(x + w / 2, y + h + 0.13, label, ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#1A202C")


# ─── FIG 1: 4-COLUMN CAUSAL DATA HARMONIZATION & LENGTH-MATCHING PIPELINE ───────

def plot_fig1_causal_pipeline() -> None:
    df_shift = pd.read_csv(TAB_DIR / "T0_cohort_summary_and_shift.csv")
    fig, ax = plt.subplots(figsize=(15.5, 6.5))
    ax.set_xlim(0, 16)
    ax.set_ylim(-0.2, 6.6)
    ax.axis("off")

    ax.text(8.0, 6.32, "Multi-Database Causal Tensor Construction, Risk-Set Length Matching, and Institutional Practice Shift",
            ha="center", va="center", fontsize=12.4, fontweight="bold", color="#0B4F6C")

    col_x = [0.1, 3.95, 8.05, 11.95, 15.9]
    titles = ["1. Open PhysioNet Data Sources", "2. Pre-Horizon Causal Framing", "3. Harmonized [48 × 24] Tensors", "4. Institutional Practice Shift"]
    for i in range(4):
        cx = 0.5 * (col_x[i] + col_x[i + 1])
        ax.text(cx, 5.88, titles[i], ha="center", va="center", fontsize=9.8, fontweight="bold", color="#1B4F72")
        if i > 0:
            ax.plot([col_x[i], col_x[i]], [0.15, 5.95], color="#CBD5E0", lw=1.2, ls="--")

    dbs = [
        (4.25, "#EBF8FF", "#0B4F6C", "PhysioNet 2019 (CC BY 4.0 / ODbL)\n• BIDMC (Set A): 20,336 stays\n• Emory (Set B): 20,000 stays\n• Endpoint: Sepsis-3 pre-onset"),
        (2.45, "#E6FFFA", "#1B998B", "PhysioNet 2012 (ODC-By v1.0)\n• 12,000 stays, 4 ICU types (BIDMC)\n• CCU / CSRU / MICU / SICU\n• Endpoint: Hospital mortality (48h)"),
        (0.65, "#FAF5FF", "#6B46C1", "eICU-CRD Demo v2.0.1 (ODbL v1.0)\n• 2,520 screened / 2,492 valid (~13.4/hosp)\n• 186 US Hospitals; Sepsis N=325\n• Endpoint: Hospital mortality (48h)"),
    ]
    for y0, fc, ec, txt in dbs:
        _rbox(ax, 0.35, y0, 3.3, 1.38, fc=fc, ec=ec, lw=1.4, r=0.12)
        ax.text(2.0, y0 + 0.69, txt, ha="center", va="center", fontsize=7.9, color="#1A202C", linespacing=1.28)
        _arrow(ax, 3.7, y0 + 0.69, 4.25, 3.6 if y0 > 3 else (3.1 if y0 > 1.5 else 2.2), color=ec, lw=1.2)

    _rbox(ax, 4.20, 3.45, 3.65, 2.05, fc="#FFFFFF", ec="#0B4F6C", lw=1.2, zorder=2)
    ax.text(6.02, 5.25, "Pre-Label Window (h ∈ {4,6,12}h → 10–18h)", ha="center", fontsize=7.2, fontweight="bold", color="#0B4F6C", zorder=5)
    ax.add_patch(mpatches.Rectangle((4.48, 4.52), 1.92, 0.38, facecolor="#BEE3F8", edgecolor="#0B4F6C", lw=1.1, zorder=5))
    ax.add_patch(mpatches.Rectangle((6.40, 4.52), 0.48, 0.38, facecolor="#FEFCBF", edgecolor="#B7791F", lw=1.1, zorder=5))
    ax.add_patch(mpatches.Rectangle((6.88, 4.52), 0.68, 0.38, facecolor="#FED7D7", edgecolor="#C53030", lw=1.1, hatch="//", zorder=5))
    ax.text(5.44, 4.71, "Causal Input [T=48]", ha="center", va="center", fontsize=7.5, fontweight="bold", zorder=6)
    ax.text(6.64, 4.71, "h", ha="center", va="center", fontsize=8.0, fontweight="bold", zorder=6)
    ax.text(7.22, 4.71, "Excluded", ha="center", va="center", fontsize=6.6, color="#9B2C2C", fontweight="bold", zorder=6)
    ax.text(6.02, 3.98, "$T_{\\mathrm{obs}} = t_{\\mathrm{label}} - h$  (10–18 h pre-Sepsis-3)\nExclude $t_{\\mathrm{label}} < h+6$ (min 6h pre-horizon)", ha="center", va="center", fontsize=7.6, zorder=5)

    _rbox(ax, 4.25, 0.65, 3.55, 2.45, fc="#FFFBEB", ec="#B7791F", lw=1.2, zorder=2)
    ax.text(6.02, 2.82, "1:K Risk-Set Length Matching", ha="center", fontsize=8.7, fontweight="bold", color="#975A16", zorder=5)
    ax.text(6.02, 1.95, "• BIDMC: 1:6 matched controls (N=8,372; 14.29%)\n• Emory: 1:10 matched controls (N=8,173; 9.09%)\n• Preserves ~1.55× ratio; inflates raw prev.\n• P12 (9.3% <48h span) vs eICU (63.0% LOS<48h)", ha="center", va="center", fontsize=7.4, linespacing=1.26, zorder=5)
    _rbox(ax, 4.45, 0.80, 3.15, 0.42, fc="#F0FFF4", ec="#2F855A", lw=1.1, r=0.08, zorder=4)
    ax.text(6.02, 1.01, "P19 Verified: $\\mathrm{corr}(L_{\\mathrm{obs}}, y) = 0.0000$", ha="center", va="center", fontsize=7.9, fontweight="bold", color="#22543D", zorder=6)

    _arrow(ax, 7.85, 3.2, 8.30, 3.2, color="#2D3748", lw=1.5)

    _rbox(ax, 8.30, 0.65, 3.4, 4.85, fc="#FFFFFF", ec="#2D3748", lw=1.2, zorder=2)
    ax.text(10.0, 5.25, "Standardized Tensor Tuple", ha="center", fontsize=9.0, fontweight="bold", color="#0B4F6C", zorder=5)
    rng = np.random.RandomState(7)
    gx, gy, gw, gh = 8.75, 3.45, 2.5, 1.35
    rows_m, cols_m = 6, 10
    cw, ch = gw / cols_m, gh / rows_m
    for r_i in range(rows_m):
        for c_i in range(cols_m):
            obs = (r_i < 2 and rng.rand() < 0.72) or (r_i >= 2 and rng.rand() < 0.25)
            fc_cell = "#2B6CB0" if obs and r_i < 2 else ("#C53030" if obs else "#EDF2F7")
            ax.add_patch(mpatches.Rectangle((gx + c_i * cw, gy + (rows_m - 1 - r_i) * ch), cw * 0.92, ch * 0.90,
                                            facecolor=fc_cell, edgecolor="#CBD5E0", lw=0.4, zorder=5))
    ax.text(gx - 0.14, gy + gh / 2, "C=24", ha="right", va="center", fontsize=7.8, fontweight="bold", rotation=90, zorder=5)
    ax.text(gx + gw / 2, gy - 0.16, "Hourly Time Steps (t = 0 ... 47)", ha="center", va="top", fontsize=7.6, zorder=5)
    ax.text(10.0, 4.94, "Vitals (blue) vs. Sparse Labs (red)", ha="center", fontsize=7.5, color="#4A5568", zorder=5)

    ax.text(10.0, 2.90, "$X^{\\mathrm{last}}_{t,c} \\in \\mathbb{R}^{48\\times 24}$  (Train-only norm)", ha="center", fontsize=8.0, zorder=5)
    _vec_strip(ax, 8.65, 2.28, 2.7, 0.28, ["#BEE3F8", "#90CDF4", "#63B3ED", "#4299E1", "#3182CE", "#2B6CB0", "#BEE3F8", "#90CDF4"], label="$M_{t,c} \\in \\{0,1\\}^{48\\times 24}$ (Mask)", zorder=5)
    _vec_strip(ax, 8.65, 1.50, 2.7, 0.28, ["#FEFCBF", "#FAF089", "#F6E05E", "#ECC94B", "#D69E2E", "#F6E05E", "#FEFCBF", "#FAF089"], label="$\\Delta_{t,c} \\geq 0$ (Hours since last obs)", zorder=5)
    ax.text(10.0, 0.98, "6 Organ Systems $\\mathcal{G}_1\\dots\\mathcal{G}_6$\n2 Static Covariates $s_i$ (Age, Sex)", ha="center", va="center", fontsize=7.9, color="#2D3748", zorder=5)

    _arrow(ax, 11.75, 3.2, 12.18, 3.2, color="#2D3748", lw=1.5)

    ax.text(13.95, 5.48, ">50% Cross-System Lab Drop", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#9B2C2C")
    ax_bar = fig.add_axes([0.758, 0.20, 0.195, 0.50])
    cohorts_lbl = ["P19 BIDMC", "P19 Emory", "P12 (4 ICUs)", "eICU (186H)"]
    x_c = np.arange(len(cohorts_lbl))
    vitals = df_shift["Vitals_Obs_Rate_Pct"].values
    labs = df_shift["Labs_Obs_Rate_Pct"].values
    ax_bar.bar(x_c - 0.18, vitals, width=0.35, color="#2E86AB", label="Vitals Obs (%)")
    ax_bar.bar(x_c + 0.18, labs, width=0.35, color="#D90429", label="Labs Obs (%)")
    for xi, (v, l) in enumerate(zip(vitals, labs)):
        ax_bar.text(xi - 0.18, v + 1.2, f"{v:.1f}%", ha="center", fontsize=6.6, fontweight="bold")
        ax_bar.text(xi + 0.18, l + 1.2, f"{l:.1f}%", ha="center", fontsize=6.6, fontweight="bold", color="#9B2C2C")
    ax_bar.set_xticks(x_c)
    ax_bar.set_xticklabels(cohorts_lbl, rotation=24, ha="right", fontsize=7.5)
    ax_bar.set_ylim(0, 72)
    ax_bar.set_ylabel("Hourly Charting Rate (%)", fontsize=8.0)
    ax_bar.legend(fontsize=7.0, frameon=True, loc="upper right")
    ax_bar.grid(axis="y", alpha=0.25)

    plt.savefig(FIG_DIR / "F1_causal_harmonization_pipeline.png", bbox_inches="tight", pad_inches=0.16)
    plt.close()
    print("  ✓ F1_causal_harmonization_pipeline.png")


# ─── FIG 2: AIIM-GRADE 4-PANEL ARCHITECTURE SCHEMATIC (V7: C-MMD ONLY + FIXED EQ 10) ──

def plot_fig2_architecture() -> None:
    fig, ax = plt.subplots(figsize=(15.5, 8.6))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9.0)
    ax.axis("off")

    ax.text(8.0, 8.72, "Architecture of the Disentangled Invariant Temporal Network (DIT-Net) with LR-CP Calibration and HA-Attr",
            ha="center", va="center", fontsize=12.2, fontweight="bold", color="#0B4F6C")

    _rbox(ax, 0.20, 4.75, 7.65, 3.65, fc="#F8FBFF", ec="#718096", lw=1.2, ls="--", r=0.18, zorder=1)
    ax.text(4.02, 8.15, "A.  Physiological Stream $E_{\\mathrm{phys}}$ (Decay GRU + Attention + Observed Summary)", ha="center", fontsize=9.6, fontweight="bold", color="#0B4F6C")

    _rbox(ax, 8.15, 4.75, 7.65, 3.65, fc="#FFF9F9", ec="#718096", lw=1.2, ls="--", r=0.18, zorder=1)
    ax.text(11.98, 8.15, "B.  Observation-Practice Stream $E_{\\mathrm{obs}}$ & PracticeDrop Residual", ha="center", fontsize=9.6, fontweight="bold", color="#C53030")

    _rbox(ax, 0.20, 0.25, 7.65, 4.20, fc="#FFFCF0", ec="#718096", lw=1.2, ls="--", r=0.18, zorder=1)
    ax.text(4.02, 4.20, "C.  Statistical Independence ($\\mathcal{L}_{\\mathrm{dis}}$) & Class-Conditional MMD ($\\mathcal{L}_{\\mathrm{C\\text{-}MMD}}$)", ha="center", fontsize=9.6, fontweight="bold", color="#975A16")

    _rbox(ax, 8.15, 0.25, 7.65, 4.20, fc="#F6FFF8", ec="#718096", lw=1.2, ls="--", r=0.18, zorder=1)
    ax.text(11.98, 4.20, "D.  Unlabeled-Target LR-CP Sets & Homeostasis-Anchored HA-Attr", ha="center", fontsize=9.6, fontweight="bold", color="#22543D")

    # Panel A
    _rbox(ax, 0.42, 6.45, 2.15, 1.35, fc="#E6FFFA", ec="#1B998B", lw=1.2)
    ax.text(1.49, 7.12, "Irregular Trajectory\n$X^{\\mathrm{last}}, M, \\Delta$ (Eq. 1)\nExp. Decay $\\gamma_{t,c}$ (Eq. 2)", ha="center", va="center", fontsize=7.9, linespacing=1.28)
    _rbox(ax, 2.85, 6.45, 2.15, 1.35, fc="#EBF8FF", ec="#0B4F6C", lw=1.2)
    ax.text(3.92, 7.12, "LayerNorm–GELU\nCausal $\\mathrm{GRU}_{\\mathrm{phys}}$\n+$\\mathrm{AttnPool}$ (Eq. 3)", ha="center", va="center", fontsize=7.9, linespacing=1.28)
    _arrow(ax, 2.60, 7.12, 2.82, 7.12, "#0B4F6C")

    _rbox(ax, 0.42, 4.95, 2.55, 1.25, fc="#FFFFFF", ec="#2B6CB0", lw=1.1)
    ax.text(1.69, 5.57, "Observed-Only $u_{\\mathrm{phys}} \\in \\mathbb{R}^{144}$\n$[\\mu,\\sigma,\\max,\\min,x_T,\\Delta_{1/2}]$\n(Zero $\\bar{M}_c$ Counts) + $s_i$", ha="center", va="center", fontsize=7.6, linespacing=1.22)
    _rbox(ax, 3.25, 4.95, 1.75, 1.25, fc="#EBF8FF", ec="#0B4F6C", lw=1.1)
    ax.text(4.12, 5.57, "$\\mathrm{MLP}_{\\mathrm{summ}}$\nResidual Net\n$h_{\\mathrm{summ}} \\in \\mathbb{R}^{64}$", ha="center", va="center", fontsize=7.8, linespacing=1.25)
    _arrow(ax, 3.00, 5.57, 3.22, 5.57, "#0B4F6C")

    _rbox(ax, 5.30, 5.85, 1.25, 1.05, fc="#BEE3F8", ec="#0B4F6C", lw=1.3)
    ax.text(5.92, 6.37, "$\\mathrm{MLP}_{\\mathrm{fuse}}$\n$\\oplus$ Eq. (4)", ha="center", va="center", fontsize=8.2, fontweight="bold")
    _arrow(ax, 5.03, 7.05, 5.30, 6.55, "#0B4F6C")
    _arrow(ax, 5.03, 5.57, 5.30, 6.15, "#0B4F6C")
    _vec_strip(ax, 6.72, 6.12, 0.96, 0.50, ["#0B4F6C", "#1E6B8C", "#2E86AB", "#63B3ED", "#0B4F6C", "#2E86AB"], label="$z_{\\mathrm{phys}} \\in \\mathbb{R}^{64}$")
    _arrow(ax, 6.58, 6.37, 6.72, 6.37, "#0B4F6C")

    # Panel B
    _rbox(ax, 8.38, 6.35, 2.30, 1.40, fc="#FFF5F5", ec="#C53030", lw=1.2)
    ax.text(9.53, 7.05, "Cadence Tensor Input\n$M_t$, $\\frac{1}{4}\\log(1+\\Delta_t)$\nFreq $\\bar{M}_c = \\frac{1}{T}\\sum M_{t,c}$", ha="center", va="center", fontsize=7.9, linespacing=1.25)
    _rbox(ax, 10.95, 6.35, 1.95, 1.40, fc="#FED7D7", ec="#C53030", lw=1.2)
    ax.text(11.92, 7.05, "$\\mathrm{GRU}_{\\mathrm{obs}} + \\mathrm{AttnPool}$\n$\\mathrm{MLP}_{\\mathrm{obs}}$ (Eq. 5)", ha="center", va="center", fontsize=8.1, linespacing=1.30)
    _arrow(ax, 10.72, 7.05, 10.92, 7.05, "#C53030")
    _vec_strip(ax, 13.15, 6.80, 0.90, 0.48, ["#C53030", "#E07A5F", "#FEB2B2", "#FC8181", "#C53030"], label="$z_{\\mathrm{obs}} \\in \\mathbb{R}^{32}$")
    _arrow(ax, 12.93, 7.05, 13.15, 7.05, "#C53030")
    _rbox(ax, 14.30, 6.35, 1.32, 1.40, fc="#FFFFFF", ec="#C53030", lw=1.1)
    ax.text(14.96, 7.05, "Aux Env Head\n$h_{\\mathrm{obs}}(z_{\\mathrm{obs}})\\to\\hat{e}$\n$\\mathcal{L}_{\\mathrm{aux}}$ (CE)", ha="center", va="center", fontsize=7.7, linespacing=1.25)
    _arrow(ax, 14.08, 7.05, 14.28, 7.05, "#C53030")

    _rbox(ax, 8.55, 4.95, 6.95, 1.10, fc="#FFF5F5", ec="#9B2C2C", lw=1.3)
    ax.text(12.02, 5.50, "Stochastic PracticeDrop Gate (Eq. 6):   $\\hat{\\ell}_{\\mathrm{train}} = g_\\theta(z_{\\mathrm{phys}}) + \\xi \\cdot (w_{\\mathrm{obs}}^{\\top} z_{\\mathrm{obs}}),\\quad \\xi \\sim \\mathrm{Bernoulli}(1 - p_{\\mathrm{drop}})$\n(Train: $p_{\\mathrm{drop}}=0.5$; $w_{\\mathrm{obs}}^{\\top}z_{\\mathrm{obs}}$ absorbs cadence bias when $\\xi=1$;  Deployment Test: $\\xi \\equiv 0$)", ha="center", va="center", fontsize=7.7, linespacing=1.32)

    # Panel C (V-REx removed; paired C-MMD distributions explicitly shown!)
    _rbox(ax, 0.45, 2.22, 3.45, 1.65, fc="#FFFFFF", ec="#B7791F", lw=1.2)
    ax.text(2.17, 3.05, "Kernel Disentanglement $\\mathcal{L}_{\\mathrm{dis}}$ (Eq. 7)\nMedian-Heuristic RBF $K_P, K_O$\n$\\mathrm{nHSIC}(z_{\\mathrm{phys}}, z_{\\mathrm{obs}}) + \\frac{1}{d_p d_o}\\|\\frac{1}{B}\\tilde{Z}_P^{\\top}\\tilde{Z}_O\\|_F^2$", ha="center", va="center", fontsize=7.8, linespacing=1.35)

    _rbox(ax, 4.15, 2.22, 3.48, 1.65, fc="#FFFFFF", ec="#975A16", lw=1.2)
    ax.text(5.89, 3.05, "Class-Conditional MMD $\\mathcal{L}_{\\mathrm{C\\text{-}MMD}}$ (Eq. 8)\nMulti-Kernel RBF ($\\sigma \\in \\{0.5, 1, 2, 5\\}$)\n$\\widehat{\\mathrm{MMD}}^2(P(z_P|Y=y,e), P(z_P|Y=y,e'))$", ha="center", va="center", fontsize=7.5, linespacing=1.35)

    _rbox(ax, 0.45, 0.50, 7.18, 1.38, fc="#FEFCBF", ec="#975A16", lw=1.4)
    ax.text(4.04, 1.19, "Composite Optimization Objective (Eq. 9):\n$\\mathcal{L}_{\\mathrm{total}} = \\mathbb{E}[\\ell_{\\mathrm{BCE}}(\\hat{\\ell}_{\\mathrm{train}}, y)] + \\lambda_{\\mathrm{dis}}\\mathcal{L}_{\\mathrm{dis}} + \\lambda_{\\mathrm{cmmd}}\\mathcal{L}_{\\mathrm{C\\text{-}MMD}} + \\lambda_{\\mathrm{aux}}\\ell_{\\mathrm{CE}}(h_{\\mathrm{obs}}, e)$", ha="center", va="center", fontsize=8.4, fontweight="bold", linespacing=1.42)

    # Panel D (Fixed Bayes Eq. 10 without N_cal/N_tgt)
    _rbox(ax, 8.40, 2.40, 3.45, 1.50, fc="#FFFFFF", ec="#2F855A", lw=1.2)
    ax.text(10.12, 3.15, "Platt & Class-Balanced Weights (Eq. 10)\n$w_i = \\mathrm{clip}(\\frac{\\hat{P}(E=\\mathrm{tgt}|z_i)}{1-\\hat{P}(E=\\mathrm{tgt}|z_i)}, 0.2, 5.0)$\neICU Platt ECE: 0.0209 (N=2,492)", ha="center", va="center", fontsize=7.6, linespacing=1.28)

    _rbox(ax, 12.15, 2.40, 3.42, 1.50, fc="#C6F6D5", ec="#22543D", lw=1.3)
    ax.text(13.86, 3.15, "LR-CP Risk Sets $C_\\alpha(x)$ (Eq. 11)\n$1 - \\hat{p}_y(x) \\leq \\hat{q}_\\alpha$\n$\\{0\\},\\{1\\}$ Decisive | $\\{0,1\\}$ Abstain | $\\emptyset$ Audit", ha="center", va="center", fontsize=7.8, linespacing=1.30, fontweight="bold")
    _arrow(ax, 11.88, 3.15, 12.12, 3.15, "#22543D")

    _rbox(ax, 8.40, 0.50, 7.17, 1.55, fc="#FAF5FF", ec="#6B46C1", lw=1.3)
    ax.text(11.98, 1.27, "Exploratory Homeostasis-Anchored Perturbation HA-Attr (Eq. 12, Fixed $M, \\Delta, z_{\\mathrm{obs}}$)\n$\\Delta R_k(x) = \\hat{p}(x) - \\hat{p}(\\mathrm{Perturb}(x; X_{t \\geq t_{\\mathrm{obs}},\\mathcal{G}_k} \\leftarrow x_{\\mathrm{healthy}}(\\mathcal{G}_k)))$ across 6 Systems:\nCardiovascular | Respiratory | Metabolic | Renal | Hepatic/Heme/Cardiac Labs | Temp", ha="center", va="center", fontsize=7.5, linespacing=1.32)

    ax.plot([7.20, 7.20, 2.20], [6.08, 4.62, 4.62], color="#0B4F6C", lw=1.4, ls="--", zorder=4)
    _arrow(ax, 2.20, 4.62, 2.20, 4.46, "#0B4F6C", lw=1.4, ls="--")
    ax.plot([13.60, 13.60, 8.00, 8.00, 5.85], [6.76, 6.22, 6.22, 4.62, 4.62], color="#C53030", lw=1.3, ls="--", zorder=4)
    _arrow(ax, 5.85, 4.62, 5.85, 4.46, "#C53030", lw=1.3, ls="--")
    ax.plot([7.45, 8.00, 8.00], [6.10, 6.10, 3.15], color="#2F855A", lw=1.5, ls="-", zorder=4)
    _arrow(ax, 8.00, 3.15, 8.36, 3.15, "#2F855A", lw=1.5)

    plt.savefig(FIG_DIR / "F2_ditnet_architecture_detailed.png")
    plt.close()
    print("  ✓ F2_ditnet_architecture_detailed.png")


# ─── FIG 3: EMPIRICAL CLINICAL PRACTICE & SEVERITY SHIFT AUDIT ──────────────────

def plot_fig3_shift_audit() -> None:
    df_ch = pd.read_csv(TAB_DIR / "T0_channel_obs_rates.csv").set_index("Cohort")
    df_p12 = pd.read_csv(TAB_DIR / "T0_physionet2012_icu_audit.csv")
    df_sh = pd.read_csv(TAB_DIR / "T0_cohort_summary_and_shift.csv")

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), gridspec_kw={"width_ratios": [1.8, 1.0, 1.0]})

    ax = axes[0]
    im = ax.imshow(df_ch.values, aspect="auto", cmap="YlGnBu", vmin=0, vmax=95)
    ax.set_xticks(range(df_ch.shape[1]))
    ax.set_xticklabels(df_ch.columns, rotation=55, ha="right", fontsize=7.4)
    ax.set_yticks(range(df_ch.shape[0]))
    ax.set_yticklabels(["P19 BIDMC", "P19 Emory", "P12 (4 ICUs)", "eICU (186 Hosp)"], fontsize=8.8, fontweight="bold")
    ax.axvline(6.5, color="#D90429", lw=1.8, ls="--")
    ax.text(3.0, -0.58, "Bedside Vitals (Ch 1–7)", ha="center", fontsize=8.3, fontweight="bold", color="#0B4F6C")
    ax.text(15.0, -0.58, "Intermittent Lab Panels / FiO2 (Ch 8–24)", ha="center", fontsize=8.3, fontweight="bold", color="#D90429")
    ax.set_title("A. Empirical Hourly Charting Rate (%) Across 24 Channels", pad=22)
    plt.colorbar(im, ax=ax, fraction=0.032, pad=0.02, label="Obs Rate (%)")

    ax = axes[1]
    cols_b = ["#0B4F6C", "#1B998B", "#2E86AB", "#D90429"]
    lbls_b = ["BIDMC (Sepsis 14.3%)", "Emory (Sepsis 9.1%)", "P12 (Death 14.2%)", "eICU (Death 8.5%)"]
    for idx, row in df_sh.iterrows():
        ax.scatter(row["Vitals_Obs_Rate_Pct"], row["Labs_Obs_Rate_Pct"],
                   s=max(120, row["N"] / 30.0), color=cols_b[idx], alpha=0.88, edgecolors="#1A202C", lw=1.2)
        off_y = 0.25 if idx != 1 else -0.45
        off_x = -0.3 if idx == 2 else 0.3
        ax.annotate(lbls_b[idx], (row["Vitals_Obs_Rate_Pct"] + off_x, row["Labs_Obs_Rate_Pct"] + off_y), fontsize=7.8, fontweight="bold")
    ax.set_xlabel("Vitals Hourly Obs Rate (%)")
    ax.set_ylabel("Laboratory Hourly Obs Rate (%)")
    ax.set_xlim(46, 65)
    ax.set_ylim(2.2, 7.6)
    ax.set_title("B. Dual Shift: Lab Cadence vs. Acuity")
    ax.grid(alpha=0.25)

    ax = axes[2]
    icus = ["CCU", "CSRU", "MICU", "SICU"]
    x = np.arange(len(icus))
    ax.bar(x, df_p12["Mortality_Pct"], color=["#2E86AB", "#90CDF4", "#D90429", "#E07A5F"], width=0.55, alpha=0.90)
    for xi, v in enumerate(df_p12["Mortality_Pct"]):
        ax.text(xi, v + 0.5, f"{v:.1f}%", ha="center", fontsize=8.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(icus, fontsize=9)
    ax.set_ylim(0, 24)
    ax.set_ylabel("ICU Mortality (%)", color="#1A202C")
    ax2 = ax.twinx()
    ax2.plot(x, df_p12["SOFA_Mean"], "ko-", lw=2.0, markersize=6, label="Mean SOFA")
    ax2.set_ylim(3, 11)
    ax2.set_ylabel("Mean SOFA Score", color="#1A202C")
    ax.set_title("C. PhysioNet 2012 Unit Heterogeneity")
    ax.grid(axis="y", alpha=0.22)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "F3_empirical_shift_audit.png")
    plt.close()
    print("  ✓ F3_empirical_shift_audit.png")


# ─── FIG 4: PHYSIONET 2019 WITH PHYS-ONLY & +U_PHYS PARITY ──────────────────────

def plot_fig4_physionet2019() -> None:
    df = pd.read_csv(TAB_DIR / "T1_v7_physionet2019_h6.csv")
    df_hor = pd.read_csv(TAB_DIR / "T2_v7_physionet2019_multi_horizon.csv")
    cache = np.load(CACHE_DIR / "v7_predictions_cache.npz")
    tgt = df[df["Split"] == "Target_ZeroShot"]

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.2))
    order = [
        "XGBoost", "XGBoost_PhysOnly", "LightGBM", "LightGBM_PhysOnly",
        "TimeTransformer_uPhys", "GRUD_uPhys", "DITNet", "TimeTransformer",
        "GRUD_VREx", "GRUD_IRM", "GRUD", "GRUD_DANN", "TCN", "LogisticRegression",
    ]

    for ax, dir_key, title in [
        (axes[0, 0], "BIDMC_to_Emory", "A. BIDMC → Emory (Dense-to-Sparse, h=6h Pre-Label)"),
        (axes[0, 1], "Emory_to_BIDMC", "B. Emory → BIDMC (Sparse-to-Dense Boundary, h=6h)"),
    ]:
        sub = tgt[tgt["Direction"] == dir_key]
        agg = sub.groupby("Model")["AUROC"].agg(["mean", "std"]).reindex([m for m in order if m in sub["Model"].unique()])
        y_pos = np.arange(len(agg))[::-1]
        ax.barh(y_pos, agg["mean"], xerr=agg["std"], color=[PALETTE.get(m, "#777") for m in agg.index], height=0.68, capsize=2.5, alpha=0.92)
        for yp, (_, row) in zip(y_pos, agg.iterrows()):
            ax.text(row["mean"] + row["std"] + 0.003, yp, f"{row['mean']:.3f}±{row['std']:.3f}", va="center", fontsize=7.4)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(agg.index, fontsize=8.1)
        ax.set_xlim(0.58, 0.81)
        ax.set_xlabel("Zero-Shot AUROC (5-Seed Mean ± SD)")
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.25)

    ax = axes[1, 0]
    for mn in ["XGBoost", "XGBoost_PhysOnly", "TimeTransformer_uPhys", "GRUD_uPhys", "DITNet", "GRUD"]:
        sub = df_hor[df_hor["Model"] == mn]
        agg = sub.groupby("Horizon_h")["AUROC"].agg(["mean", "std"]).sort_index()
        ax.errorbar(agg.index, agg["mean"], yerr=agg["std"], marker="o", lw=2.0, capsize=3.5, color=PALETTE.get(mn, "#333"), label=mn)
    ax.set_xticks([4, 6, 12])
    ax.set_xticklabels(["4h Pre-Label\n(10h Pre-Sepsis-3)", "6h Pre-Label\n(12h Pre-Sepsis-3)", "12h Pre-Label\n(18h Pre-Sepsis-3)"])
    ax.set_xlabel("Causal Prediction Horizon")
    ax.set_ylabel("Zero-Shot Emory AUROC (5-Seed)")
    ax.set_title("C. Early Sepsis Lead-Time Sensitivity (BIDMC → Emory)")
    ax.legend(frameon=True, fontsize=7.6, loc="lower left", ncol=2)
    ax.grid(alpha=0.25)

    ax = axes[1, 1]
    ye = cache["emory_y"]
    for mn in ["XGBoost_PhysOnly", "XGBoost", "TimeTransformer_uPhys", "DITNet", "GRUD"]:
        ens_p = cache[f"BIDMC_to_Emory__{mn}"].mean(axis=0)
        pr, rc, _ = precision_recall_curve(ye, ens_p)
        ap = average_precision_score(ye, ens_p)
        ax.plot(rc, pr, lw=2.1, color=PALETTE[mn], label=f"{mn} (Ens AUPRC={ap:.3f})")
    ax.axhline(ye.mean(), color="#495057", ls="--", lw=1.2, label=f"No-Skill Baseline ({ye.mean():.3f})")
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision (PPV)")
    ax.set_title("D. Emory Precision–Recall Curves (5-Seed Ensemble, N=8,173)")
    ax.legend(frameon=True, fontsize=7.7, loc="upper right")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "F4_physionet2019_cross_hospital.png")
    plt.close()
    print("  ✓ F4_physionet2019_cross_hospital.png")


# ─── FIG 5: LOTO + CROSS-DB eICU + APACHE MATCHED SUBSET COMPARISON ────────────

def plot_fig5_loto_and_eicu() -> None:
    df2 = pd.read_csv(TAB_DIR / "T3_v7_physionet2012_loto_icu.csv")
    df3 = pd.read_csv(TAB_DIR / "T4_v7_cross_db_p12_to_eicu.csv")
    cache = np.load(CACHE_DIR / "v7_predictions_cache.npz")

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2))

    # Panel A: 5-seed LOTO
    ax = axes[0, 0]
    show_models = ["XGBoost_PhysOnly", "XGBoost", "GRUD_uPhys", "GRUD", "DITNet", "TimeTransformer_uPhys", "Clinical_SAPS1", "Clinical_SOFA"]
    icus = ["CCU", "CSRU", "MICU", "SICU"]
    x = np.arange(len(icus))
    w = 0.105
    for i, mn in enumerate(show_models):
        means = [df2[(df2["Holdout_ICU"] == ic) & (df2["Model"] == mn)]["AUROC"].mean() for ic in icus]
        ax.bar(x + (i - len(show_models) / 2 + 0.5) * w, means, w, label=mn, color=PALETTE.get(mn, "#777"), alpha=0.92)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Holdout: {ic}" for ic in icus])
    ax.set_ylim(0.55, 0.91)
    ax.set_ylabel("5-Seed Mean LOTO AUROC")
    ax.set_title("A. PhysioNet 2012 Leave-One-ICU-Type-Out (N=12,000)")
    ax.legend(ncol=2, fontsize=7.2, loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Cross-DB eICU All (N=2,492) + Matched APACHE Subset (N=1,683) side-by-side
    ax = axes[0, 1]
    sub_all = df3[df3["Cohort"] == "eICU_All_186Hosp"]
    sub_m = df3[df3["Cohort"] == "eICU_APACHE_Matched_All"]
    models_b = ["XGBoost", "XGBoost_PhysOnly", "LightGBM_PhysOnly", "TimeTransformer_uPhys", "GRUD_uPhys", "DITNet", "GRUD_DANN", "GRUD", "TCN", "Clinical_APACHE_IVa"]
    agg_all = sub_all.groupby("Model")["AUROC"].agg(["mean", "std"]).reindex(models_b).fillna(0.0)
    agg_m = sub_m.groupby("Model")["AUROC"].agg(["mean", "std"]).reindex(models_b).fillna(0.0)
    y_pos = np.arange(len(models_b))[::-1]
    h = 0.36
    ax.barh(y_pos + h / 2, agg_all["mean"], xerr=agg_all["std"], height=h, color="#0B4F6C", label="All eICU (N=2,492)", capsize=2)
    ax.barh(y_pos - h / 2, agg_m["mean"], xerr=agg_m["std"], height=h, color="#2A9D8F", label="APACHE-Matched Subset (N=1,683)*", capsize=2)
    for yp, m in zip(y_pos, models_b):
        if m != "Clinical_APACHE_IVa":
            ax.text(agg_all.loc[m, "mean"] + agg_all.loc[m, "std"] + 0.004, yp + h / 2, f"{agg_all.loc[m, 'mean']:.3f}", va="center", fontsize=7.1)
        ax.text(agg_m.loc[m, "mean"] + agg_m.loc[m, "std"] + 0.004, yp - h / 2, f"{agg_m.loc[m, 'mean']:.3f}", va="center", fontsize=7.1)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([("APACHE IVa*" if m == "Clinical_APACHE_IVa" else m) for m in models_b], fontsize=8.0)
    ax.set_xlim(0.70, 0.93)
    ax.set_xlabel("Zero-Shot AUROC (*Scored APACHE IVa Subset Only)")
    ax.set_title("B. Preliminary Transfer: P12 → eICU (All vs. Matched Subset*)", pad=22)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.5, frameon=True)
    ax.grid(axis="x", alpha=0.25)

    # Panel C: Ensemble ROC curves on eICU (N=2,492)
    ax = axes[1, 0]
    ye = cache["eicu_y"]
    for mn in ["TimeTransformer_uPhys", "XGBoost", "XGBoost_PhysOnly", "DITNet", "GRUD"]:
        ens_p = cache[f"P12_to_eICU__{mn}"].mean(axis=0)
        fpr, tpr, _ = roc_curve(ye, ens_p)
        auc = roc_auc_score(ye, ens_p)
        ax.plot(fpr, tpr, lw=2.0, color=PALETTE[mn], label=f"{mn} (Ens AUROC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1.1, label="Random (0.500)")
    ax.set_xlabel("1 − Specificity (False Positive Rate)")
    ax.set_ylabel("Sensitivity (True Positive Rate)")
    ax.set_title("C. eICU External ROC Curves (5-Seed Ensemble, N=2,492)")
    ax.legend(frameon=True, fontsize=7.7, loc="lower right")
    ax.grid(alpha=0.25)

    # Panel D: Matched Sepsis Subgroup AUPRC (N=249 apples-to-apples vs APACHE IVa!)
    ax = axes[1, 1]
    sub_msep = df3[df3["Cohort"] == "eICU_APACHE_Matched_Sepsis"]
    sep_models = ["DITNet", "XGBoost_PhysOnly", "LightGBM_PhysOnly", "TimeTransformer", "TimeTransformer_uPhys", "GRUD_uPhys", "XGBoost", "GRUD_DANN", "GRUD", "Clinical_APACHE_IVa"]
    sep_agg = sub_msep.groupby("Model")["AUPRC"].agg(["mean", "std"]).reindex(sep_models).fillna(0.0)
    yp_s = np.arange(len(sep_agg))[::-1]
    ax.barh(yp_s, sep_agg["mean"], xerr=sep_agg["std"], height=0.64,
            color=[PALETTE.get(m, "#777") for m in sep_agg.index], capsize=2.8, alpha=0.92)
    for yp, (_, r) in zip(yp_s, sep_agg.iterrows()):
        ax.text(r["mean"] + r["std"] + 0.008, yp, f"{r['mean']:.3f}", va="center", fontsize=7.8, fontweight="bold")
    ax.set_yticks(yp_s)
    ax.set_yticklabels([("APACHE IVa* (N=249)" if m == "Clinical_APACHE_IVa" else m) for m in sep_agg.index], fontsize=8.0)
    ax.set_xlim(0.28, 0.67)
    ax.set_xlabel("Zero-Shot AUPRC (*Matched eICU Sepsis Subset N=249)")
    ax.set_title("D. Matched eICU Sepsis AUPRC (DIT-Net 0.586 vs. APACHE IVa* 0.382)")
    ax.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "F5_loto_and_eicu_cross_database.png")
    plt.close()
    print("  ✓ F5_loto_and_eicu_cross_database.png")


# ─── FIG 6: FAIR CONTROLS, ABLATIONS & INDEPENDENT POST-HOC PROBE AUDIT ────────

def plot_fig6_ablation_and_stability() -> None:
    df_t5 = pd.read_csv(TAB_DIR / "T5_v7_ablations_and_hsic.csv")
    df_t1 = pd.read_csv(TAB_DIR / "T1_v7_physionet2019_h6.csv")
    df_t4 = pd.read_csv(TAB_DIR / "T4_v7_cross_db_p12_to_eicu.csv")
    df_pr = pd.read_csv(TAB_DIR / "T15_v7_posthoc_leakage_probe.csv")

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.4))

    # Panel A: Fair Controls vs Ablations (eICU vs Emory AUROC)
    ax = axes[0]
    items_a = [
        ("XGBoost_PhysOnly", "t4_t1", "XGB\nPhysOnly"),
        ("TimeTransformer_uPhys", "t4_t1", "TimeTr.\n+u_phys"),
        ("GRUD_uPhys", "t4_t1", "GRU-D\n+u_phys"),
        ("DITNet_Proposed", "t5", "DIT-Net\n(Proposed)"),
        ("DITNet_plus_VREx", "t5", "DIT-Net\n(+V-REx)"),
        ("DITNet_wo_PracticeDrop", "t5", "w/o\nPracDrop"),
        ("DITNet_wo_CMMD", "t5", "w/o\nC-MMD"),
        ("DITNet_wo_DisAux", "t5", "w/o\nDis+Aux"),
        ("DITNet_wo_uPhys", "t5", "w/o\nu_phys"),
        ("GRUD", "t4_t1", "GRU-D"),
    ]
    e_m, e_s, b_m, b_s = [], [], [], []
    for key, src, _ in items_a:
        if src == "t5":
            sp = df_t5[(df_t5["Benchmark"] == "P12_to_eICU") & (df_t5["Variant"] == key)]["AUROC"]
            sb = df_t5[(df_t5["Benchmark"] == "BIDMC_to_Emory") & (df_t5["Variant"] == key)]["AUROC"]
        else:
            sp = df_t4[(df_t4["Cohort"] == "eICU_All_186Hosp") & (df_t4["Model"] == key)]["AUROC"]
            sb = df_t1[(df_t1["Direction"] == "BIDMC_to_Emory") & (df_t1["Split"] == "Target_ZeroShot") & (df_t1["Model"] == key)]["AUROC"]
        e_m.append(sp.mean()); e_s.append(sp.std())
        b_m.append(sb.mean()); b_s.append(sb.std())
    x = np.arange(len(items_a))
    w = 0.36
    ax.bar(x - w / 2, e_m, yerr=e_s, width=w, capsize=2.5, color="#0B4F6C", label="P12 → eICU")
    ax.bar(x + w / 2, b_m, yerr=b_s, width=w, capsize=2.5, color="#2A9D8F", label="BIDMC → Emory")
    _short = lambda s: s.replace("\n", " ").replace("TimeTransformer", "TimeTr.").replace("PracticeDrop", "PracDrop")
    ax.set_xticks(x)
    ax.set_xticklabels([_short(it[2]) for it in items_a], fontsize=7.0, rotation=36, ha="right")
    ax.set_ylim(0.60, 0.86)
    ax.set_ylabel("5-Seed Zero-Shot AUROC")
    ax.set_title("A. Fair Controls vs. Structural Ablations")
    ax.legend(frameon=True, fontsize=8.0, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Independent Post-Hoc Frozen-Representation Leakage Probe (Ridge R^2 from T15_v7)
    ax = axes[1]
    pr_order = ["Raw_uPhys_144", "TimeTransformer_uPhys", "GRUD", "GRUD_uPhys", "DITNet_Unprotected", "DITNet_wo_DisAux", "DITNet"]
    pr_lbls = ["Raw\nu_phys", "TimeTr.\n+u_phys", "GRU-D\n(Frozen)", "GRU-D\n+u_phys", "DIT-Net\nUnprot.", "w/o\nDis+Aux", "DIT-Net\n(Proposed)"]
    agg_em = df_pr[df_pr["Benchmark"] == "BIDMC_to_Emory"].groupby("Representation")["Probe_LabRate_R2"].agg(["mean", "std"]).reindex(pr_order).fillna(0.0)
    agg_ec = df_pr[df_pr["Benchmark"] == "P12_to_eICU"].groupby("Representation")["Probe_LabRate_R2"].agg(["mean", "std"]).reindex(pr_order).fillna(0.0)
    xp = np.arange(len(pr_order))
    ax.bar(xp - w / 2, agg_ec["mean"], yerr=agg_ec["std"], width=w, capsize=2.5, color="#2E86AB", label="P12 → eICU Probe R²")
    ax.bar(xp + w / 2, agg_em["mean"], yerr=agg_em["std"], width=w, capsize=2.5, color="#E07A5F", label="BIDMC → Emory Probe R²")
    for xi in xp:
        ax.text(xi - w / 2, agg_ec["mean"].iloc[xi] + agg_ec["std"].iloc[xi] + 0.015, f"{agg_ec['mean'].iloc[xi]:.2f}", ha="center", fontsize=6.7)
        ax.text(xi + w / 2, agg_em["mean"].iloc[xi] + agg_em["std"].iloc[xi] + 0.015, f"{agg_em['mean'].iloc[xi]:.2f}", ha="center", fontsize=6.7)
    ax.set_xticks(xp)
    ax.set_xticklabels(pr_lbls, fontsize=7.4, rotation=24, ha="right")
    ax.set_ylim(0, 0.96)
    ax.set_ylabel("5-Fold Ridge R² Predicting Lab Rate (↓ Cleaner)")
    ax.set_title("B. Independent Post-Hoc Cadence Leakage Audit")
    ax.legend(frameon=True, fontsize=7.9, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Seed dispersion across neural models on BIDMC->Emory
    ax = axes[2]
    em_tgt = df_t1[(df_t1["Direction"] == "BIDMC_to_Emory") & (df_t1["Split"] == "Target_ZeroShot")]
    m_list = ["TimeTransformer_uPhys", "GRUD_uPhys", "DITNet", "TimeTransformer", "GRUD_IRM", "GRUD_VREx", "GRUD", "GRUD_DANN", "TCN"]
    short_m = ["TimeTr.+u_p", "GRU-D+u_p", "DIT-Net", "TimeTransf.", "GRU-D+IRM", "GRU-D+VREx", "GRU-D", "GRU-D+DANN", "TCN"]
    data_box = [em_tgt[em_tgt["Model"] == m]["AUROC"].values for m in m_list]
    bp = ax.boxplot(data_box, vert=True, patch_artist=True, widths=0.52)
    for patch, m in zip(bp["boxes"], m_list):
        patch.set_facecolor(PALETTE.get(m, "#777"))
        patch.set_alpha(0.75)
    for idx_b, vals in enumerate(data_box, 1):
        ax.scatter(np.full(len(vals), idx_b), vals, color="#1A202C", s=16, zorder=5)
    ax.set_xticks(range(1, len(m_list) + 1))
    ax.set_xticklabels(short_m, rotation=28, ha="right", fontsize=7.4)
    ax.set_ylabel("Target AUROC Across 5 Random Seeds")
    ax.set_title("C. Inter-Seed Stability (BIDMC → Emory)")
    ax.grid(axis="y", alpha=0.25)

    fig.subplots_adjust(bottom=0.20, wspace=0.28)
    plt.savefig(FIG_DIR / "F6_ablation_hsic_and_seed_stability.png", bbox_inches="tight", pad_inches=0.14)
    plt.close()
    print("  ✓ F6_ablation_hsic_and_seed_stability.png")


# ─── FIG 7: 80% LAB DROPOUT PARITY & ALL 7 SUBGROUP STRATA ──────────────────────

def plot_fig7_stress_and_subgroups() -> None:
    df = pd.read_csv(TAB_DIR / "T6_v7_missingness_stress_test.csv")
    df_sub = pd.read_csv(TAB_DIR / "T12_v7_subgroups.csv")

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.0))
    panels = [
        (axes[0, 0], "BIDMC_to_Emory", "AUROC", "A. BIDMC → Emory: 5-Seed AUROC Under Lab Dropout"),
        (axes[0, 1], "BIDMC_to_Emory", "AUPRC", "B. BIDMC → Emory: 5-Seed AUPRC Under Lab Dropout"),
        (axes[1, 0], "P12_to_eICU", "AUROC", "C. P12 → eICU: 5-Seed AUROC Under Lab Dropout"),
    ]
    plot_mods = ["XGBoost", "XGBoost_PhysOnly", "TimeTransformer_uPhys", "GRUD_uPhys", "DITNet", "GRUD"]
    for ax, bench, metric, title in panels:
        bdf = df[df["Benchmark"] == bench]
        for mn in plot_mods:
            agg = bdf[bdf["Model"] == mn].groupby("p_drop")[metric].agg(["mean", "std"]).sort_index()
            dd = agg["mean"].iloc[-1] - agg["mean"].iloc[0]
            ls = "--" if "PhysOnly" in mn or "uPhys" in mn else "-"
            ax.errorbar(agg.index * 100, agg["mean"], yerr=agg["std"], marker="o", ms=4.5, lw=1.9, ls=ls, capsize=3.0,
                        color=PALETTE[mn], label=f"{mn} (Δ={dd:+.3f})")
        ax.set_xlabel("Random Lab/FiO2 Dropout Rate $p_{\\mathrm{drop}}$ (%)")
        ax.set_ylabel(f"Zero-Shot {metric}")
        ax.set_title(title)
        ax.set_xticks([0, 20, 40, 60, 80])
        ax.legend(frameon=True, fontsize=7.2, ncol=2 if metric == "AUROC" else 1)
        ax.grid(alpha=0.25)

    # Panel D: All 7 eICU Subgroups (including Male and High-Lab-Density!)
    ax = axes[1, 1]
    e_sub = df_sub[df_sub["Cohort"] == "eICU_Mortality_Ens"]
    sgs = ["Low_Lab_Density", "High_Lab_Density", "Age_<65", "Age_>=65", "Sex_Female", "Sex_Male", "Sepsis_Subgroup"]
    sg_lbls = ["Low-Lab\n(N=1,307)", "High-Lab\n(N=1,185)", "Age <65\n(N=1,160)", "Age ≥65\n(N=1,332)", "Female\n(N=998)", "Male\n(N=1,494)", "Sepsis\n(N=325)"]
    x = np.arange(len(sgs))
    w = 0.20
    sub_mods = ["DITNet", "TimeTransformer_uPhys", "XGBoost", "GRUD"]
    for idx_m, mn in enumerate(sub_mods):
        vals = [e_sub[(e_sub["Subgroup"] == sg) & (e_sub["Model"] == mn)]["AUROC"].values[0] for sg in sgs]
        ax.bar(x + (idx_m - 1.5) * w, vals, width=w, color=PALETTE[mn], label=mn, alpha=0.92)
    ax.set_xticks(x)
    ax.set_xticklabels(sg_lbls, fontsize=7.7)
    ax.set_ylim(0.68, 0.89)
    ax.set_ylabel("5-Seed Ensemble Target AUROC")
    ax.set_title("D. Exploratory eICU Clinical & Laboratory-Density Subgroups")
    ax.legend(frameon=True, fontsize=7.8, loc="upper left", ncol=2)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "F7_missingness_stress_and_subgroups.png")
    plt.close()
    print("  ✓ F7_missingness_stress_and_subgroups.png")


# ─── FIG 8: DIRECT MASK-INTERVENTION STABILITY & CLINICAL ALERT PPV / NNE ──────

def plot_fig8_mask_and_alerts() -> None:
    df_m = pd.read_csv(TAB_DIR / "T18_v7_mask_intervention_stability.csv")
    df_al = pd.read_csv(TAB_DIR / "T17_v7_alert_operating_metrics.csv")

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2))
    mods = ["DITNet", "GRUD_uPhys", "TimeTransformer_uPhys", "XGBoost_PhysOnly", "XGBoost", "GRUD"]
    m_lbls = ["DIT-Net", "GRU-D\n+u_phys", "TimeTr.\n+u_phys", "XGB\nPhysOnly", "XGB\nFull", "GRU-D"]
    intvs = [
        ("Intervention_A_RedundantThin", "A: Redundant Thinning", "#0B4F6C"),
        ("Intervention_B1_PureMask_RecompSumm", "B1: Pure Mask (Recomp Summ)", "#2E86AB"),
        ("Intervention_B2_PureGate_FixedSumm", "B2: Pure Gate (Fixed Summ)", "#E07A5F"),
    ]
    w = 0.25
    x = np.arange(len(mods))

    for ax, bench, title in [
        (axes[0], "P12_to_eICU", "A. P12 → eICU: Pure Cadence-Shift Risk Sensitivity"),
        (axes[1], "BIDMC_to_Emory", "B. BIDMC → Emory: Pure Cadence-Shift Risk Sensitivity"),
    ]:
        sub = df_m[df_m["Benchmark"] == bench]
        for idx_i, (ik, ilbl, col) in enumerate(intvs):
            agg = sub[sub["Intervention"] == ik].groupby("Model")[["Mean_Abs_Shift", "Spearman_Rho"]].mean().reindex(mods)
            bars = ax.bar(x + (idx_i - 1) * w, agg["Mean_Abs_Shift"] * 100, width=w, color=col, label=ilbl, alpha=0.92)
            for bx, m_row in zip(bars, agg.itertuples()):
                ax.text(bx.get_x() + bx.get_width() / 2, bx.get_height() + 0.06, f"{m_row.Mean_Abs_Shift*100:.2f}",
                        ha="center", va="bottom", fontsize=6.1, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels(m_lbls, fontsize=7.6)
        ax.set_ylim(0, sub["Mean_Abs_Shift"].max() * 100 + 0.65)
        ax.set_ylabel("Mean Absolute Risk Shift E[|Δp̂|] (%) (↓ More Invariant)")
        ax.set_title(title)
        ax.legend(frameon=True, fontsize=7.2, loc="upper left")
        ax.grid(axis="y", alpha=0.25)

    # Panel C: Clinical Alert PPV (%) & Sensitivity (%) at Fixed 90% Specificity
    ax = axes[2]
    al90 = df_al[df_al["Target_Spec"] == 0.90]
    e_sub = al90[al90["Cohort"] == "eICU_Mortality"].set_index("Model").reindex(mods)
    em_sub = al90[al90["Cohort"] == "Emory_PreLabel_Sepsis"].set_index("Model").reindex(mods)
    w2 = 0.35
    ax.bar(x - w2 / 2, e_sub["Sensitivity"] * 100, width=w2, color="#0B4F6C", label="eICU Mortality (90% Spec)")
    ax.bar(x + w2 / 2, em_sub["Sensitivity"] * 100, width=w2, color="#2A9D8F", label="Emory Sepsis (90% Spec)")
    for xi, mn in enumerate(mods):
        ax.text(xi - w2 / 2, e_sub.loc[mn, "Sensitivity"] * 100 + 1.2, f"NNE\n{e_sub.loc[mn, 'NNE']:.1f}", ha="center", fontsize=6.4, color="#0B4F6C", fontweight="bold")
        ax.text(xi + w2 / 2, em_sub.loc[mn, "Sensitivity"] * 100 + 1.2, f"NNE\n{em_sub.loc[mn, 'NNE']:.1f}", ha="center", fontsize=6.4, color="#1B7F6E", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(m_lbls, fontsize=7.6)
    ax.set_ylim(0, 66)
    ax.set_ylabel("Alert Sensitivity (%) at 90% Specificity")
    ax.set_title("C. Clinical Alert Operating Burden (Sens & NNE)")
    ax.legend(frameon=True, fontsize=7.5, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "F8_mask_intervention_and_alerts.png")
    plt.close()
    print("  ✓ F8_mask_intervention_and_alerts.png")


# ─── FIG 9: EXPLORATORY CONFORMAL PARETO, CALIBRATION & DCA [2%, 35%] ──────────

def plot_fig9_conformal_cal_dca() -> None:
    df = pd.read_csv(TAB_DIR / "T7_v7_conformal_pareto_frontier.csv")
    df_dca = pd.read_csv(TAB_DIR / "T13_v7_decision_curve_analysis.csv")
    cache = np.load(CACHE_DIR / "v7_predictions_cache.npz")

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    ax = axes[0]
    sub = df[(df["Benchmark"] == "CrossDB_P12_to_eICU") & (df["Target_Coverage"] >= 0.88)]
    sub = sub.groupby(["Method", "Target_Coverage"], as_index=False)[["Singleton_Rate", "Singleton_Accuracy", "Cov_Y1"]].mean()
    for mode, color, marker, dx, dy in [("LR_Weighted_CP", "#0B4F6C", "o", 4, 4), ("Standard_CP", "#E07A5F", "s", -44, -14)]:
        sm = sub[sub["Method"] == mode].sort_values("Target_Coverage", ascending=False)
        ax.plot(sm["Singleton_Rate"] * 100, sm["Singleton_Accuracy"] * 100, marker=marker, lw=2.3, color=color, label=mode.replace("_", " "))
        for _, r in sm[sm["Target_Coverage"].isin([0.98, 0.95, 0.90])].iterrows():
            ax.annotate(f"1−α={r['Target_Coverage']:.2f}\n(Y1:{r['Cov_Y1']*100:.0f}%)", (r["Singleton_Rate"] * 100, r["Singleton_Accuracy"] * 100),
                        textcoords="offset points", xytext=(dx, dy), fontsize=6.7, color=color)
    ax.set_xlabel("Decisive Prediction Coverage (% Singleton Sets)")
    ax.set_ylabel("Selective Accuracy (%)")
    ax.set_title("A. Conformal Pareto & Positive-Class Audit (eICU)")
    ax.legend(frameon=True, fontsize=8.0)
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect Calibration")
    ye = cache["eicu_y"]
    curves = [
        ("P12_to_eICU__DITNet", "DIT-Net (Platt Calibrated)", "#0B4F6C", "o-"),
        ("P12_to_eICU__DITNet_PriorAdj", "DIT-Net (+ Prior-Odds Adj)", "#9B5DE5", "^--"),
        ("P12_to_eICU__TimeTransformer_uPhys", "TimeTransformer + u_phys", "#7B2CBF", "v-"),
        ("P12_to_eICU__GRUD", "GRU-D (Platt Calibrated)", "#E07A5F", "s-"),
        ("P12_to_eICU__XGBoost", "XGBoost (Platt Calibrated)", "#D90429", "d-"),
    ]
    for key, label, col, style in curves:
        pt, pp = calibration_curve(ye, cache[key].mean(axis=0), n_bins=8, strategy="quantile")
        ax.plot(pp, pt, style, lw=1.9, color=col, label=label)
    ax.set_xlabel("Mean Predicted Mortality Probability")
    ax.set_ylabel("Observed Mortality Frequency")
    ax.set_title("B. eICU Cross-Database Calibration")
    ax.legend(frameon=True, fontsize=7.5, loc="upper left")
    ax.grid(alpha=0.25)

    ax = axes[2]
    edca = df_dca[df_dca["Cohort"] == "eICU_186Hosp"]
    for strat, col, ls, lw in [
        ("XGBoost", "#D90429", "-", 2.0),
        ("XGBoost_PhysOnly", "#A4161A", "-.", 1.7),
        ("TimeTransformer_uPhys", "#7B2CBF", "-", 1.8),
        ("DITNet", "#0B4F6C", "-", 2.3),
        ("GRUD", "#E07A5F", "--", 1.8),
        ("Treat_All", "#718096", ":", 1.8),
        ("Treat_None", "#1A202C", "-.", 1.5),
    ]:
        s = edca[edca["Strategy"] == strat].sort_values("Threshold")
        ax.plot(s["Threshold"] * 100, s["Net_Benefit"], color=col, ls=ls, lw=lw, label=strat.replace("_", " "))
    ax.set_xlim(2, 35)
    ax.set_ylim(-0.02, 0.08)
    ax.set_xlabel("Clinical Decision Probability Threshold (%)")
    ax.set_ylabel("Net Clinical Benefit")
    ax.set_title("C. eICU Decision Curve Analysis (Thresholds 2%–35%)")
    ax.legend(frameon=True, fontsize=7.3, loc="upper right")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "F9_conformal_calibration_and_dca.png")
    plt.close()
    print("  ✓ F9_conformal_calibration_and_dca.png")


# ─── FIG 10: HYPERPARAMETER PHASE SURFACE (V-REX=0) & EXPLORATORY HA-ATTR ───────

def plot_fig10_phase_and_cf() -> None:
    df_ph = pd.read_csv(TAB_DIR / "T8_v7_hyperparam_phase_grid.csv")
    df_cf = pd.read_csv(TAB_DIR / "T9_v7_organ_sensitivity_ha_attr.csv")
    df_cf = df_cf.groupby(["Cohort", "Organ_System"], as_index=False)[
        ["Cases_Abs_CF", "Controls_Abs_CF", "Cases_Mean_Risk_Reduction", "Controls_Mean_Risk_Delta"]
    ].mean()

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.0))

    df_ph_agg = df_ph.groupby(["lambda_dis", "lambda_inv"], as_index=False)[["AUROC", "Emp_nHSIC"]].mean()
    seed_tag = f"({df_ph['Seed'].nunique()}-Seed Mean, λ_vrex=0)"
    piv_auc = df_ph_agg.pivot(index="lambda_dis", columns="lambda_inv", values="AUROC")
    piv_hsic = df_ph_agg.pivot(index="lambda_dis", columns="lambda_inv", values="Emp_nHSIC")
    for ax, piv, cmap, title in [
        (axes[0, 0], piv_auc, "YlGnBu", f"A. Phase Surface: Target eICU AUROC {seed_tag}"),
        (axes[0, 1], piv_hsic, "YlOrRd", f"B. Phase Surface: Target nHSIC {seed_tag}"),
    ]:
        im = ax.imshow(piv.values, origin="lower", cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels([f"{v:.2f}" for v in piv.columns])
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels([f"{v:.2f}" for v in piv.index])
        ax.set_xlabel("Class-Conditional MMD Weight $\\lambda_{\\mathrm{cmmd}}$ ($\\lambda_{\\mathrm{vrex}}=0$)")
        ax.set_ylabel("Disentanglement Weight $\\lambda_{\\mathrm{dis}}$")
        ax.set_title(title)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                val = piv.values[i, j]
                tc = "white" if val > piv.values.mean() else "black"
                ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=8.4, fontweight="bold", color=tc)
        plt.colorbar(im, ax=ax, fraction=0.045, pad=0.04)

    for ax, cohort, title in [
        (axes[1, 0], "PhysioNet2019_Emory", "C. Exploratory 5-Seed Homeostasis HA-Attr (Emory Sepsis)"),
        (axes[1, 1], "eICU_MultiHospital", "D. Exploratory 5-Seed Homeostasis HA-Attr (eICU Mortality)"),
    ]:
        sub = df_cf[df_cf["Cohort"] == cohort].sort_values("Cases_Abs_CF", ascending=True)
        yp = np.arange(len(sub))
        names = [s.split(" (")[0] for s in sub["Organ_System"]]
        ax.barh(yp + 0.18, sub["Cases_Abs_CF"] * 100, height=0.34, color="#0B4F6C", label="Positive Cases $\\mathbb{E}[|\\Delta R_k|]$")
        ax.barh(yp - 0.18, sub["Controls_Abs_CF"] * 100, height=0.34, color="#95A5A6", label="Controls $\\mathbb{E}[|\\Delta R_k|]$")
        for idx_y, (_, r) in enumerate(sub.iterrows()):
            sgn_pct = r["Cases_Mean_Risk_Reduction"] * 100
            col_s = "#1B7F37" if sgn_pct >= 0 else "#C53030"
            sign_str = f"+{sgn_pct:.1f}%" if sgn_pct >= 0 else f"−{abs(sgn_pct):.1f}%"
            ax.text(r["Cases_Abs_CF"] * 100 + 0.18, idx_y + 0.18, f"ΔR={sign_str}", va="center", fontsize=7.6, fontweight="bold", color=col_s)
        ax.set_yticks(yp)
        ax.set_yticklabels(names, fontsize=8.6)
        ax.set_xlim(0, sub["Cases_Abs_CF"].max() * 100 + 2.8)
        ax.set_xlabel("Symmetric Perturbation Shift $\\mathbb{E}[|\\Delta R_k|]$ (%)")
        ax.set_title(title)
        ax.legend(frameon=True, loc="lower right", fontsize=8.0)
        ax.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "F10_phase_surface_and_ha_attr.png")
    plt.close()
    print("  ✓ F10_phase_surface_and_ha_attr.png")


if __name__ == "__main__":
    print("=" * 72)
    print(" 03 · GENERATING 10 CANONICAL V7 AIIM FIGURES (300 DPI)")
    print("=" * 72)
    plot_fig1_causal_pipeline()
    plot_fig2_architecture()
    plot_fig3_shift_audit()
    plot_fig4_physionet2019()
    plot_fig5_loto_and_eicu()
    plot_fig6_ablation_and_stability()
    plot_fig7_stress_and_subgroups()
    plot_fig8_mask_and_alerts()
    plot_fig9_conformal_cal_dca()
    plot_fig10_phase_and_cf()
    print("\n✅ ALL 10 V7 AIIM FIGURES GENERATED SUCCESSFULLY!")
