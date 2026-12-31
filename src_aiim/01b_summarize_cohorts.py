#!/usr/bin/env python3
"""
01b_summarize_cohorts.py
========================
Reproduces aggregate cohort summary and per-channel observation-rate tables
directly from the locally harmonized causal tensors in data/aiim_processed/:
  - results_aiim/tables/T0_cohort_summary_and_shift.csv
  - results_aiim/tables/T0_channel_obs_rates.csv

Outputs contain strictly aggregate percentages and summary statistics (zero patient rows).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PROC = BASE_DIR / "data" / "aiim_processed"
TAB_DIR = BASE_DIR / "results_aiim" / "tables"
TAB_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    p19 = np.load(DATA_PROC / "physionet2019_h6.npz", allow_pickle=True)
    p12 = np.load(DATA_PROC / "physionet2012_48h.npz", allow_pickle=True)
    eicu = np.load(DATA_PROC / "eicu_demo_48h.npz", allow_pickle=True)
    channels = [str(c) for c in p19["channels"]]

    bidmc_mask = p19["domain"] == 0
    emory_mask = p19["domain"] == 1

    cohorts = [
        ("PhysioNet2019_BIDMC", p19["M"][bidmc_mask], p19["static"][bidmc_mask], p19["y"][bidmc_mask]),
        ("PhysioNet2019_Emory", p19["M"][emory_mask], p19["static"][emory_mask], p19["y"][emory_mask]),
        ("PhysioNet2012_All", p12["M"], p12["static"], p12["y"]),
        ("eICU_CRD_186Hosp", eicu["M"], eicu["static"], eicu["y"]),
    ]

    summary_rows = []
    obs_rows = []
    for name, m_arr, static_arr, y_arr in cohorts:
        n_stays = int(len(y_arr))
        n_pos = int(y_arr.sum())
        ages = static_arr[:, 0]
        male = static_arr[:, 1]
        summary_rows.append({
            "Cohort": name,
            "N": n_stays,
            "Positives": n_pos,
            "Prevalence_Pct": float(100.0 * n_pos / max(n_stays, 1)),
            "Age_Mean": float(np.nanmean(ages)),
            "Age_SD": float(np.nanstd(ages)),
            "Male_Pct": float(100.0 * np.nanmean(male)),
            "Overall_Obs_Rate_Pct": float(100.0 * m_arr.mean()),
            "Vitals_Obs_Rate_Pct": float(100.0 * m_arr[:, :, :7].mean()),
            "Labs_Obs_Rate_Pct": float(100.0 * m_arr[:, :, 7:].mean()),
        })
        ch_row = {"Cohort": name}
        for ci, ch in enumerate(channels):
            ch_row[ch] = float(100.0 * m_arr[:, :, ci].mean())
        obs_rows.append(ch_row)

    pd.DataFrame(summary_rows).to_csv(TAB_DIR / "T0_cohort_summary_and_shift.csv", index=False)
    pd.DataFrame(obs_rows).to_csv(TAB_DIR / "T0_channel_obs_rates.csv", index=False)
    print("Saved T0_cohort_summary_and_shift.csv and T0_channel_obs_rates.csv")


if __name__ == "__main__":
    main()
