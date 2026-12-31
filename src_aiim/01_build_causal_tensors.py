#!/usr/bin/env python3
"""
01_build_causal_tensors.py
==========================
Builds strictly causal, leak-free, unit-harmonized longitudinal ICU tensors
(X_raw, X_last, M, Delta, static, meta) across three independent PhysioNet
clinical databases:
  1. PhysioNet/CinC Challenge 2019 (N = 40,336; BIDMC SetA vs Emory SetB)
     - Strictly causal pre-onset horizons h in {4, 6, 12} hours prior to
       first SepsisLabel==1, with length-matched control observation cutoffs
       so sequence length has zero correlation with outcome.
  2. PhysioNet/CinC Challenge 2012 (N = 12,000; 4 ICU unit types, sets a/b/c)
     - First 48h hourly physiological tensor + SAPS-I, SOFA, In-hospital death.
  3. eICU-CRD Demo v2.0.1 (N = 2,520; 186 US hospitals)
     - First 48h hourly tensor on the exact same 24 clinical channels +
       APACHE IV/IVa + hospital mortality + sepsis indicator.

Produces compressed .npz archives under data/aiim_processed/ and
summary audit CSVs under results_aiim/tables/.
"""

from __future__ import annotations

import glob
import os
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW = BASE_DIR / "data" / "raw"
OUT_DIR = BASE_DIR / "data" / "aiim_processed"
TAB_DIR = BASE_DIR / "results_aiim" / "tables"

OUT_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

N_JOBS = min(28, os.cpu_count() or 8)
T_MAX = 48
RANDOM_STATE = 42

# Exact 24 harmonized longitudinal clinical channels across 2019, 2012, and eICU
CHANNELS: List[str] = [
    "HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp",
    "FiO2", "pH", "PaCO2", "HCO3", "AST", "BUN", "ALP",
    "Creatinine", "Glucose", "Lactate", "Magnesium",
    "Potassium", "Bilirubin", "Hct", "WBC", "Platelets", "TroponinI",
]
C_DIM = len(CHANNELS)
CH_IDX = {c: i for i, c in enumerate(CHANNELS)}

# Physiological plausibility bounds (clips extreme sensor artifacts consistently)
CLIP_BOUNDS: Dict[str, Tuple[float, float]] = {
    "HR": (20.0, 240.0),
    "O2Sat": (40.0, 100.0),
    "Temp": (30.0, 43.0),
    "SBP": (30.0, 260.0),
    "MAP": (20.0, 200.0),
    "DBP": (15.0, 180.0),
    "Resp": (4.0, 60.0),
    "FiO2": (0.21, 1.0),
    "pH": (6.8, 7.8),
    "PaCO2": (10.0, 120.0),
    "HCO3": (5.0, 55.0),
    "AST": (1.0, 5000.0),
    "BUN": (1.0, 200.0),
    "ALP": (5.0, 2000.0),
    "Creatinine": (0.1, 20.0),
    "Glucose": (20.0, 1000.0),
    "Lactate": (0.2, 30.0),
    "Magnesium": (0.4, 8.0),
    "Potassium": (1.5, 9.0),
    "Bilirubin": (0.1, 60.0),
    "Hct": (10.0, 65.0),
    "WBC": (0.1, 150.0),
    "Platelets": (5.0, 1200.0),
    "TroponinI": (0.0, 100.0),
}


def compute_causal_arrays(
    grid: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Given raw [T, C] float32 grid (NaN for unobserved):
      - Clips extreme sensor artifacts to physiological bounds
      - Computes binary observation mask M [T, C]
      - Computes causal forward-filled X_last [T, C] (NaN prior to first obs)
      - Computes elapsed hours since previous observation Delta [T, C]
    """
    T, C = grid.shape
    X_raw = grid.copy().astype(np.float32)

    for c_name, idx in CH_IDX.items():
        lo, hi = CLIP_BOUNDS[c_name]
        col = X_raw[:, idx]
        valid = ~np.isnan(col)
        col[valid] = np.clip(col[valid], lo, hi)
        X_raw[:, idx] = col

    M = (~np.isnan(X_raw)).astype(np.uint8)
    X_last = X_raw.copy()
    Delta = np.zeros((T, C), dtype=np.float32)

    for c in range(C):
        last_val = np.nan
        for t in range(T):
            if t == 0:
                Delta[t, c] = 0.0
            else:
                Delta[t, c] = 1.0 if M[t - 1, c] == 1 else (Delta[t - 1, c] + 1.0)
            if M[t, c] == 1:
                last_val = X_raw[t, c]
            else:
                X_last[t, c] = last_val

    return X_raw, X_last, M, Delta


# ─── 1. PHYSIONET 2019 ──────────────────────────────────────────────────────────

P19_COL_MAP = {
    "HR": "HR",
    "O2Sat": "O2Sat",
    "Temp": "Temp",
    "SBP": "SBP",
    "MAP": "MAP",
    "DBP": "DBP",
    "Resp": "Resp",
    "FiO2": "FiO2",
    "pH": "pH",
    "PaCO2": "PaCO2",
    "HCO3": "HCO3",
    "AST": "AST",
    "BUN": "BUN",
    "Alkalinephos": "ALP",
    "Creatinine": "Creatinine",
    "Glucose": "Glucose",
    "Lactate": "Lactate",
    "Magnesium": "Magnesium",
    "Potassium": "Potassium",
    "Bilirubin_total": "Bilirubin",
    "Hct": "Hct",
    "WBC": "WBC",
    "Platelets": "Platelets",
    "TroponinI": "TroponinI",
}


def _scan_p19_meta(fpath: str, hospital_id: int) -> Dict:
    df = pd.read_csv(fpath, sep="|", usecols=["ICULOS", "SepsisLabel", "Age", "Gender"])
    n_rows = len(df)
    has_sepsis = int(df["SepsisLabel"].max() == 1)
    onset_row = int(np.argmax(df["SepsisLabel"].values == 1)) if has_sepsis else -1
    age = float(df["Age"].dropna().iloc[0]) if df["Age"].notna().any() else 60.0
    gender = float(df["Gender"].dropna().iloc[0]) if df["Gender"].notna().any() else 0.5
    return {
        "path": fpath,
        "pid": Path(fpath).stem,
        "hospital_id": hospital_id,
        "n_rows": n_rows,
        "has_sepsis": has_sepsis,
        "onset_row": onset_row,  # 0-based index of first SepsisLabel == 1
        "age": age,
        "gender": gender,
    }


def _extract_p19_window(rec: Dict, end_row: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract strictly causal window ending at `end_row` (exclusive of onset_row),
    right-aligned into [T_MAX, C_DIM] so t = T_MAX - 1 is the prediction hour.
    """
    df = pd.read_csv(rec["path"], sep="|")
    start_row = max(0, end_row - T_MAX)
    sub = df.iloc[start_row:end_row]
    L = len(sub)

    grid = np.full((T_MAX, C_DIM), np.nan, dtype=np.float32)
    offset = T_MAX - L

    for src_col, tgt_col in P19_COL_MAP.items():
        if src_col in sub.columns:
            vals = pd.to_numeric(sub[src_col], errors="coerce").values.astype(np.float32)
            if src_col == "FiO2":
                # Normalize percentages > 1.5 if any exist
                gt = vals > 1.5
                vals[gt] = vals[gt] / 100.0
            grid[offset:, CH_IDX[tgt_col]] = vals

    # Fallback SaO2 into O2Sat if O2Sat missing
    if "SaO2" in sub.columns:
        sao2 = pd.to_numeric(sub["SaO2"], errors="coerce").values.astype(np.float32)
        o2_col = grid[offset:, CH_IDX["O2Sat"]]
        fill_mask = np.isnan(o2_col) & (~np.isnan(sao2))
        o2_col[fill_mask] = sao2[fill_mask]
        grid[offset:, CH_IDX["O2Sat"]] = o2_col

    return compute_causal_arrays(grid)


def build_physionet_2019(horizons: Tuple[int, ...] = (6, 4, 12)) -> None:
    print("\n[1/3] Building PhysioNet 2019 Causal Tensors (SetA=BIDMC, SetB=Emory)...")
    setA_files = sorted(glob.glob(str(DATA_RAW / "physionet_2019" / "training_setA" / "*.psv")))
    setB_files = sorted(glob.glob(str(DATA_RAW / "physionet_2019" / "training_setB" / "*.psv")))

    tasks = [(f, 0) for f in setA_files] + [(f, 1) for f in setB_files]
    meta_list = Parallel(n_jobs=N_JOBS, backend="loky", batch_size=256)(
        delayed(_scan_p19_meta)(f, h) for f, h in tasks
    )
    meta_df = pd.DataFrame(meta_list)
    print(f"  Scanned {len(meta_df):,} patients (SetA={(meta_df['hospital_id']==0).sum():,}, "
          f"SetB={(meta_df['hospital_id']==1).sum():,})")

    rng = np.random.RandomState(RANDOM_STATE)
    audit_rows = []

    for h in horizons:
        min_obs = 6  # require at least 6h of causal pre-onset history
        # Cases: onset_row >= h + min_obs so end_row = onset_row - h >= min_obs
        selected_records = []

        for hosp_id, hosp_name, match_k in [(0, "BIDMC_SetA", 6), (1, "Emory_SetB", 10)]:
            sub = meta_df[meta_df["hospital_id"] == hosp_id].copy()
            cases = sub[(sub["has_sepsis"] == 1) & (sub["onset_row"] >= h + min_obs)].copy()
            cases["end_row"] = cases["onset_row"] - h
            cases["target_obs"] = np.minimum(cases["end_row"], T_MAX)
            cases["y"] = 1

            # Risk-set 1:K exact observation-length matching (zero obs_len leakage)
            # Process largest target_obs first so >=48h controls are allocated properly
            ctrls = sub[(sub["has_sepsis"] == 0) & (sub["n_rows"] >= min_obs)].copy()
            ctrls_shuffled = ctrls.sample(frac=1.0, random_state=RANDOM_STATE + hosp_id + h).reset_index(drop=True)
            used_ctrl = np.zeros(len(ctrls_shuffled), dtype=bool)
            ctrl_n_rows = ctrls_shuffled["n_rows"].values

            matched_ctrl_indices = []
            matched_ctrl_end_rows = []
            cases_sorted = cases.sort_values("target_obs", ascending=False)

            for _, crow in cases_sorted.iterrows():
                t_obs = int(crow["target_obs"])
                c_end = int(crow["end_row"])
                eligible = np.where((~used_ctrl) & (ctrl_n_rows >= t_obs))[0]
                if len(eligible) == 0:
                    continue
                take = eligible[:match_k]
                used_ctrl[take] = True
                for idx in take:
                    matched_ctrl_indices.append(int(idx))
                    n_r = int(ctrl_n_rows[idx])
                    if t_obs == T_MAX:
                        # Pick causal window ending at min(c_end, n_r) >= 48
                        end_c = int(min(c_end, n_r))
                        if end_c < T_MAX:
                            end_c = T_MAX
                        matched_ctrl_end_rows.append(end_c)
                    else:
                        matched_ctrl_end_rows.append(t_obs)

            ctrls_matched = ctrls_shuffled.iloc[matched_ctrl_indices].copy()
            ctrls_matched["end_row"] = matched_ctrl_end_rows
            ctrls_matched["target_obs"] = np.minimum(ctrls_matched["end_row"], T_MAX)
            ctrls_matched["y"] = 0

            combined_h = pd.concat([cases, ctrls_matched], ignore_index=True)
            combined_h["obs_len"] = np.minimum(combined_h["end_row"], T_MAX)
            selected_records.append(combined_h)

            # Verify zero length leakage
            corr_len = np.corrcoef(combined_h["obs_len"].values, combined_h["y"].values)[0, 1]
            corr_end = np.corrcoef(combined_h["end_row"].values, combined_h["y"].values)[0, 1]
            print(f"  Horizon h={h}h | {hosp_name}: N={len(combined_h):,} "
                  f"(cases={len(cases):,}, prev={cases.shape[0]/len(combined_h)*100:.2f}%) | "
                  f"corr(obs_len,y)={corr_len:.4f}, corr(end_row,y)={corr_end:.4f}")

            audit_rows.append({
                "Database": "PhysioNet_2019",
                "Hospital": hosp_name,
                "Horizon_h": h,
                "N_Total_Raw": len(sub),
                "N_Cases_Raw": int((sub["has_sepsis"] == 1).sum()),
                "N_Excluded_EarlyOnset": int(((sub["has_sepsis"] == 1) & (sub["onset_row"] < h + min_obs)).sum()),
                "N_Included": len(combined_h),
                "N_Cases_Included": len(cases),
                "Prevalence_Pct": cases.shape[0] / len(combined_h) * 100.0,
                "Corr_ObsLen_Y": float(corr_len),
                "Corr_EndRow_Y": float(corr_end),
            })

        full_h = pd.concat(selected_records, ignore_index=True)
        recs_dict = full_h.to_dict("records")
        tensors = Parallel(n_jobs=N_JOBS, backend="loky", batch_size=256)(
            delayed(_extract_p19_window)(r, int(r["end_row"])) for r in recs_dict
        )

        X_raw = np.stack([t[0] for t in tensors], axis=0)
        X_last = np.stack([t[1] for t in tensors], axis=0)
        M = np.stack([t[2] for t in tensors], axis=0)
        Delta = np.stack([t[3] for t in tensors], axis=0)

        static = full_h[["age", "gender"]].values.astype(np.float32)
        y = full_h["y"].values.astype(np.int64)
        domain = full_h["hospital_id"].values.astype(np.int64)
        obs_len = full_h["obs_len"].values.astype(np.int64)
        pids = full_h["pid"].values

        out_path = OUT_DIR / f"physionet2019_h{h}.npz"
        np.savez_compressed(
            out_path,
            X_raw=X_raw,
            X_last=X_last,
            M=M,
            Delta=Delta,
            static=static,
            y=y,
            domain=domain,
            obs_len=obs_len,
            pids=pids,
            channels=np.array(CHANNELS),
        )
        print(f"  Saved {out_path.name}: X_raw={X_raw.shape}, size={out_path.stat().st_size/1e6:.1f} MB")

    pd.DataFrame(audit_rows).to_csv(TAB_DIR / "T0_physionet2019_causal_audit.csv", index=False)


# ─── 2. PHYSIONET 2012 ──────────────────────────────────────────────────────────

P12_PARAM_MAP = {
    "HR": "HR",
    "SaO2": "O2Sat",
    "Temp": "Temp",
    "SysABP": "SBP",
    "NISysABP": "SBP",
    "MAP": "MAP",
    "NIMAP": "MAP",
    "DiasABP": "DBP",
    "NIDiasABP": "DBP",
    "RespRate": "Resp",
    "FiO2": "FiO2",
    "pH": "pH",
    "PaCO2": "PaCO2",
    "HCO3": "HCO3",
    "AST": "AST",
    "BUN": "BUN",
    "ALP": "ALP",
    "Creatinine": "Creatinine",
    "Glucose": "Glucose",
    "Lactate": "Lactate",
    "Mg": "Magnesium",
    "K": "Potassium",
    "Bilirubin": "Bilirubin",
    "HCT": "Hct",
    "WBC": "WBC",
    "Platelets": "Platelets",
    "TroponinI": "TroponinI",
}


def _parse_p12_patient(fpath: str, split_id: int) -> Dict:
    df = pd.read_csv(fpath)
    # Parse HH:MM into integer hour 0..47
    parts = df["Time"].astype(str).str.split(":", expand=True)
    mins = parts[0].astype(int) * 60 + parts[1].astype(int)
    hours = np.clip(mins // 60, 0, T_MAX - 1)
    df["Hour"] = hours.values

    # Static descriptors
    def _get_static(pname: str, default: float) -> float:
        sub = df.loc[df["Parameter"] == pname, "Value"]
        sub = sub[sub >= 0]
        return float(sub.iloc[0]) if len(sub) > 0 else default

    rec_id = int(Path(fpath).stem)
    age = _get_static("Age", 64.0)
    gender = _get_static("Gender", 0.5)
    icu_type = int(_get_static("ICUType", 3.0))  # 1:CCU, 2:CSRU, 3:MICU, 4:SICU

    # Fill raw [48, 24] grid (if invasive + non-invasive both exist in same hour, invasive overwrites last)
    grid = np.full((T_MAX, C_DIM), np.nan, dtype=np.float32)
    # Order so non-invasive runs before invasive
    ordered_params = [
        ("NISysABP", "SBP"), ("SysABP", "SBP"),
        ("NIMAP", "MAP"), ("MAP", "MAP"),
        ("NIDiasABP", "DBP"), ("DiasABP", "DBP"),
    ]
    special_src = {p[0] for p in ordered_params}

    for src, tgt in ordered_params:
        sub = df[(df["Parameter"] == src) & (df["Value"] > 0)]
        if len(sub):
            hr_vals = sub.groupby("Hour")["Value"].mean()
            for h, val in hr_vals.items():
                grid[int(h), CH_IDX[tgt]] = float(val)

    for src, tgt in P12_PARAM_MAP.items():
        if src in special_src:
            continue
        sub = df[(df["Parameter"] == src) & (df["Value"] >= 0)]
        if len(sub):
            hr_vals = sub.groupby("Hour")["Value"].mean()
            for h, val in hr_vals.items():
                val_f = float(val)
                if src == "FiO2" and val_f > 1.5:
                    val_f /= 100.0
                grid[int(h), CH_IDX[tgt]] = val_f

    X_raw, X_last, M, Delta = compute_causal_arrays(grid)
    return {
        "RecordID": rec_id,
        "split_id": split_id,
        "icu_type": icu_type,
        "age": age,
        "gender": gender,
        "X_raw": X_raw,
        "X_last": X_last,
        "M": M,
        "Delta": Delta,
    }


def build_physionet_2012() -> None:
    print("\n[2/3] Building PhysioNet 2012 Tensors (N=12,000 across sets a/b/c & 4 ICUs)...")
    p12_dir = DATA_RAW / "physionet_2012"
    outcomes = []
    file_tasks = []

    for split_id, split_name in enumerate(["a", "b", "c"]):
        out_df = pd.read_csv(p12_dir / f"Outcomes-{split_name}.txt")
        out_df["split_id"] = split_id
        outcomes.append(out_df)
        for rid in out_df["RecordID"].values:
            fp = p12_dir / f"set-{split_name}" / f"{rid}.txt"
            if fp.exists():
                file_tasks.append((str(fp), split_id))

    out_all = pd.concat(outcomes, ignore_index=True)
    out_map = out_all.set_index("RecordID").to_dict("index")

    parsed = Parallel(n_jobs=N_JOBS, backend="loky", batch_size=128)(
        delayed(_parse_p12_patient)(fp, sid) for fp, sid in file_tasks
    )

    X_raw = np.stack([p["X_raw"] for p in parsed], axis=0)
    X_last = np.stack([p["X_last"] for p in parsed], axis=0)
    M = np.stack([p["M"] for p in parsed], axis=0)
    Delta = np.stack([p["Delta"] for p in parsed], axis=0)

    static = np.array([[p["age"], p["gender"]] for p in parsed], dtype=np.float32)
    icu_type = np.array([p["icu_type"] for p in parsed], dtype=np.int64)
    split_id = np.array([p["split_id"] for p in parsed], dtype=np.int64)
    pids = np.array([p["RecordID"] for p in parsed], dtype=np.int64)

    y = np.array([int(out_map[pid]["In-hospital_death"]) for pid in pids], dtype=np.int64)
    saps1 = np.array([float(out_map[pid]["SAPS-I"]) for pid in pids], dtype=np.float32)
    sofa = np.array([float(out_map[pid]["SOFA"]) for pid in pids], dtype=np.float32)
    los = np.array([float(out_map[pid]["Length_of_stay"]) for pid in pids], dtype=np.float32)

    out_path = OUT_DIR / "physionet2012_48h.npz"
    np.savez_compressed(
        out_path,
        X_raw=X_raw,
        X_last=X_last,
        M=M,
        Delta=Delta,
        static=static,
        y=y,
        icu_type=icu_type,
        split_id=split_id,
        saps1=saps1,
        sofa=sofa,
        los=los,
        pids=pids,
        channels=np.array(CHANNELS),
    )
    print(f"  Saved {out_path.name}: N={len(y):,}, deaths={y.sum():,} ({y.mean()*100:.2f}%), "
          f"size={out_path.stat().st_size/1e6:.1f} MB")

    # Summary table by ICUType
    icu_names = {1: "Coronary_Care", 2: "Cardiac_Surgery", 3: "Medical_ICU", 4: "Surgical_ICU"}
    rows = []
    for k, name in icu_names.items():
        mask = icu_type == k
        rows.append({
            "ICUType_ID": k,
            "ICUType": name,
            "N": int(mask.sum()),
            "Deaths": int(y[mask].sum()),
            "Mortality_Pct": float(y[mask].mean() * 100.0),
            "SOFA_Mean": float(np.where(sofa[mask] >= 0, sofa[mask], np.nanmean(sofa[mask][sofa[mask]>=0])).mean()),
        })
    pd.DataFrame(rows).to_csv(TAB_DIR / "T0_physionet2012_icu_audit.csv", index=False)


# ─── 3. eICU-CRD DEMO v2.0.1 ────────────────────────────────────────────────────

EICU_LAB_MAP = {
    "O2 Sat (%)": "O2Sat",
    "FiO2": "FiO2",
    "pH": "pH",
    "paCO2": "PaCO2",
    "HCO3": "HCO3",
    "bicarbonate": "HCO3",
    "AST (SGOT)": "AST",
    "BUN": "BUN",
    "alkaline phos.": "ALP",
    "creatinine": "Creatinine",
    "bedside glucose": "Glucose",
    "glucose": "Glucose",
    "lactate": "Lactate",
    "magnesium": "Magnesium",
    "potassium": "Potassium",
    "total bilirubin": "Bilirubin",
    "Hct": "Hct",
    "WBC x 1000": "WBC",
    "platelets x 1000": "Platelets",
    "troponin - I": "TroponinI",
}


def build_eicu_demo() -> None:
    eicu_dir = DATA_RAW / "eicu_demo"
    vp_path = eicu_dir / "vitalPeriodic.csv.gz"
    va_path = eicu_dir / "vitalAperiodic.csv.gz"
    if not vp_path.exists() or vp_path.stat().st_size < 15_000_000:
        print("\n[3/3] eICU Demo vitalPeriodic.csv.gz still downloading or incomplete — skipping for now.")
        return

    print("\n[3/3] Building eICU-CRD Multi-Hospital Tensors (first 48h)...")
    pt = pd.read_csv(eicu_dir / "patient.csv.gz")
    pt = pt[pt["hospitaldischargestatus"].isin(["Alive", "Expired"])].copy()
    pt["y"] = (pt["hospitaldischargestatus"] == "Expired").astype(int)

    # Parse age ("> 89" -> 91.5)
    age_str = pt["age"].astype(str).replace({"> 89": "91.5"})
    pt["age_num"] = pd.to_numeric(age_str, errors="coerce").fillna(64.0)
    pt["gender_num"] = (pt["gender"] == "Male").astype(float)

    # Sepsis diagnosis indicator
    diag = pd.read_csv(eicu_dir / "diagnosis.csv.gz")
    sepsis_ids = set(
        diag[diag["diagnosisstring"].str.contains("sepsis|septic", case=False, na=False)][
            "patientunitstayid"
        ].unique()
    )
    pt["is_sepsis"] = pt["patientunitstayid"].isin(sepsis_ids).astype(int)

    # APACHE IVa mortality probability
    ap = pd.read_csv(eicu_dir / "apachePatientResult.csv.gz")
    ap_iva = ap[ap["apacheversion"] == "IVa"].set_index("patientunitstayid")[
        ["apachescore", "predictedhospitalmortality"]
    ].to_dict("index")

    stay_ids = pt["patientunitstayid"].values
    stay_to_idx = {sid: i for i, sid in enumerate(stay_ids)}
    N = len(stay_ids)

    grids = np.full((N, T_MAX, C_DIM), np.nan, dtype=np.float32)

    # ── vitalAperiodic (non-invasive BP first) ──
    if va_path.exists() and va_path.stat().st_size > 100_000:
        va = pd.read_csv(
            va_path,
            usecols=[
                "patientunitstayid", "observationoffset",
                "noninvasivesystolic", "noninvasivediastolic", "noninvasivemean",
            ],
        )
        va = va[(va["observationoffset"] >= 0) & (va["observationoffset"] < T_MAX * 60)]
        va["hour"] = (va["observationoffset"] // 60).astype(int)
        va = va[va["patientunitstayid"].isin(stay_to_idx)]
        va_agg = va.groupby(["patientunitstayid", "hour"], as_index=False).mean()
        for row in va_agg.itertuples(index=False):
            i = stay_to_idx[row.patientunitstayid]
            h = int(row.hour)
            if not np.isnan(row.noninvasivesystolic):
                grids[i, h, CH_IDX["SBP"]] = row.noninvasivesystolic
            if not np.isnan(row.noninvasivediastolic):
                grids[i, h, CH_IDX["DBP"]] = row.noninvasivediastolic
            if not np.isnan(row.noninvasivemean):
                grids[i, h, CH_IDX["MAP"]] = row.noninvasivemean

    # ── vitalPeriodic ──
    vp = pd.read_csv(
        vp_path,
        usecols=[
            "patientunitstayid", "observationoffset",
            "temperature", "sao2", "heartrate", "respiration",
            "systemicsystolic", "systemicdiastolic", "systemicmean",
        ],
    )
    vp = vp[(vp["observationoffset"] >= 0) & (vp["observationoffset"] < T_MAX * 60)]
    vp["hour"] = (vp["observationoffset"] // 60).astype(int)
    vp = vp[vp["patientunitstayid"].isin(stay_to_idx)]
    vp_agg = vp.groupby(["patientunitstayid", "hour"], as_index=False).mean()
    vp_map = {
        "temperature": "Temp",
        "sao2": "O2Sat",
        "heartrate": "HR",
        "respiration": "Resp",
        "systemicsystolic": "SBP",
        "systemicdiastolic": "DBP",
        "systemicmean": "MAP",
    }
    for row in vp_agg.itertuples(index=False):
        i = stay_to_idx[row.patientunitstayid]
        h = int(row.hour)
        for src_col, tgt_col in vp_map.items():
            val = getattr(row, src_col)
            if not np.isnan(val):
                # Convert Fahrenheit if > 50
                if src_col == "temperature" and val > 50.0:
                    val = (val - 32.0) * 5.0 / 9.0
                grids[i, h, CH_IDX[tgt_col]] = val

    # ── lab.csv.gz ──
    lab = pd.read_csv(
        eicu_dir / "lab.csv.gz",
        usecols=["patientunitstayid", "labresultoffset", "labname", "labresult"],
    )
    lab = lab[(lab["labresultoffset"] >= 0) & (lab["labresultoffset"] < T_MAX * 60)]
    lab = lab[lab["labname"].isin(EICU_LAB_MAP) & lab["patientunitstayid"].isin(stay_to_idx)]
    lab["hour"] = (lab["labresultoffset"] // 60).astype(int)
    lab["channel"] = lab["labname"].map(EICU_LAB_MAP)
    lab["labresult"] = pd.to_numeric(lab["labresult"], errors="coerce")
    lab = lab.dropna(subset=["labresult"])
    lab_agg = lab.groupby(["patientunitstayid", "hour", "channel"], as_index=False)["labresult"].mean()

    for row in lab_agg.itertuples(index=False):
        i = stay_to_idx[row.patientunitstayid]
        h = int(row.hour)
        val = float(row.labresult)
        if row.channel == "FiO2" and val > 1.5:
            val /= 100.0
        grids[i, h, CH_IDX[row.channel]] = val

    # Compute causal arrays across all patients
    res = Parallel(n_jobs=N_JOBS, backend="loky", batch_size=64)(
        delayed(compute_causal_arrays)(grids[i]) for i in range(N)
    )
    X_raw = np.stack([r[0] for r in res], axis=0)
    X_last = np.stack([r[1] for r in res], axis=0)
    M = np.stack([r[2] for r in res], axis=0)
    Delta = np.stack([r[3] for r in res], axis=0)

    static = pt[["age_num", "gender_num"]].values.astype(np.float32)
    y = pt["y"].values.astype(np.int64)
    hospital_id = pt["hospitalid"].values.astype(np.int64)
    is_sepsis = pt["is_sepsis"].values.astype(np.int64)
    apache_prob = np.array(
        [ap_iva.get(sid, {}).get("predictedhospitalmortality", np.nan) for sid in stay_ids],
        dtype=np.float32,
    )
    apache_score = np.array(
        [ap_iva.get(sid, {}).get("apachescore", np.nan) for sid in stay_ids],
        dtype=np.float32,
    )

    out_path = OUT_DIR / "eicu_demo_48h.npz"
    np.savez_compressed(
        out_path,
        X_raw=X_raw,
        X_last=X_last,
        M=M,
        Delta=Delta,
        static=static,
        y=y,
        hospital_id=hospital_id,
        is_sepsis=is_sepsis,
        apache_prob=apache_prob,
        apache_score=apache_score,
        pids=stay_ids,
        channels=np.array(CHANNELS),
    )
    print(f"  Saved {out_path.name}: N={N:,} across {pt['hospitalid'].nunique()} hospitals, "
          f"deaths={y.sum()} ({y.mean()*100:.2f}%), sepsis={is_sepsis.sum()}")


if __name__ == "__main__":
    print("=" * 72)
    print(" 01 · CAUSAL MULTI-DATABASE TENSOR HARMONIZATION")
    print("=" * 72)
    build_physionet_2019(horizons=(6, 4, 12))
    build_physionet_2012()
    build_eicu_demo()
    print("\n✅ CAUSAL TENSOR BUILD COMPLETE")
