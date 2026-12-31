# Reproducibility Guide (Code-Only Release)

This guide documents the exact computational environment, deterministic seeds, hyperparameters, and execution order to reproduce the study locally from the three open-access PhysioNet databases. All generated outputs (`.npz` tensors, `.csv` tables, `.png` figures) are written locally and ignored by `.gitignore`.

## 1. Verified Reference Environment

| Component | Exact Reference Version |
|---|---|
| Operating System | Linux (`x86_64`) |
| CPU | AMD Ryzen 9 7950X (16 cores, 32 threads) |
| GPU | NVIDIA GeForce RTX 4080 SUPER (16 GB VRAM, CUDA 13.0) |
| Python | `3.11.15` |
| PyTorch | `2.12.0+cu130` |
| NumPy / Pandas / SciPy | `2.4.6` / `2.3.3` / `1.17.1` |
| scikit-learn | `1.9.0` |
| XGBoost / LightGBM | `3.2.0` / `4.7.0` |
| Matplotlib / Seaborn / Pillow | `3.10.9` / `0.13.2` / `12.2.0` |

Create the environment via Conda or pip:

```bash
conda env create -f environment.yml
conda activate ditnet-icu
# OR:
pip install -r requirements.txt
```

## 2. Deterministic Seeds & Hyperparameters

- **Global seeds (all primary benchmarks):** `SEEDS = [42, 101, 202, 303, 404]`
- **Source train/validation splits (stratified):**
  - PhysioNet 2019 (`BIDMC <-> Emory`, `h in {4, 6, 12}`): `80% / 20%`
  - PhysioNet 2012 (`LOTO` and `P12 -> eICU`): `85% / 15%`
- **Channel & static standardization:** Estimated strictly from observed source-training entries (`M == 1`), clipped to `[-8, +8]`, `0.0` before first observation.
- **Canonical `DIT-Net` objective (V-REx disabled in primary loss):**
  - `epochs = 25`, `batch_size = 256`, `AdamW(lr=1.2e-3, weight_decay=1.5e-3)`, `CosineAnnealingLR`, grad-clip `5.0`
  - `lambda_dis = 0.08`, `lambda_cmmd = 0.12`, `lambda_vrex = 0.0`, `lambda_aux = 0.10`, `practice_drop_p = 0.5`
- **Tabular baselines (`XGBoost`, `LightGBM`, `Phys-Only` controls):** `400` trees, `max_depth = 4`, `lr = 0.04`, `subsample = 0.8`, `colsample_bytree = 0.8`, 25-round validation AUROC early stopping.
- **Bootstrap CIs:** `2,000` stratified patient resamples + `2,000` `186`-hospital-clustered resamples on five-seed mean probabilities.

## 3. Exact Execution Stages

1. **Download open PhysioNet datasets locally (never committed to git):**
   ```bash
   bash scripts/download_physionet_data.sh
   ```
   Verify folder layout matches [`data/README.md`](data/README.md).

2. **Build harmonized 48 h causal tensors + local `T0` summaries:**
   ```bash
   bash run_all.sh --stage tensors
   ```

3. **Run canonical 5-seed benchmark suite (~65–70 min on RTX 4080 SUPER):**
   ```bash
   bash run_all.sh --stage train
   ```
   Executes `src_aiim/02d_v7_complete_suite.py` (imports `src_aiim/02_run_experiments.py` and `src_aiim/models.py`), writing outputs locally under gitignored `results_aiim/tables/` and `results_aiim/cache/`.

4. **Generate figures locally (`F1`–`F10`):**
   ```bash
   bash run_all.sh --stage figures
   ```
   Executes `src_aiim/03_generate_aiim_figures.py`, saving PNGs locally under gitignored `results_aiim/figures/`.

## 4. Script Inventory

| Script | Role |
|---|---|
| `src_aiim/models.py` | Architectures (`DITNet`, `GRUD`, `TCNModel`, `TimeTransformer`), `nHSIC`, `C-MMD`, `LRConformalCalibrator`, `HA-Attr` |
| `src_aiim/01_build_causal_tensors.py` | 24-channel hourly harmonization, unit conversions, clipping, 1:K risk-set length matching |
| `src_aiim/01b_summarize_cohorts.py` | Local cohort & channel observation-rate summary builder (`T0`) |
| `src_aiim/02_run_experiments.py` | Core PyTorch training loops, standardization, tabular feature extraction, DeLong test |
| `src_aiim/02d_v7_complete_suite.py` | Full 5-seed benchmark, ablations, post-hoc probes, 80% lab dropout, mask interventions, conformal, CIs, DCA |
| `src_aiim/03_generate_aiim_figures.py` | Local figure rendering script (`F1`–`F10`) |
| `scripts/download_physionet_data.sh` | Open-access PhysioNet local downloader |
| `scripts/verify_no_patient_data.py` | Code-only & zero-data CI/pre-commit guard |

## 5. Minor Numerical Note

Small floating-point differences (`+/- 0.001–0.003` AUROC) may occur across distinct GPU architectures, CUDA/cuDNN versions, or CPU-only execution due to non-deterministic CUDA kernel reductions in `GRU` and `MultiheadAttention` backward passes.
