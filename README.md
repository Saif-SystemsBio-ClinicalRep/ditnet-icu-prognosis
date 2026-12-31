# DIT-Net: Disentangled Invariant Temporal Network for Cross-Hospital ICU Prognosis

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg)](requirements.txt)
[![PyTorch 2.12](https://img.shields.io/badge/PyTorch-2.12-EE4C2C.svg)](requirements.txt)
[![Code Only](https://img.shields.io/badge/Contents-Code%20Only%20(No%20Data%20%7C%20No%20Results)-success.svg)](ETHICS.md)

Official **code-only** reproducible implementation accompanying:

> **Mohd Saif and Shakti Kumar** (2026). *DIT-Net: Characterizing the Invariance–Accuracy Trade-Off in Cross-Hospital ICU Prognosis via Disentangled Temporal Representation Learning.* Submitted to *Artificial Intelligence in Medicine* (Elsevier).

> **Strict Code-Only Policy:** This repository contains **source code, scripts, environment specifications, and documentation only**. No patient data, no output tables, no figures, and no manuscript files are included or redistributed. All outputs are regenerated locally by running the pipeline on open-access PhysioNet datasets (see [`ETHICS.md`](ETHICS.md) and [`data/README.md`](data/README.md)).

---

## Repository Structure

```text
ditnet-icu-prognosis/
├── src_aiim/
│   ├── models.py                     # DIT-Net, GRU-D(+u_phys), TCN, TimeTransformer(+u_phys), nHSIC, C-MMD, LR-CP, HA-Attr
│   ├── 01_build_causal_tensors.py    # 24-ch hourly harmonization, unit conversion, 1:K matching, causal audits
│   ├── 01b_summarize_cohorts.py      # Generates T0 cohort & per-channel observation-rate summaries locally
│   ├── 02_run_experiments.py         # Core training loops, standardization, DeLong helper, tabular features
│   ├── 02d_v7_complete_suite.py      # Canonical 5-seed benchmark, probes, dropout, mask tests, CIs, DCA
│   └── 03_generate_aiim_figures.py   # Generates figures (F1–F10) locally after training
├── scripts/
│   ├── download_physionet_data.sh    # Downloads open-access PhysioNet datasets locally (gitignored)
│   └── verify_no_patient_data.py     # CI & pre-commit guard enforcing code-only & zero-data policy
├── data/
│   └── README.md                     # Expected local folder layout (actual datasets excluded by .gitignore)
├── .github/workflows/ci.yml          # Automated syntax, code-only audit, and random-tensor smoke test
├── run_all.sh                        # Single-command stage runner
├── ETHICS.md                         # Data governance, upstream licenses, privacy policy & limitations
├── REPRODUCIBILITY.md                # Environment specs, seeds, hyperparameters & script mapping
├── CITATION.cff                      # Machine-readable citation metadata
├── requirements.txt / environment.yml
└── LICENSE                           # MIT License (code only)
```

---

## Quickstart

### 1. Clone and install dependencies
```bash
git clone https://github.com/Saif-SystemsBio-ClinicalRep/ditnet-icu-prognosis.git
cd ditnet-icu-prognosis
conda env create -f environment.yml && conda activate ditnet-icu
# Or: pip install -r requirements.txt
```

### 2. Verify repository integrity (no data required)
```bash
bash run_all.sh --stage verify
```

### 3. Download open-access PhysioNet datasets locally
```bash
bash scripts/download_physionet_data.sh
```
*(Files download strictly into gitignored `data/raw/` under their upstream PhysioNet licenses.)*

### 4. Run the reproducible pipeline locally
```bash
bash run_all.sh --stage all
```
Or run stages individually:
- `--stage tensors` — harmonizes raw EHR files into local `data/aiim_processed/*.npz` tensors and `T0` summaries
- `--stage train` — executes the 5-seed benchmark suite (~65–70 min on RTX 4080 SUPER)
- `--stage figures` — renders figures locally into gitignored `results_aiim/figures/`

See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for exact hyperparameters, seeds, and script provenance.

---

## Data & Ethics Availability

All three source databases (`challenge-2019/1.0.0`, `challenge-2012/1.0.0`, `eicu-crd-demo/2.0.1`) are publicly accessible from [PhysioNet](https://physionet.org/). This repository distributes **code only**. Read [`ETHICS.md`](ETHICS.md) before reusing or adapting this software.

---

## Citation

Click **"Cite this repository"** on GitHub (powered by [`CITATION.cff`](CITATION.cff)), or use:

```bibtex
@software{saif2026ditnet,
  author  = {Mohd, Saif and Kumar, Shakti},
  title   = {{DIT-Net}: Characterizing the Invariance-Accuracy Trade-Off in Cross-Hospital ICU Prognosis via Disentangled Temporal Representation Learning},
  year    = {2026},
  version = {7.0.0},
  url     = {https://github.com/Saif-SystemsBio-ClinicalRep/ditnet-icu-prognosis},
  license = {MIT}
}
```

## License

Original source code is licensed under the [MIT License](LICENSE). Underlying PhysioNet databases are **not** included and remain governed by their upstream licenses.
