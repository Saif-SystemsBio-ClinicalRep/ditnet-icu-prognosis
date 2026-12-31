# Data Directory (Intentionally Empty in Git)

**No patient-level or clinical EHR files are committed to this repository.**

All datasets used in this study are open-access, HIPAA-de-identified PhysioNet releases.
Download them directly from PhysioNet using `bash scripts/download_physionet_data.sh` (or manually)
into the layout expected by `src_aiim/01_build_causal_tensors.py`:

```text
data/
├── raw/
│   ├── physionet_2019/
│   │   ├── training_setA/        # 20,336 BIDMC .psv files
│   │   └── training_setB/        # 20,000 Emory .psv files
│   ├── physionet_2012/
│   │   ├── Outcomes-a.txt
│   │   ├── Outcomes-b.txt
│   │   ├── Outcomes-c.txt
│   │   ├── set-a/                # 4,000 ICU patient .txt files
│   │   ├── set-b/                # 4,000 ICU patient .txt files
│   │   └── set-c/                # 4,000 ICU patient .txt files
│   └── eicu_demo/
│       ├── patient.csv.gz
│       ├── diagnosis.csv.gz
│       ├── apachePatientResult.csv.gz
│       ├── vitalPeriodic.csv.gz
│       ├── vitalAperiodic.csv.gz
│       └── lab.csv.gz
└── aiim_processed/               # Created automatically by src_aiim/01_build_causal_tensors.py
    ├── physionet2019_h4.npz
    ├── physionet2019_h6.npz
    ├── physionet2019_h12.npz
    ├── physionet2012_48h.npz
    └── eicu_demo_48h.npz
```

Both `data/raw/` and `data/aiim_processed/` are permanently ignored by `.gitignore`.
See [ETHICS.md](../ETHICS.md) for upstream PhysioNet licenses and citations.
