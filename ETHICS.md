# Ethics, Data Governance, and Privacy Statement

## 1. Strict Code-Only / Zero-Data Policy

This repository contains **source code, pipeline scripts, environment specifications, and documentation only**.

It explicitly **does NOT contain, redistribute, or track**:
- Raw or processed patient-level electronic health record (EHR) files (`.psv`, `.csv.gz`, `.txt`, `.npz`, `.npy`, `.pkl`, `.pt`).
- Patient identifiers, admission IDs, hospital unit stay IDs, dates, timestamps, or clinical free text.
- Model outputs, predictions, latent embeddings, caches, generated tables (`.csv`), figures (`.png`), or manuscript files (`.pdf`, `.docx`).
- Private institutional patient data from Sanjay Gandhi Postgraduate Institute of Medical Sciences (SGPGIMS) or any other hospital.

Automated enforcement runs via `scripts/verify_no_patient_data.py` and GitHub Actions CI.

## 2. Upstream Public Data Sources and Licensing

To reproduce the experiments locally, users must download the three open-access, HIPAA-de-identified PhysioNet repositories directly from their official PhysioNet hosts under their respective terms:

| Database | Version | Official Source | Upstream License | Included in Repo? |
|---|---|---|---|---|
| PhysioNet/CinC Challenge 2019 (BIDMC Set A & Emory Set B) | v1.0.0 | https://physionet.org/content/challenge-2019/1.0.0/ | CC BY 4.0 (PhysioNet catalog); bundled `LICENSE.txt` lists ODbL v1.0 | **No** |
| PhysioNet/CinC Challenge 2012 (BIDMC / MIMIC-II, 4 ICUs) | v1.0.0 | https://physionet.org/content/challenge-2012/1.0.0/ | ODC-By v1.0 | **No** |
| eICU Collaborative Research Database Demo | v2.0.1 | https://physionet.org/content/eicu-crd-demo/2.0.1/ | ODbL v1.0 | **No** |

No credentialed or restricted-access databases are bypassed or mirrored by this repository. Users are responsible for complying with all PhysioNet data-use and citation requirements.

## 3. Human Subjects Ethics and Intended Use

- **Public Secondary Analysis:** Because the computational study analyzed exclusively open-access, HIPAA-de-identified PhysioNet databases, no new human subjects were recruited and no institutional ethics committee approval was required for the public benchmark.
- **Prospective Clinical Validation:** Any future prospective external validation involving institutional patient cohorts (e.g., at SGPGIMS, Lucknow, India) will proceed **only after formal Institutional Ethics Committee (IEC) approval** and will remain strictly outside this public repository.
- **Research-Only Disclaimer (Non-Clinical Use):** This software is intended strictly for academic research, benchmarking, and methodological reproducibility. It is **not** a cleared or approved medical device and must **not** be used directly for bedside diagnosis, triage, or treatment decisions.

## 4. Methodological Scope Notes

- Marginal split conformal prediction (`LR-CP` and `Standard CP`) should be audited for positive-class (`Y = 1`) coverage separately from marginal coverage; class-conditional (Mondrian) calibration is advisable before safety-critical clinical use.
- Homeostasis-Anchored Organ Perturbation Attribution (`HA-Attr`) measures marginal baseline-contrast sensitivity rather than causal `do`-calculus effects.

## 5. Generative AI Disclosure

Generative AI tools assisted with software refactoring and documentation drafting. All mathematical formulations, experimental implementations, statistical analyses, and safety checks were independently verified by the author.

## 6. Reporting Privacy or Security Issues

If you suspect any unintended file or security issue in this repository, please open a GitHub issue on `https://github.com/Saif-SystemsBio-ClinicalRep/ditnet-icu-prognosis/issues` immediately without republishing any suspected content.
