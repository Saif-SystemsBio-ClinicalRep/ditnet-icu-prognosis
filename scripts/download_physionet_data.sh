#!/usr/bin/env bash
# ==============================================================================
# download_physionet_data.sh
# ==============================================================================
# Helper script for users to download the three open-access, HIPAA-de-identified
# PhysioNet databases locally from their official PhysioNet endpoints.
#
# IMPORTANT:
#   - No patient data are stored in this GitHub repository.
#   - Downloaded files remain under data/raw/, which is permanently gitignored.
#   - Upstream PhysioNet licenses apply:
#       * PhysioNet/CinC Challenge 2019 v1.0.0: CC BY 4.0 / bundled ODbL v1.0
#       * PhysioNet/CinC Challenge 2012 v1.0.0: ODC-By v1.0
#       * eICU-CRD Demo v2.0.1:                 ODbL v1.0
#
# Usage:
#   bash scripts/download_physionet_data.sh
# ==============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW_DIR="${REPO_ROOT}/data/raw"

mkdir -p "${RAW_DIR}/physionet_2019" "${RAW_DIR}/physionet_2012" "${RAW_DIR}/eicu_demo"

echo "========================================================================"
echo " Open-Access PhysioNet Downloader (Local Only — Gitignored)"
echo " Target directory: ${RAW_DIR}"
echo "========================================================================"
echo "Please review upstream PhysioNet licenses at https://physionet.org/"
echo "before using these datasets for research."
echo ""

# 1. PhysioNet/CinC Challenge 2019 (training_setA & training_setB)
echo "[1/3] Downloading PhysioNet/CinC Challenge 2019 v1.0.0..."
for subset in training_setA training_setB; do
    if [ ! -d "${RAW_DIR}/physionet_2019/${subset}" ] || [ -z "$(ls -A "${RAW_DIR}/physionet_2019/${subset}" 2>/dev/null || true)" ]; then
        wget -r -N -c -np -nH --cut-dirs=4 --reject "index.html*" \
            -P "${RAW_DIR}/physionet_2019" \
            "https://physionet.org/files/challenge-2019/1.0.0/training/${subset}/"
    else
        echo "  Already present: physionet_2019/${subset}"
    fi
done

# 2. PhysioNet/CinC Challenge 2012 (set-a, set-b, set-c + Outcomes-*.txt)
echo "[2/3] Downloading PhysioNet/CinC Challenge 2012 v1.0.0..."
for f in Outcomes-a.txt Outcomes-b.txt Outcomes-c.txt set-a.tar.gz set-b.tar.gz set-c.tar.gz; do
    if [ ! -f "${RAW_DIR}/physionet_2012/${f}" ]; then
        wget -c -O "${RAW_DIR}/physionet_2012/${f}" \
            "https://physionet.org/files/challenge-2012/1.0.0/${f}"
    fi
done
for s in set-a set-b set-c; do
    if [ ! -d "${RAW_DIR}/physionet_2012/${s}" ]; then
        tar -xzf "${RAW_DIR}/physionet_2012/${s}.tar.gz" -C "${RAW_DIR}/physionet_2012"
    fi
done

# 3. eICU-CRD Demo v2.0.1 (required tables only)
echo "[3/3] Downloading eICU-CRD Demo v2.0.1 required tables..."
for f in patient.csv.gz diagnosis.csv.gz apachePatientResult.csv.gz vitalPeriodic.csv.gz vitalAperiodic.csv.gz lab.csv.gz; do
    if [ ! -f "${RAW_DIR}/eicu_demo/${f}" ]; then
        wget -c -O "${RAW_DIR}/eicu_demo/${f}" \
            "https://physionet.org/files/eicu-crd-demo/2.0.1/${f}"
    fi
done

echo ""
echo "Download complete. Verify expected layout in data/README.md, then run:"
echo "  bash run_all.sh --stage tensors"
