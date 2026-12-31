#!/usr/bin/env bash
# ==============================================================================
# run_all.sh — End-to-End Reproducible Pipeline for DIT-Net (AIIM V7)
# ==============================================================================
# Usage:
#   bash run_all.sh --stage verify     # Run zero-data & syntax audit only
#   bash run_all.sh --stage tensors    # Build harmonized 48h tensors + T0 summaries
#   bash run_all.sh --stage train      # Run canonical V7 5-seed benchmark suite
#   bash run_all.sh --stage figures    # Regenerate all 10 300-DPI figures (F1-F10)
#   bash run_all.sh --stage all        # Full pipeline (requires local PhysioNet data)
# ==============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
STAGE="all"

if [[ "${1:-}" == "--stage" && -n "${2:-}" ]]; then
    STAGE="${2}"
elif [[ -n "${1:-}" ]]; then
    STAGE="${1}"
fi

cd "${REPO_ROOT}"

case "${STAGE}" in
    verify)
        "${PYTHON_BIN}" -m py_compile src_aiim/*.py scripts/*.py
        "${PYTHON_BIN}" scripts/verify_no_patient_data.py
        ;;
    tensors)
        "${PYTHON_BIN}" src_aiim/01_build_causal_tensors.py
        "${PYTHON_BIN}" src_aiim/01b_summarize_cohorts.py
        ;;
    train)
        "${PYTHON_BIN}" src_aiim/02d_v7_complete_suite.py
        ;;
    figures)
        "${PYTHON_BIN}" src_aiim/03_generate_aiim_figures.py
        ;;
    all)
        "${PYTHON_BIN}" scripts/verify_no_patient_data.py
        "${PYTHON_BIN}" src_aiim/01_build_causal_tensors.py
        "${PYTHON_BIN}" src_aiim/01b_summarize_cohorts.py
        "${PYTHON_BIN}" src_aiim/02d_v7_complete_suite.py
        "${PYTHON_BIN}" src_aiim/03_generate_aiim_figures.py
        echo "Full DIT-Net V7 reproduction pipeline complete."
        ;;
    *)
        echo "Unknown stage: ${STAGE}. Use: verify | tensors | train | figures | all"
        exit 1
        ;;
esac
