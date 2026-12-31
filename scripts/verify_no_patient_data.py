#!/usr/bin/env python3
"""
verify_no_patient_data.py
=========================
Pre-commit and CI safety guard enforcing a strict CODE-ONLY, ZERO-DATA policy.
Blocks patient-level EHR files, generated tables/CSVs, figures/images, papers/PDFs,
model caches, secrets, and hardcoded local paths.

Exits non-zero if any violation is detected.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_EXTS = {
    # Datasets & binaries
    ".psv", ".edf", ".mat", ".parquet", ".feather", ".hdf5", ".h5",
    ".npz", ".npy", ".pkl", ".pickle", ".joblib", ".pt", ".pth",
    ".ckpt", ".onnx", ".gz", ".zip", ".tar", ".tgz", ".pem", ".key",
    # Results, tables & spreadsheets
    ".csv", ".tsv", ".xlsx", ".xls",
    # Figures & images
    ".png", ".jpg", ".jpeg", ".svg", ".tif", ".tiff", ".eps",
    # Manuscripts & papers
    ".pdf", ".doc", ".docx", ".odt", ".rtf",
}

SECRET_PATTERNS = [
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----"),
]

LOCAL_PATH_PATTERN = re.compile(r"(/home/[A-Za-z0-9_.-]+/|/Users/[A-Za-z0-9_.-]+/)")


def tracked_or_repo_files() -> list[Path]:
    """Check git-tracked files if inside a git repo; otherwise walk repo excluding .git/ and data/."""
    try:
        out = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "ls-files"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        files = [REPO_ROOT / line.strip() for line in out.splitlines() if line.strip()]
        if files:
            return files
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass

    result = []
    for p in REPO_ROOT.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(REPO_ROOT)
        parts = rel.parts
        if parts[0] in {".git", "__pycache__"}:
            continue
        if parts[0] == "data" and rel.as_posix() != "data/README.md":
            continue
        result.append(p)
    return result


def main() -> int:
    violations: list[str] = []
    files = tracked_or_repo_files()

    for path in files:
        if not path.exists():
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        suffix = path.suffix.lower()

        if suffix in FORBIDDEN_EXTS:
            violations.append(f"[FORBIDDEN EXT] {rel}")
            continue

        if rel.startswith("data/") and rel != "data/README.md":
            violations.append(f"[DATA DIR FILE] {rel}")
            continue

        if rel.startswith(("results_aiim/", "results/")):
            violations.append(f"[RESULTS DIR FILE] {rel}")
            continue

        if suffix in {".py", ".sh", ".md", ".yml", ".yaml", ".cff", ".txt"}:
            content = path.read_text(encoding="utf-8", errors="ignore")
            for pat in SECRET_PATTERNS:
                if pat.search(content):
                    violations.append(f"[POSSIBLE SECRET] {rel} matched {pat.pattern}")
            if path.name != "verify_no_patient_data.py" and LOCAL_PATH_PATTERN.search(content):
                violations.append(f"[HARDCODED USER PATH] {rel}")

    if violations:
        print("CODE-ONLY / ZERO-DATA SAFETY AUDIT FAILED:")
        for v in violations:
            print(f"  - {v}")
        return 1

    print(f"PASSED code-only & zero-data safety audit across {len(files)} files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
