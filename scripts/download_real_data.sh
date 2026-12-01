#!/usr/bin/env bash
# Kept for compatibility: the downloader is scripts/download_real_data.py (works on Linux/Colab, macOS and Windows,
# verifies the Zenodo checksums and fetches only the needed Geneformer files instead of cloning the whole repository).
set -euo pipefail
python "$(dirname "$0")/download_real_data.py" --out "${1:-external}" "${@:2}"
