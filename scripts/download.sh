#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0 GB
# Estimated disk usage after generation: < 10 MB
#
# This reproduction uses a deterministic procedural dataset, so there are no
# external files to fetch. The generated archive is small and reproducible.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p data/downloads data/scaled_synthetic

if [ ! -f data/scaled_synthetic/synthetic_faces.npz ]; then
  python data/scaled_synthetic/generate.py --out-dir data/scaled_synthetic --train 512 --test 64 --size 32
fi
