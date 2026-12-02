#!/usr/bin/env bash
# Milestone 1, one command from a fresh clone:
#   ./run_milestone1.sh
set -euo pipefail
cd "$(dirname "$0")"
python3 -m venv .venv
. .venv/bin/activate
pip install -q -r requirements.txt
python -m src.run_all
