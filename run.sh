#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-.venv/bin/python}"
if [ ! -x "$PYTHON" ]; then
  PYTHON="${PYTHON:-python3}"
fi

"$PYTHON" scripts/check_versioning.py
if "$PYTHON" -c "import yaml" >/dev/null 2>&1; then
  "$PYTHON" scripts/render_manuscript.py --root . --validate-only
else
  echo "run.sh: PyYAML unavailable in $PYTHON; install PyYAML or use a Python environment with pyyaml" >&2
fi
if "$PYTHON" -c "import pytest" >/dev/null 2>&1; then
  MPLBACKEND=Agg "$PYTHON" -m pytest tests -q
else
  echo "run.sh: pytest unavailable in $PYTHON; prepare the environment from docs/requirements.txt" >&2
fi
