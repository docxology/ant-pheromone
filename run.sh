#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ -z "${PYTHON:-}" ]; then
  if [ -x ".venv/bin/python" ]; then
    PYTHON=".venv/bin/python"
  else
    PYTHON="python3"
  fi
fi

if ! command -v "$PYTHON" >/dev/null 2>&1 && [ ! -x "$PYTHON" ]; then
  echo "run.sh: Python interpreter not found: $PYTHON" >&2
  exit 127
fi

"$PYTHON" scripts/check_versioning.py
if ! "$PYTHON" -c "import yaml" >/dev/null 2>&1; then
  echo "run.sh: PyYAML unavailable in $PYTHON; prepare the locked environment with 'uv sync --locked --group dev --python 3.12'" >&2
  exit 1
fi
"$PYTHON" scripts/render_manuscript.py --root . --validate-only
if ! "$PYTHON" -c "import pytest" >/dev/null 2>&1; then
  echo "run.sh: pytest unavailable in $PYTHON; prepare the locked environment with 'uv sync --locked --group dev --python 3.12'" >&2
  exit 1
fi
MPLBACKEND=Agg "$PYTHON" -m pytest tests -q
