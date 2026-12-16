#!/bin/zsh
set -eu
umask 077
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
cd -- "${0:A:h}"
if ! command -v uv >/dev/null; then
  echo "需要 uv。请在终端执行 brew install uv 后重试。"
  exit 1
fi
# Run the bootstrap with a standalone interpreter. Do not touch the oMLX runtime.
PY="$(command -v python3.12 || command -v python3 || true)"
if [[ -z "$PY" ]] || ! "$PY" -c 'import sys; sys.exit(sys.version_info < (3,10))'; then
  PY="$(uv python find 3.12 || true)"
  if [[ -z "$PY" ]]; then
    uv python install 3.12
    PY="$(uv python find 3.12)"
  fi
fi
exec "$PY" -B bootstrap.py "$@"
