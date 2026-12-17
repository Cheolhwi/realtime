#!/bin/zsh
set -eu
umask 077
cd -- "${0:A:h}"
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
# A GitHub ZIP or browser upload may not preserve the executable bits.
[[ -x Start.command && -x Console.command ]] || chmod u+x Start.command Console.command
mode=--prepare
for arg in "$@"; do
  case "$arg" in
    --check-tools|--harness|--help|-h) mode=--env-only ;;
  esac
done
if [[ ! -x .venv/bin/python || ! -f .venv/.fish-voice ]] ||
   [[ "$mode" == --prepare && ! -f models/ready.json ]]; then
  echo "首次准备 · 此步骤不会打开麦克风。"
  /bin/zsh ./Start.command "$mode"
fi
exec .venv/bin/python -B -u console_server.py "$@"
