#!/bin/zsh
set -eu
umask 077
cd -- "${0:A:h}"
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
if [[ ! -x .venv/bin/python ]]; then
  echo "请先使用 Start.command 安装本地语音环境。"
  exit 1
fi
exec .venv/bin/python -B -u console_server.py "$@"
