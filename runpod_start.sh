#!/usr/bin/env bash
set -euo pipefail

export API_HOST="${API_HOST:-0.0.0.0}"
export API_PORT="${API_PORT:-8000}"
export DEVICE_PREFERENCE="${DEVICE_PREFERENCE:-cuda}"
export PRELOAD_MODEL="${PRELOAD_MODEL:-true}"

exec uv run python -m app.cli.run_api
