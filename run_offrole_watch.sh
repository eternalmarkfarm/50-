#!/usr/bin/env bash
set -u

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
LOG_DIR="${LOG_DIR:-$ROOT_DIR/run_logs}"
LOG_FILE="${LOG_FILE:-$LOG_DIR/offrole_watch.log}"
ATTEMPT_DELAY_SECONDS="${ATTEMPT_DELAY_SECONDS:-30}"

mkdir -p "$LOG_DIR"

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"
export DOTA_ANALYSIS_MODE="${DOTA_ANALYSIS_MODE:-offrole_only}"
export DOTA_OFFROLE_SUMMARY_SIDE="${DOTA_OFFROLE_SUMMARY_SIDE:-ally}"
export DOTA_NUM_MATCHES="${DOTA_NUM_MATCHES:-1000}"
export DOTA_MIN_USER_MATCHES_REQUIRED="${DOTA_MIN_USER_MATCHES_REQUIRED:-600}"
export DOTA_TRIGGER_PLAYER_REFRESH="${DOTA_TRIGGER_PLAYER_REFRESH:-1}"
export DOTA_PLAYER_REFRESH_WAIT_SECONDS="${DOTA_PLAYER_REFRESH_WAIT_SECONDS:-20}"
export DOTA_REFRESH_USER_MATCHES="${DOTA_REFRESH_USER_MATCHES:-1}"
export DOTA_REFRESH_MATCH_DETAILS="${DOTA_REFRESH_MATCH_DETAILS:-1}"
export DOTA_REFRESH_PLAYER_HISTORIES="${DOTA_REFRESH_PLAYER_HISTORIES:-1}"
export DOTA_ALLOW_ROLE_DETAILS_FETCH="${DOTA_ALLOW_ROLE_DETAILS_FETCH:-1}"
export DOTA_STRICT_FETCH="${DOTA_STRICT_FETCH:-1}"
export DOTA_REQUEST_MAX_RETRIES="${DOTA_REQUEST_MAX_RETRIES:-12}"
export DOTA_REQUEST_RETRY_BASE_SECONDS="${DOTA_REQUEST_RETRY_BASE_SECONDS:-2}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python binary not found: $PYTHON_BIN" >&2
  exit 1
fi

cd "$ROOT_DIR" || exit 1

attempt=1
while true; do
  {
    echo
    echo "===== $(date -Is) attempt $attempt ====="
    echo "cwd=$ROOT_DIR"
    echo "python=$PYTHON_BIN"
  } | tee -a "$LOG_FILE"

  "$PYTHON_BIN" -u "$ROOT_DIR/dota_analyze.py" 2>&1 | tee -a "$LOG_FILE"
  status=${PIPESTATUS[0]}

  if [[ $status -eq 0 ]]; then
    echo "===== $(date -Is) success on attempt $attempt =====" | tee -a "$LOG_FILE"
    exit 0
  fi

  echo "===== $(date -Is) failed on attempt $attempt with exit code $status =====" | tee -a "$LOG_FILE"
  echo "sleeping ${ATTEMPT_DELAY_SECONDS}s before retry" | tee -a "$LOG_FILE"
  attempt=$((attempt + 1))
  sleep "$ATTEMPT_DELAY_SECONDS"
done
