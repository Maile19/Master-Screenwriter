#!/usr/bin/env bash
# ==============================================================================
# Polya AI Screenwriter Trainer - Staggered Cron Queue Worker
# Runs at 7,37 * * * * (staggered away from Director's */15 * * * * and 0 */6 * * *)
# ==============================================================================
set -euo pipefail

BASE_DIR="/home/ubuntu/polia-screenwriter-trainer"
LOGS_DIR="$BASE_DIR/logs"
LOG_FILE="$LOGS_DIR/worker.log"
LOCK_FILE="/tmp/polia_sw_worker.lock"
CLI_BIN="$BASE_DIR/.venv/bin/polia-sw-train"

# 1. Non-blocking flock to prevent overlapping runs
exec 200>"$LOCK_FILE"
if ! flock -n 200; then
    exit 0
fi

mkdir -p "$LOGS_DIR"

# 2. Rotate worker.log if larger than 5MB so logs never fill disk
if [ -f "$LOG_FILE" ]; then
    LOG_SIZE=$(stat -c%s "$LOG_FILE" 2>/dev/null || echo 0)
    if [ "$LOG_SIZE" -gt 5242880 ]; then
        mv -f "$LOG_FILE" "${LOG_FILE}.1"
    fi
fi

export PATH="$BASE_DIR/.venv/bin:/usr/local/bin:/usr/bin:/bin"
export PYTHONPATH="$BASE_DIR/src:${PYTHONPATH:-}"

{
    echo "[$(date -u -Iseconds)] [SW_WORKER] Cycle start"
    nice -n 15 ionice -c 3 "$CLI_BIN" curate
    nice -n 15 ionice -c 3 "$CLI_BIN" ingest --limit 2
    echo "[$(date -u -Iseconds)] [SW_WORKER] Cycle finished"
} >> "$LOG_FILE" 2>&1
