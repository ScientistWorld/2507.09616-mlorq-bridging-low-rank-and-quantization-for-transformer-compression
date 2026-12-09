#!/bin/bash
# Red-team job (temporary; restored from git when the audit ends).
cd /home/user
echo "[run] started_at=$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
bash redteam/run_all.sh 2>&1 | tee -a redteam/run_all.log
echo "[run] completed_at=$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
