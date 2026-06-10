#!/usr/bin/env bash
# usage: run_logged.sh <slug> <script-to-run>
# Records cmd/env/git-state/stdout/stderr/exit_code under runs/<UTC>-<slug>/ (append-only).
set -u
EXP=/tmp/lightx2v-kvquant
SLUG=${1:?usage: run_logged.sh <slug> <script>}
SCRIPT=${2:?usage: run_logged.sh <slug> <script>}
RUN_DIR=$EXP/runs/$(date -u +%Y%m%dT%H%M%SZ)-$SLUG
mkdir -p "$RUN_DIR"
cp "$SCRIPT" "$RUN_DIR/cmd.sh"
{ env | sort; echo "=== ulimit ==="; ulimit -a; } > "$RUN_DIR/env.txt"
cp "$EXP/DEPLOY_INFO.txt" "$RUN_DIR/git_state.txt" 2>/dev/null || true
date -u +%FT%TZ > "$RUN_DIR/started_at"
bash "$SCRIPT" > "$RUN_DIR/stdout.log" 2> "$RUN_DIR/stderr.log"
RC=$?
echo $RC > "$RUN_DIR/exit_code"
date -u +%FT%TZ > "$RUN_DIR/finished_at"
echo "run dir: $RUN_DIR  exit: $RC"
exit $RC
