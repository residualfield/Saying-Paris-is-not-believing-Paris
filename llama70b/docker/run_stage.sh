#!/usr/bin/env bash
# Pod entry point. Runs the stages in $STAGES (default: stage1) with run_stage.py in $OUT_DIR on the
# persistent volume; every stage uses the same directory, so later stages read earlier outputs
# (capitals.csv, rome_late_edit_params.pt, ...) and llama_config.json written there between stages.
set -uo pipefail
export OUT_DIR=${OUT_DIR:-/workspace/llama}
mkdir -p "$OUT_DIR"
cp -n /opt/job/capitals_full.csv "$OUT_DIR"/
# smoke test (SMOKE=1, Llama-3.2-1B, 16 layers): distinct sites for 16 layers instead of the depth-scaled defaults
[ "${SMOKE:-0}" = 1 ] && cp -n /opt/job/llama_config_smoke1b.json "$OUT_DIR"/llama_config.json
cd "$OUT_DIR"
nvidia-smi > nvidia-smi.txt 2>&1 || true
free -g > free.txt 2>&1 || true
pip freeze > pip-freeze.txt 2>/dev/null || true
for stage in ${STAGES:-stage1}; do
    python /opt/job/run_stage.py "$stage"
done
