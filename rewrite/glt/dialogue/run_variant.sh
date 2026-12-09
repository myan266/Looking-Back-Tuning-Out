#!/bin/bash
set -e
# Usage on the GPU instance: /root/dialogue/run_variant.sh NAME [her_dialogue.py arguments]
# Trains one variant at K=8 with three dialogue rounds under full regeneration, writes results/NAME.json and
# results/NAME.log, and touches the heartbeat that keeps the instance on while the run lasts.
name=$1
shift
cd /root/dialogue
mkdir -p results
rm -f "results/$name.done"
result="results/$name.json"
partial="results/$name.partial.json"
rm -f "$partial"
source /root/search/venv/bin/activate
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
(while sleep 120; do touch /root/search/heartbeat; done) &
heartbeat_loop=$!
trap 'kill "$heartbeat_loop" 2>/dev/null || true' EXIT
python3 -u her_dialogue.py --k 8 --rounds 3 --methods tchr_full --out "$partial" "$@" > "results/$name.log" 2>&1
test -s "$partial"
mv "$partial" "$result"
touch /root/search/heartbeat "results/$name.done"
