#!/bin/bash
# Usage on the GPU instance: /root/door/run_variant.sh NAME [her_door.py arguments]
# Trains one variant, writes results/NAME.json and results/NAME.log, and touches the heartbeat that keeps the
# instance on while the run lasts. A batch file with one "NAME arguments" line per variant runs two at a time with
#     xargs -P 2 -L 1 /root/door/run_variant.sh < batch.txt
name=$1
shift
cd /root/door
mkdir -p results
source /root/search/venv/bin/activate
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
(while sleep 120; do touch /root/search/heartbeat; done) &
heartbeat_loop=$!
python3 -u her_door.py --out "results/$name.json" "$@" > "results/$name.log" 2>&1
kill $heartbeat_loop
touch /root/search/heartbeat "results/$name.done"
