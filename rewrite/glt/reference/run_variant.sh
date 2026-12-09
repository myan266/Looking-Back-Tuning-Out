#!/bin/bash
# Usage on the GPU instance: /root/reference/run_variant.sh NAME [her_ref.py arguments]
# Trains one variant in the background-safe way: writes results/NAME.json and results/NAME.log, and touches the
# heartbeat that keeps the instance on while the run lasts.
name=$1
shift
cd /root/reference
mkdir -p results
source /root/search/venv/bin/activate
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
(while sleep 120; do touch /root/search/heartbeat; done) &
heartbeat_loop=$!
python3 -u her_ref.py --reward sparse --ontarget --out "results/$name.json" "$@" > "results/$name.log" 2>&1
kill $heartbeat_loop
touch /root/search/heartbeat "results/$name.done"
