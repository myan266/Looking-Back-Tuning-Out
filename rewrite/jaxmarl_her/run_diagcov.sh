#!/bin/bash
# Diagnostic (ONTOLOGY M22): per-slot arrival log in replay for the switch run (K=2) and the perfect fixed code (K=3).
cd $(dirname $0)
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
C="--seeds 32 --seed 0 --timesteps 1e7 --neval 50 --probe 1"
run() { o=$1; shift; echo "### $o $*"; $PY her_slk.py $C "$@" --out results/diagcov/$o.json 2>&1 | grep -vE "^Importing|^Submoduled|cuda_timer"; }
run pool04_k2 --k 2 --fixed_speaker 1.0 --fixed_eps 1 --fixed_map_early 0,0 --map_switch 0.4 --methods canon,csr_canon
run inj_k3 --k 3 --fixed_speaker 1.0 --fixed_eps 1 --ratio 0.5 --methods canon,chr_csr
echo DONE
