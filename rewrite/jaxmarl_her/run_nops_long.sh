#!/bin/bash
# Without positive signalling (--ps 0), trained longer: does TCHR's small message use pull a learned speaker into a code?
# Q-learning: discrete S-L K=3, sparse, rho=0.8, 32 seeds, seed key 0, 1e7 (as the paper's speaker ablation) and 5e7 steps.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
M=none,naive,naive_regen,consistent,canon
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
for T in 1e7 5e7; do run --k 3 --seeds 32 --ps 0 --timesteps $T --methods $M --out results/nops/mlp_K3_T$T.json; done
echo DONE
