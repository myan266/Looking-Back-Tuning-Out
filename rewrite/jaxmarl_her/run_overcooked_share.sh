#!/bin/bash
# Overcooked word channel: one shared network for both agents (JaxMARL's IPPO default) against separate networks
# (results/overcooked/ps0.1_moa0.json, ps0_moa0.json). IPPO, 3 seeds, 3e7 steps, no MOA.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
O=results/overcooked
run() { echo "### $*"; $PY her_overcooked.py "$@" 2>&1 | grep -E "^layout|^none|^naive|^ad|^tchr|^chr|Error|error" ; }
run --share shared --seeds 3 --timesteps 3e7 --ps 0.1 --moa 0 --methods none,naive,ad,tchr,chr --out $O/shared_ps0.1_moa0.json
run --share shared --seeds 3 --timesteps 3e7 --ps 0 --moa 0 --methods none,naive,tchr,chr --out $O/shared_ps0_moa0.json
echo DONE
