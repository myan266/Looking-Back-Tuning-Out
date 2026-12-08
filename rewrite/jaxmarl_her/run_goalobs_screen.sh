#!/bin/bash
# Without positive signalling: speaker sees its goal one-hot instead of JaxMARL's 0.15/0.65 colours (more goal-dependent
# starting code). 32 seeds, --ps 0, argmax code. References with colours: results/code/mlp_K3_argmax.json,
# mlp_K3_separate_argmax.json, attn_K8_argmax.json; results/nops/mlp_K3_T5e7.json.
export XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.10
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
O=results/code; M=none,naive,consistent,canon
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
B="--seeds 32 --ps 0 --goal_obs onehot --methods $M"
run --k 3 --net shared $B --out $O/mlp_K3_shared_onehot.json
run --k 3 --net separate $B --out $O/mlp_K3_separate_onehot.json
run --k 8 --listener attn $B --out $O/attn_K8_onehot.json
run --k 3 --net shared --timesteps 5e7 $B --out $O/mlp_K3_shared_onehot_T5e7.json
echo DONE
