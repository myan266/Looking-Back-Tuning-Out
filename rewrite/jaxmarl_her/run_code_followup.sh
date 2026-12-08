#!/bin/bash
# Follow-up to the lift screen: does the loop close with more training, and does lift work at K=8 (attention)?
export XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.10
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
O=results/code; M=none,naive,consistent,canon
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
run --k 3 --seeds 32 --ps 0 --code lift --timesteps 5e7 --methods $M --out $O/mlp_K3_lift_T5e7.json
for c in argmax lift; do run --k 8 --seeds 32 --ps 0 --listener attn --code $c --methods $M --out $O/attn_K8_$c.json; done
echo DONE
