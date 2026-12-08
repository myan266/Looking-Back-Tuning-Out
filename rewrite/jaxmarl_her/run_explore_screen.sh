#!/bin/bash
# Without positive signalling: speaker exploration of unused words and same vs separate speaker/listener networks.
# Discrete S-L, sparse, rho=0.8, 32 seeds, 1e7, --ps 0. Codes: argmax (current), lift, assign (one word per goal);
# behaviour: eps (current) or ucb (bonus for rarely sent goal-word pairs). Reference lift/argmax shared: results/code/.
export XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.10
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
O=results/code; M=none,naive,consistent,canon
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
B="--k 3 --seeds 32 --ps 0 --methods $M"
run $B --net shared --code lift --explore ucb --out $O/mlp_K3_shared_lift_ucb.json
run $B --net shared --code assign --out $O/mlp_K3_shared_assign.json
for c in "argmax:--code argmax" "lift:--code lift" "lift_ucb:--code lift --explore ucb" "assign:--code assign"; do
  n=${c%%:*}; f=${c#*:}; run $B --net separate $f --out $O/mlp_K3_separate_$n.json
done
for c in "lift_ucb:--code lift --explore ucb" "assign:--code assign"; do
  n=${c%%:*}; f=${c#*:}; run --k 8 --seeds 32 --ps 0 --listener attn --methods $M $f --out $O/attn_K8_$n.json
done
echo DONE
