#!/bin/bash
# Goal-consistent exploration: the speaker's exploratory word is drawn per goal and held for --explore_period updates
# (instead of a fresh uniform word per episode, which carries no information about the goal). Everything else as before:
# benchmark colours, argmax code, all-goal speaker hindsight, --ps 0, 32 seeds, 1e7.
export XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.10
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
O=results/explore; M=none,naive,consistent,canon
mkdir -p $O
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
for P in 500 2000; do
  B="--seeds 32 --ps 0 --spk_explore goal --explore_period $P --methods $M"
  run --k 3 --net separate $B --out $O/mlp_K3_separate_P$P.json
  run --k 3 --net shared $B --out $O/mlp_K3_shared_P$P.json
  run --k 8 --listener attn $B --out $O/attn_K8_P$P.json
done
echo DONE
