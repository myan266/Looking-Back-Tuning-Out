#!/bin/bash
# Speaker-side lock-in without positive signalling. Diagnostic: share of the speaker's word values Q_s(k,m), and of the
# listener's actual response P(reach k | word m), that is the same for every goal. Candidate fix (--code lift): the
# speaker's greedy word maximises Q_s(k,m) - mean_k' Q_s(k',m) instead of Q_s(k,m). 32 seeds, 1e7, --ps 0.
# Runs beside the Overcooked queue with a fixed GPU memory slice.
export XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.10
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
O=results/code; M=none,naive,consistent,canon
mkdir -p $O
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
for c in argmax lift; do
  run --k 3 --seeds 32 --ps 0 --code $c --methods $M --out $O/mlp_K3_$c.json
done
echo DONE
