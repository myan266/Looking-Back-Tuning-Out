#!/bin/bash
# CHR-log at the remaining fixed-speaker reliabilities (q=0.75, 0.9), 3 runs x 32 seeds, paired with results/canon_rep.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
S=32; O=results/smodel; M=smodel,smodel_rel
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
for s in 0 1 2; do for q in 0.75 0.9; do
  run --seed $s --k 3 --seeds $S --listener attn --fixed_speaker $q --methods $M --out $O/attn_q${q}_K3_s$s.json
done; done
echo DONE
