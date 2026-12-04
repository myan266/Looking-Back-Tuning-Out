#!/bin/bash
# CHR + MOA (Jaques et al. 2019 model-of-other-agents head on the listener, weight 1), 3 runs x 32 seeds (keys 0,1,2),
# attention listener with a learned speaker. No-MOA references: results/{rep,attn,canon_rep,smodel} on the same keys.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
S=32; O=results/moa; M=none,naive,consistent,canon,smodel
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
for s in 0 1 2; do
  run --seed $s --k 8 --seeds $S --listener attn --moa 1 --methods $M --out $O/attn_K8_s$s.json
  run --seed $s --k 3 --seeds $S --listener attn --moa 1 --methods $M --out $O/attn_K3_s$s.json
done
echo DONE
