#!/bin/bash
# Stacking screen: MOA (Jaques et al. 2019) with each replay rule. 8 seeds (seed key 7), learned-speaker settings only.
# Arms: reference (no MOA); MOA head only (--moa 1); MOA-based social-influence reward for the speaker (--moa 1 --si 0.5).
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
S=8; O=results/si; M=none,naive,canon,smodel
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
for cfg in "ref:--moa 0 --si 0" "moa:--moa 1 --si 0" "moasi:--moa 1 --si 0.5"; do
  n=${cfg%%:*}; f=${cfg#*:}
  run --seed 7 --k 3 --seeds $S $f --methods $M --out $O/screen_mlp_K3_$n.json
  run --seed 7 --k 8 --seeds $S --listener attn $f --methods $M --out $O/screen_attn_K8_$n.json
done
echo DONE
