#!/bin/bash
# Follow-up to the MOA screen: (1) MLP with a smaller MOA weight (the shared MLP collapsed at weight 1);
# (2) attention K=8 with MOA weight 1 on a fresh seed key (8) to check the CHR + MOA gain is not seed luck.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
S=8; O=results/si; M=none,naive,canon,smodel
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
run --seed 7 --k 3 --seeds $S --moa 0.1 --methods $M --out $O/screen_mlp_K3_moa0.1.json
run --seed 8 --k 8 --seeds $S --listener attn --methods $M --out $O/screen_attn_K8_ref_s8.json
run --seed 8 --k 8 --seeds $S --listener attn --moa 1 --methods $M --out $O/screen_attn_K8_moa_s8.json
echo DONE
