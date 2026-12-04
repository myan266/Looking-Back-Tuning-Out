#!/bin/bash
# Screen: counterfactual state replay (csr) and csr with CHR's canonical words (csr_canon) against CHR and no relabeling.
# 8 seeds, seed key 7. Settings: learned speaker (MLP K=3, attention K=8) and fixed speakers (q=0.5, 0.75; attention K=3).
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
S=8; O=results/csr; M=none,canon,csr,csr_canon
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
run --seed 7 --k 3 --seeds $S --methods $M --out $O/screen_mlp_K3.json
run --seed 7 --k 8 --seeds $S --listener attn --methods $M --out $O/screen_attn_K8.json
for q in 0.5 0.75; do run --seed 7 --k 3 --seeds $S --listener attn --fixed_speaker $q --methods $M --out $O/screen_attn_q${q}_K3.json; done
echo DONE
