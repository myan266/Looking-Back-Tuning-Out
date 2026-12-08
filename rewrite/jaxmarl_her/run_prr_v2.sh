#!/bin/bash
# PRR v2: posterior of the deployed channel (--post_chan deploy) and the goal prior with the genuine message before the
# word arrives (t = 0). Only the PRR arms; none / TCHR / CHR are unchanged and reused from run_prr_screen.sh (same key).
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
until grep -q DOOR_DONE results/prr/door.log; do sleep 30; done
S=8; O=results/prr; M=post,post_log
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
run --seed 7 --k 3 --seeds $S --listener attn --fixed_speaker 1.0 --fixed_map "1|1|0,1,2" --methods $M --out $O/v2_attn_overlap_K3.json
run --seed 7 --k 3 --seeds $S --spk_policy softmax --methods $M --out $O/v2_mlp_softmax_K3.json
run --seed 7 --k 3 --seeds $S --methods $M --out $O/v2_mlp_K3.json
run --seed 7 --k 3 --seeds $S --listener attn --fixed_speaker 0.5 --methods $M --out $O/v2_attn_q0.5_K3.json
run --seed 7 --k 8 --seeds $S --listener attn --methods $M --out $O/v2_attn_K8.json
echo V2_DONE
