#!/bin/bash
# All-message replay (post_all; post_all_log with the channel estimated from logged counts): every replayed transition
# updates the listener under every message with the PRR target; no relabeling ratio, hindsight goal or message proposal.
# Same five settings and key as run_prr_screen.sh, plus the no-PS learned speaker.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
until grep -q UNI_DONE results/prr/uni.log; do sleep 30; done
S=8; O=results/prr; M=post_all,post_all_log
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
run --seed 7 --k 8 --seeds $S --listener attn --methods $M --out $O/all_attn_K8.json
run --seed 7 --k 3 --seeds $S --methods $M --out $O/all_mlp_K3.json
run --seed 7 --k 3 --seeds $S --listener attn --fixed_speaker 0.5 --methods $M --out $O/all_attn_q0.5_K3.json
run --seed 7 --k 3 --seeds $S --listener attn --fixed_speaker 1.0 --fixed_map "1|1|0,1,2" --methods $M --out $O/all_attn_overlap_K3.json
run --seed 7 --k 3 --seeds $S --spk_policy softmax --methods $M --out $O/all_mlp_softmax_K3.json
run --seed 7 --k 3 --seeds $S --ps 0 --methods none,consistent,canon,post,$M --out $O/all_mlp_K3_ps0.json
echo ALL_DONE
