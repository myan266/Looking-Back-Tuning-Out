#!/bin/bash
# Screen: posterior-reward replay (post = PRR, post_log = PRR with the speaker estimated from logged counts) against
# CHR (canon), TCHR (consistent) and no relabeling. 8 seeds, seed key 7 (as the CSR screen).
# Settings: learned speaker (MLP K=3, attention K=8), fixed speaker q=0.5 (attention K=3), and two overlapping codes:
# a fixed channel in which goal 0 sends word 1 w.p. 2/3 and word 0 w.p. 1/3 while goal 1 always sends word 1 (CHR's top
# word collapses goals 0 and 1 and never replays word 0), and a learned speaker that samples words by softmax.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
S=8; O=results/prr; M=none,consistent,canon,post,post_log
mkdir -p $O
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
run --seed 7 --k 3 --seeds $S --listener attn --fixed_speaker 1.0 --fixed_map "1|1|0,1,2" --methods $M --out $O/screen_attn_overlap_K3.json
run --seed 7 --k 3 --seeds $S --spk_policy softmax --methods $M --out $O/screen_mlp_softmax_K3.json
run --seed 7 --k 3 --seeds $S --methods $M --out $O/screen_mlp_K3.json
run --seed 7 --k 3 --seeds $S --listener attn --fixed_speaker 0.5 --methods $M --out $O/screen_attn_q0.5_K3.json
run --seed 7 --k 8 --seeds $S --listener attn --methods $M --out $O/screen_attn_K8.json
echo DONE
