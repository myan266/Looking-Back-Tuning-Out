#!/bin/bash
# Replicates of all-message replay (post_all; post_all_log: channel estimated from logged pairs) against no relabeling,
# TCHR and CHR: 3 independent runs x 32 seeds (seed keys 0, 1, 2), all arms rerun with the current runner.
# Five speaker-listener settings (learned speaker MLP K=3 and attention K=8; fixed q=0.5; overlapping fixed code;
# softmax speaker) and hold the door (exact posterior expectation over the speaker's door action: post, post_all).
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
S=32; O=results/all_rep; M=none,consistent,canon,post_all,post_all_log
mkdir -p $O
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
for s in 0 1 2; do
  run --seed $s --k 8 --seeds $S --listener attn --methods $M --out $O/attn_K8_s$s.json
  run --seed $s --k 3 --seeds $S --methods $M --out $O/mlp_K3_s$s.json
  run --seed $s --k 3 --seeds $S --listener attn --fixed_speaker 0.5 --methods $M --out $O/attn_q0.5_K3_s$s.json
  run --seed $s --k 3 --seeds $S --listener attn --fixed_speaker 1.0 --fixed_map "1|1|0,1,2" --methods $M --out $O/attn_overlap_K3_s$s.json
  run --seed $s --k 3 --seeds $S --spk_policy softmax --methods $M --out $O/mlp_softmax_K3_s$s.json
  echo "### door seed $s"
  $PY her_door.py --seed $s --seeds $S --methods none,consistent,canon,post,post_all --out $O/door_s$s.json 2>&1 | grep -E "success|Error|Traceback"
done
echo REP_DONE
