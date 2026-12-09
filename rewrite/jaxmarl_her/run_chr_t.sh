#!/bin/bash
# Speaker and listener: separate nets, same architecture (MLP) and same exploration policy (eps-greedy).
# CHR with the message drawn from the speaker's training policy for every sample's reward goal (chr_t), against no
# relabeling, TCHR (consistent), CHR-1 (canon) and all-goal CHR (post_all): 3 runs x 32 seeds, all arms rerun.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
S=32; O=results/chr_t_sep; M=none,consistent,canon,post_all,chr_t
mkdir -p $O
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
for s in 0 1 2; do
  for k in 3 8; do
    run --seed $s --k $k --seeds $S --net separate --spk_policy eps --methods $M --out $O/sep_K${k}_s$s.json
  done
done
echo CHRT_DONE
