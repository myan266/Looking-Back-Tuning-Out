#!/bin/bash
# Sampled CHR (chr_s: one word drawn from the deployed speaker for the reward goal) against CHR-1 (canon) and
# all-goal CHR (post_all) in the three settings where all-goal CHR beat CHR-1: 3 runs x 32 seeds, all arms rerun.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
S=32; O=results/chr_s; M=canon,post_all,chr_s
mkdir -p $O
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
for s in 0 1 2; do
  run --seed $s --k 8 --seeds $S --listener attn --methods $M --out $O/attn_K8_s$s.json
  run --seed $s --k 3 --seeds $S --listener attn --fixed_speaker 0.5 --methods $M --out $O/attn_q0.5_K3_s$s.json
  run --seed $s --k 3 --seeds $S --listener attn --fixed_speaker 1.0 --fixed_map "1|1|0,1,2" --methods $M --out $O/attn_overlap_K3_s$s.json
done
echo CHRS_DONE
