#!/bin/bash
# CHR on relabeled samples only (canon_rel: the speaker's noiseless word for the relabeled goal; samples kept under
# their original goal are untouched), matched to run_chr_t.sh: separate MLP speaker and listener, both eps-greedy,
# same seed keys, 3 runs x 32 seeds.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
S=32; O=results/chr_t_sep; M=canon_rel
mkdir -p $O
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
for s in 0 1 2; do
  for k in 3 8; do
    run --seed $s --k $k --seeds $S --net separate --spk_policy eps --methods $M --out $O/rel_K${k}_s$s.json
  done
done
echo CHRREL_DONE
