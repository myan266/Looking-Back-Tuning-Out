#!/bin/bash
# Standard HER (naive) matched to run_chr_t.sh and run_chr_rel.sh: separate MLP speaker and listener, both eps-greedy,
# same seed keys, 3 runs x 32 seeds, K=3.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
S=32; O=results/chr_t_sep
mkdir -p $O
for s in 0 1 2; do
  echo "### seed $s"
  $PY her_slk.py --seed $s --k 3 --seeds $S --net separate --spk_policy eps --methods naive --out $O/her_K3_s$s.json 2>&1 | grep -E "^K=|Error|error"
done
echo HER_DONE
