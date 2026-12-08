#!/bin/bash
# Speaker-side factorial, no positive signalling: network {shared, separate} x speaker hindsight {all goals, own goal}
# x speaker mask {none, reached-only} x listener rule {standard, CHR}. K=3 MLP, 32 seeds, 1e7, per-window probe.
# The (all, none) cells are results/diag/K3_{shared,separate}_ps0.json (same flags and seed).
export XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.10
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
for net in shared separate; do
  for rel in all own; do
    for mask in none reached; do
      [ $rel = all ] && [ $mask = none ] && continue
      echo "### $net $rel $mask"
      $PY her_slk.py --k 3 --seeds 32 --net $net --ps 0 --spk_relabel $rel --spk_mask $mask --timesteps 1e7 --neval 50 \
        --probe 1 --methods naive,canon --out results/diag/K3_${net}_ps0_${rel}_${mask}.json 2>&1 | grep "^K="
    done
  done
done
echo DONE
