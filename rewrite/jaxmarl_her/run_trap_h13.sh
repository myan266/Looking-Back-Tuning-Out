#!/bin/bash
# H13: the hard M16 mask (weight 0) lifts movement-cue use (TCHR 0.74 vs none 0.54) but costs task learning (3.51 vs 4.03
# correct). Does a soft weight on uninformative relabeled steps keep the cue use and recover deliveries?
cd "$(dirname "$0")"
export XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.80
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
for lam in 0.25 0.5; do
  echo "### move rho 0.3 rel_informative weight $lam"
  $PY her_overcooked.py --channel move --seeds 3 --timesteps 1e7 --ratio 0.3 --rel_informative 1 --inf_weight $lam --methods naive,tchr --out results/traps/h13_move_rho0.3_w$lam.json
done
echo DONE
