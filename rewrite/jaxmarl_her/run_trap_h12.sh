#!/bin/bash
# H12 (movement channel): M16 analogue. Only ~34% of cook observations change with the speaker's behaviour, so most
# relabeled steps carry no recipe evidence. Drop the cook's policy gradient on relabeled steps whose view is the same
# under both recipes (greedy re-simulations; realistic: same simulator access as TCHR).
cd "$(dirname "$0")"
export XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.80
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
for rho in 0.3 0.8; do
  echo "### move rho $rho rel_informative"
  $PY her_overcooked.py --channel move --seeds 3 --timesteps 1e7 --ratio $rho --rel_informative 1 --methods naive,tchr --out results/traps/h12_move_rho${rho}_inf.json
done
echo DONE
