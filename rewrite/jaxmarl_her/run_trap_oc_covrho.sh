#!/bin/bash
# H6' follow-up: the policy-gradient mask raised CHR's code use (0.43 vs none 0.17) but the cook still concentrates
# (H(K) 0.47). Is the remaining concentration from the relabeling rate (rho) or from value bootstrapping on uncovered steps?
cd "$(dirname "$0")"
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.80
C="--seeds 3 --timesteps 1e7 --fixed_speaker 1.0 --fixed_cover 0.5 --methods chr"
echo "### rho 0.3 mask 0"; $PY her_overcooked.py $C --ratio 0.3 --mask_uncovered 0 --out results/traps/oc_cover0.5_rho0.3.json
echo "### rho 0.3 mask 1"; $PY her_overcooked.py $C --ratio 0.3 --mask_uncovered 1 --out results/traps/oc_cover0.5_rho0.3_mask.json
echo "### rho 0.8 mask 2"; $PY her_overcooked.py $C --ratio 0.8 --mask_uncovered 2 --out results/traps/oc_cover0.5_mask2.json
echo DONE
