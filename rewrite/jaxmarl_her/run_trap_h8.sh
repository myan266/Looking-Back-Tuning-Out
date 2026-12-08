#!/bin/bash
# H8: (a) with both traps removed (rho 0.3 + uncovered mask), 1/3 seeds reached 7.1 and 2/3 stayed blind: bimodal? 8 seeds.
#     (b) learned speaker, PS 0.1: does low rho alone (no mask; realistic) rescue CHR/TCHR, as it removed concentration
#         with the fixed partial-coverage speaker?
cd "$(dirname "$0")"
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.80
echo "### fixed q=1 cover 0.5 rho 0.3 mask 1, 8 seeds"
$PY her_overcooked.py --seeds 8 --timesteps 1e7 --fixed_speaker 1.0 --fixed_cover 0.5 --ratio 0.3 --mask_uncovered 1 --methods none,chr --out results/traps/oc_cover0.5_rho0.3_mask_s8.json
echo "### learned speaker ps 0.1 rho 0.3"
$PY her_overcooked.py --seeds 3 --timesteps 1e7 --ps 0.1 --ratio 0.3 --methods tchr,chr --out results/traps/oc_learned_ps0.1_rho0.3.json
echo DONE
