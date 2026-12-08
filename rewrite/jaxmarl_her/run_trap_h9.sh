#!/bin/bash
# H9: with both traps removed (rho 0.3 + uncovered mask), CHR is still below none on 8 seeds (msg use 0.07 vs 0.17).
# Relabeled covered steps change the cook's input from the logged word to the canonical word for k, but PPO treats them as
# on-policy. Does the importance correction (old log-prob under the logged input) close the gap?
cd "$(dirname "$0")"
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.80
echo "### fixed q=1 cover 0.5 rho 0.3 mask 1 relabel_lp behaviour, 8 seeds"
$PY her_overcooked.py --seeds 8 --timesteps 1e7 --fixed_speaker 1.0 --fixed_cover 0.5 --ratio 0.3 --mask_uncovered 1 --relabel_lp behaviour --methods chr --out results/traps/oc_cover0.5_rho0.3_mask_lpb_s8.json
echo "### fixed q=1 cover 1.0 rho 0.3, 8 seeds (sanity: full coverage)"
$PY her_overcooked.py --seeds 8 --timesteps 1e7 --fixed_speaker 1.0 --ratio 0.3 --methods none,chr --out results/traps/oc_cover1_rho0.3_s8.json
echo DONE
