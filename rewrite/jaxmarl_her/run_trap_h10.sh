#!/bin/bash
# H10: the cook reads the recipe from what the speaker hands over (none: stay 3.75 > follow 2.86 under swapped words).
# Talk-channel relabeling keeps the logged cook observations, so that cue contradicts the relabeled recipe.
# Re-simulate the cook's observations under the relabeled recipe (--resim_obs 1).
cd "$(dirname "$0")"
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.80
C="--seeds 8 --timesteps 1e7 --fixed_speaker 1.0 --fixed_cover 0.5 --methods chr"
echo "### cover 0.5 rho 0.3 mask 1 resim_obs"; $PY her_overcooked.py $C --ratio 0.3 --mask_uncovered 1 --resim_obs 1 --out results/traps/oc_h10_rho0.3_mask_resim.json
echo "### cover 0.5 rho 0.3 resim_obs (no mask)"; $PY her_overcooked.py $C --ratio 0.3 --resim_obs 1 --out results/traps/oc_h10_rho0.3_resim.json
echo DONE
