#!/bin/bash
# H6 refinement: is the collapse caused by relabeled steps whose word is goal-uninformative? Mask their policy gradient.
cd "$(dirname "$0")"
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.80
echo "### fixed speaker q=1 cover=0.5 mask_uncovered"
$PY her_overcooked.py --seeds 3 --timesteps 1e7 --fixed_speaker 1.0 --fixed_cover 0.5 --mask_uncovered 1 --methods naive,chr --out results/traps/oc_cover0.5_mask.json
echo DONE
