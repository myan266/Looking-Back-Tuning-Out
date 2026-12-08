#!/bin/bash
# H6 (race): a fixed perfect speaker whose code covers only a fraction of steps, as the learned speaker's does
# (argmax differs at ~20% of states when the cook starts delivering). Does relabeling then collapse the cook?
cd "$(dirname "$0")"
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.80
for c in 0.25 0.5; do
  echo "### fixed speaker q=1 cover=$c"
  $PY her_overcooked.py --seeds 3 --timesteps 1e7 --fixed_speaker 1.0 --fixed_cover $c --methods none,naive,tchr,chr --out results/traps/oc_cover$c.json
done
echo DONE
