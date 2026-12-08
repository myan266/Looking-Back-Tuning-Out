#!/bin/bash
# Overcooked trap search: replace the learned speaker by a fixed channel (word = recipe w.p. q, else uniform) to separate
# cook-side traps from speaker learning / co-adaptation. Talk channel used as a diagnostic instrument; 3 seeds, 1e7,
# separate networks, rho 0.8.
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
for q in 1.0 0.75; do
  echo "### fixed speaker q=$q"
  $PY her_overcooked.py --seeds 3 --timesteps 1e7 --fixed_speaker $q --methods none,naive,tchr,chr \
    --out results/traps/oc_fixed_q$q.json 2>&1 | grep -E "^(none|naive|tchr|chr) "
done
echo DONE
