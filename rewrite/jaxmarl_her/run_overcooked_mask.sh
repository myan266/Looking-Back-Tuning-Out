#!/bin/bash
# Overcooked-V2 (test_time_simple, talk channel, IPPO, separate networks), 3 seeds, 1e7 steps: speaker diagnostics
# (goal spread of the word policy, cook's word sensitivity) without PS, with and without the reached-only speaker mask
# (policy gradient only on episodes with a delivery), and the PS 0.1 reference.
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
for cfg in "0 none none,naive,tchr,chr" "0 reached none,naive,tchr,chr" "0.1 none none,tchr,chr"; do
  set -- $cfg
  echo "### ps $1 spk_mask $2"
  $PY her_overcooked.py --seeds 3 --timesteps 1e7 --ps $1 --spk_mask $2 --methods $3 \
    --out results/overcooked/mask_ps$1_$2.json 2>&1 | grep -v ubmodule
done
echo DONE
