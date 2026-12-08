#!/bin/bash
# Rerun of the Overcooked TCHR/CHR cells after the 2026-12-06 fixes (resim redraws, CHR relabels), same settings as
# run_overcooked_mask.sh (3 seeds, 1e7, separate networks); A&D added at PS 0.1. none/standard rows of mask_*.json stand.
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
for cfg in "0 none tchr,chr" "0 reached tchr,chr" "0.1 none ad,tchr,chr"; do
  set -- $cfg
  echo "### ps $1 spk_mask $2"
  $PY her_overcooked.py --seeds 3 --timesteps 1e7 --ps $1 --spk_mask $2 --methods $3 \
    --out results/overcooked/fixed_ps$1_$2.json 2>&1 | grep -E "^(layout|ad|tchr|chr) "
done
echo DONE
