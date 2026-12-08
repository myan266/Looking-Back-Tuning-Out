#!/bin/bash
# Overcooked rho sweep with PS 0.1 (3 seeds, 1e7, separate networks, resim redraws, CHR relabels): does less relabeling
# (less concentration on the cook's default recipe) let TCHR/CHR keep message use while standard/A&D still drain it?
# rho=0.8 cells: results/overcooked/fixed_ps0.1_none.json (A&D, TCHR, CHR) and ps0.1_moa0.json (standard, 3e7).
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
for rho in 0.2 0.4; do
  echo "### rho $rho"
  $PY her_overcooked.py --seeds 3 --timesteps 1e7 --ps 0.1 --ratio $rho --methods naive,ad,tchr,chr \
    --out results/overcooked/rho${rho}_ps0.1.json 2>&1 | grep -E "^(naive|ad|tchr|chr) "
done
echo DONE
