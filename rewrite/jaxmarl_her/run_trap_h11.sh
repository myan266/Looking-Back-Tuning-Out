#!/bin/bash
# H11: learned speaker (realistic). Do the identified fixes (low rho for M7, cook-observation resim for H10, a realistic
# M16 mask from the speaker's greedy words) let TCHR/CHR form a code where they did not (msg use ~0)?
cd "$(dirname "$0")"
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.80
for ps in 0.1 0; do
  C="--seeds 8 --timesteps 1e7 --ps $ps --ratio 0.3"
  echo "### ps $ps rho 0.3 none"; $PY her_overcooked.py $C --methods none --out results/traps/h11_ps${ps}_none.json
  echo "### ps $ps rho 0.3 resim_obs"; $PY her_overcooked.py $C --resim_obs 1 --methods tchr,chr --out results/traps/h11_ps${ps}_resim.json
  echo "### ps $ps rho 0.3 resim_obs + rel_informative"; $PY her_overcooked.py $C --resim_obs 1 --rel_informative 1 --methods tchr,chr --out results/traps/h11_ps${ps}_resim_inf.json
done
echo DONE
