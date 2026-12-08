#!/bin/bash
# Diagnostic (ONTOLOGY M22): after one shared word until 40% of training, is the second landmark blocked by the
# network (re-initialise it at the switch) or by the replay buffer (restart it at the switch)? K=2, fixed code, CHR.
cd $(dirname $0)
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
C="--seeds 32 --seed 0 --timesteps 1e7 --neval 50 --probe 1 --k 2 --fixed_speaker 1.0 --fixed_eps 1 --fixed_map_early 0,0 --map_switch 0.4 --methods canon"
for w in net buffer both; do
  echo "### reset $w"; $PY her_slk.py $C --reset_at 0.4 --reset_what $w --out results/diagcov/pool04_reset_$w.json 2>&1 | grep -E "^K=|Error"
done
echo DONE
# control: same reset, perfect code from the start (no pooled phase)
$PY her_slk.py --seeds 32 --seed 0 --timesteps 1e7 --neval 50 --probe 1 --k 2 --fixed_speaker 1.0 --fixed_eps 1 --methods canon --reset_at 0.4 --reset_what both --out results/diagcov/inj_reset_both.json
$PY her_slk.py --seeds 32 --seed 0 --timesteps 1e7 --neval 50 --probe 1 --k 2 --fixed_speaker 1.0 --fixed_eps 1 --methods canon --out results/diagcov/inj_k2.json
