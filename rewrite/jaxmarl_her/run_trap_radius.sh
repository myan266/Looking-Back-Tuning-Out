#!/bin/bash
# H1 (relabeling makes the message predictable from the listener's own outcome): manipulate how early the listener
# becomes competent via the success radius. Discrete S-L, MLP K=3, PS 0.1 (paper setting), rho 0.8, 32 seeds, 1e7.
# Logged per window: I(K;M), I(K;M|Z) (Z = achieved landmark or none), achieved fraction.
export XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.10
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
for r in 0.1 0.2 0.3; do
  echo "### radius $r"
  $PY her_slk.py --k 3 --seeds 32 --radius $r --timesteps 1e7 --methods none,naive,consistent,canon \
    --out results/traps/radius$r.json 2>&1 | grep "^K="
done
echo DONE
