#!/bin/bash
# M22 fix screen, gate threshold 0.15: opens once the listener reaches anything at all (early phase ~0.02),
# below the trapped 2-word state (~0.35), which kept the 0.5 gate closed
cd $(dirname $0)
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
S="--k 3 --seeds 32 --ps 0 --timesteps 1e7 --neval 50 --probe 1 --net separate --spk_relabel own --methods consistent,canon"
run() { n=$1; shift; echo "### $n $*"; $PY her_slk.py $S "$@" --out results/pool/$n.json; }
run gate015      --spk_mask gated --gate_reach 0.15
run gate015_slow --spk_mask gated --gate_reach 0.15 --spk_select slow --slow_tau 0.0005
run gate015_ucb  --spk_mask gated --gate_reach 0.15 --explore ucb
echo DONE
