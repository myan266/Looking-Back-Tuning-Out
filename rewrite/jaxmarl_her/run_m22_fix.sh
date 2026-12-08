#!/bin/bash
# M22: (1) diagnostic: fixed pooled code with A's word alternating between two words (does the A habit spread?);
#      (2) fix screen: competence-gated speaker mask, alone and with stable selection or UCB exploration. No PS.
cd $(dirname $0)
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
C="--k 3 --seeds 32 --ps 0 --timesteps 1e7 --neval 50 --probe 1"
echo "### fixed_map 0|2,1,1"
$PY her_slk.py $C --fixed_speaker 1.0 --fixed_map "0|2,1,1" --methods naive,consistent,canon --out results/pooled_fixed/map_0or2_11.json
S="$C --net separate --spk_relabel own --methods consistent,canon"
run() { n=$1; shift; echo "### $n $*"; $PY her_slk.py $S "$@" --out results/pool/$n.json; }
run gate05      --spk_mask gated --gate_reach 0.5
run gate05_hyst --spk_mask gated --gate_reach 0.5 --spk_select hyst --hyst_margin 0.05
run gate05_slow --spk_mask gated --gate_reach 0.5 --spk_select slow --slow_tau 0.0005
run gate05_ucb  --spk_mask gated --gate_reach 0.5 --explore ucb
run reached_ucb --spk_mask reached --explore ucb
echo DONE
