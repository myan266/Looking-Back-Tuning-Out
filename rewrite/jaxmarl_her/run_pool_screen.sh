#!/bin/bash
# Pooling escape: most no-PS seeds end with two goals sharing a word. CHR replays only the speaker's adopted word per
# goal, so the listener never learns an unused word and the speaker gains nothing by moving a pooled goal onto it.
# Prediction: rules whose replay contains the speaker's sampled (exploratory) words split pooled codes more often:
#   consistent = TCHR (sampled word for relabeled goals, logged words otherwise)
#   canon_rel  = CHR on relabeled samples only (non-relabeled keep logged, possibly exploratory, words)
#   canon      = CHR (canonical words everywhere: no unused word is ever replayed)
# Base: separate nets, own-goal speaker updates, reached mask, no PS, K=3, 32 seeds, probe on.
cd "$(dirname "$0")"
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.30
B="--k 3 --seeds 32 --ps 0 --neval 50 --probe 1 --net separate --spk_relabel own --spk_mask reached --methods consistent,canon_rel,canon"
run() { n=$1; shift; echo "### $n $*"; $PY her_slk.py $B "$@" --out results/pool/$n.json 2>&1 | grep -E "^K=|rror"; }
run greedy_1e7  --timesteps 1e7 --spk_select greedy
run slow_1e7    --timesteps 1e7 --spk_select slow --slow_tau 0.0005
run greedy_3e7  --timesteps 3e7 --spk_select greedy
echo DONE
