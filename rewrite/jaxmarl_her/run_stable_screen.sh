#!/bin/bash
# M18 (code churn) screen: does a stable speaker code replace positive signalling? Decision rules only (no loss, same
# network): slow = argmax of a slow Polyak copy of the speaker's network; hyst = switch a goal's word only when another
# word's value exceeds the current one by a margin. Base: best no-PS cell (separate nets, own-goal speaker updates,
# reached-only mask). K=3, sparse, rho=0.8, 32 seeds, 1e7, 50 windows. Listener rules: standard (naive) and CHR (canon).
cd "$(dirname "$0")"
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.30
B="--k 3 --seeds 32 --ps 0 --timesteps 1e7 --neval 50 --probe 1 --methods naive,canon"
run() { n=$1; shift; echo "### $n $*"; $PY her_slk.py $B "$@" --out results/stable/$n.json 2>&1 | grep -E "^K=|rror"; }
SEP="--net separate --spk_relabel own --spk_mask reached"
run sep_greedy   $SEP --spk_select greedy
run sep_slow002  $SEP --spk_select slow --slow_tau 0.002
run sep_slow0005 $SEP --spk_select slow --slow_tau 0.0005
run sep_hyst05   $SEP --spk_select hyst --hyst_margin 0.05
run sep_hyst15   $SEP --spk_select hyst --hyst_margin 0.15
SH="--net shared --spk_relabel own"
run sh_greedy    $SH --spk_select greedy
run sh_slow0005  $SH --spk_select slow --slow_tau 0.0005
run sh_hyst05    $SH --spk_select hyst --hyst_margin 0.05
echo DONE
