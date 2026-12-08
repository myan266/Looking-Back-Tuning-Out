#!/bin/bash
# K = 2: the listener escapes the one-dead-word phase under a fixed noiseless speaker but not under the learned one.
# Which speaker difference blocks it: exploration noise (fixed speaker naming correctly w.p. 0.95 / 0.9) or code churn
# (learned speaker with slow or hysteresis selection)?
cd $(dirname $0)
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
C="--k 2 --seeds 32 --timesteps 1e7 --neval 50 --probe 1"
L="$C --net separate --spk_relabel own --spk_mask reached --ps 0 --methods consistent,canon"
echo "### fixed q0.95"; $PY her_slk.py $C --fixed_speaker 0.95 --methods consistent,canon --out results/k2/fixed_q095.json
echo "### fixed q0.9";  $PY her_slk.py $C --fixed_speaker 0.9  --methods consistent,canon --out results/k2/fixed_q09.json
echo "### slow";        $PY her_slk.py $L --spk_select slow --slow_tau 0.0005 --out results/k2/reached_ps0_slow.json
echo "### hyst";        $PY her_slk.py $L --spk_select hyst --hyst_margin 0.05 --out results/k2/reached_ps0_hyst.json
echo DONE
