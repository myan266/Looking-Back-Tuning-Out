#!/bin/bash
# K = 2 freeze test: learned speaker until window 20 (0.4 of training) or 30 (0.6), then its code is frozen; the same
# listener keeps learning. Compare with a fixed speaker from the start (results/k2/fixed_01, fixed_q095): if the listener
# still keeps a dead word under a frozen code, its history before the freeze is the cause; if it escapes, the speaker's
# ongoing learning is.
cd $(dirname $0)
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
L="--k 2 --seeds 32 --timesteps 1e7 --neval 50 --probe 1 --net separate --spk_relabel own --spk_mask reached --ps 0 --methods consistent,canon"
for f in 0.4 0.6; do echo "### freeze $f"; $PY her_slk.py $L --freeze_at $f --out results/k2/freeze_$f.json; done
echo DONE
