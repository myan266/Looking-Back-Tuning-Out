#!/bin/bash
# K = 2 follow-up: is the current solution's 10/32 signalling at 1e7 slowness or a ceiling? And the listener alone under a
# fixed noiseless injective speaker (how often does it leave one word dead without any speaker dynamics?)
cd $(dirname $0)
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
C="--k 2 --seeds 32 --neval 50 --probe 1"
echo "### reached ps0 3e7"; $PY her_slk.py $C --timesteps 3e7 --net separate --spk_relabel own --spk_mask reached --ps 0 --methods consistent,canon --out results/k2/reached_ps0_3e7.json
echo "### fixed injective 1e7"; $PY her_slk.py $C --timesteps 1e7 --fixed_speaker 1.0 --methods naive,consistent,canon --out results/k2/fixed_01.json
echo DONE
