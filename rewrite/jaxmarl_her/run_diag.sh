#!/bin/bash
# Mechanism diagnostics D1-D3: per-window paired probe of Q_s and the listener's response to every word (--probe 1),
# 50 windows + before learning. K=3 MLP, 32 seeds, 1e7; standard relabeling and CHR; shared and separate networks at
# --ps 0, and shared at --ps 0.1 as the control in which a code does form.
export XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.10
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
mkdir -p results/diag
for cfg in "shared 0" "separate 0" "shared 0.1"; do
  set -- $cfg
  $PY her_slk.py --k 3 --seeds 32 --net $1 --ps $2 --timesteps 1e7 --neval 50 --probe 1 --methods none,naive,canon \
    --out results/diag/K3_$1_ps$2.json 2>&1 | grep -v ubmodule
done
echo DONE
