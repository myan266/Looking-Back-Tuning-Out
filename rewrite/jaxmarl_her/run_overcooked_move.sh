#!/bin/bash
# Overcooked-V2 test_time_simple exactly as published (no added words): the speaker's movement, as the cook sees it, is
# the only channel. IPPO learner, 3 seeds, 3e7 steps, no positive signalling (no word head to apply it to).
# A&D / TCHR / CHR re-simulate the speaker's room under the original / relabeled / reward recipe (sampled / sampled /
# greedy speaker) and rebuild the cook's observations; the rooms are walled off, so the cook's trajectory is unchanged
# (checked with --check_resim). Without and with MOA (weight 1). CHR relabels (fixed 2026-12-06).
export XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.80   # leaves ~3 GB for Q-learning screens at 0.10
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
O=results/overcooked; M=none,naive,ad,tchr,chr
run() { echo "### $*"; $PY her_overcooked.py "$@" 2>&1 | grep -E "^layout|^replay|^none|^naive|^ad|^tchr|^chr|Error|error" ; }
run --channel move --check_resim
run --channel move --seeds 3 --timesteps 3e7 --moa 0 --methods $M --out $O/move_moa0.json
run --channel move --seeds 3 --timesteps 3e7 --moa 1 --methods $M --out $O/move_moa1.json
echo DONE
