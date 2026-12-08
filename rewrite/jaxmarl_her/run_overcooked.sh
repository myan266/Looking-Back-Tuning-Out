#!/bin/bash
# Overcooked-V2 test_time_simple with a cheap-talk channel, IPPO learner (her_overcooked.py), 3 seeds, 3e7 steps.
# Rules: vanilla IPPO, standard HER, A&D, TCHR, CHR.
# (1) without positive signalling (ps 0; no code formed by 1e7 steps in the pilot);
# (2) positive signalling 0.1 on the speaker, without and with MOA (weight 1).
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
O=results/overcooked; M=none,naive,ad,tchr,chr
run() { echo "### $*"; $PY her_overcooked.py "$@" 2>&1 | grep -E "^layout|^none|^naive|^ad|^tchr|^chr|Error|error" ; }
run --seeds 3 --timesteps 3e7 --ps 0 --moa 0 --methods none,naive,tchr,chr --out $O/ps0_moa0.json
run --seeds 3 --timesteps 3e7 --ps 0.1 --moa 0 --methods $M --out $O/ps0.1_moa0.json
run --seeds 3 --timesteps 3e7 --ps 0.1 --moa 1 --methods $M --out $O/ps0.1_moa1.json
echo DONE
