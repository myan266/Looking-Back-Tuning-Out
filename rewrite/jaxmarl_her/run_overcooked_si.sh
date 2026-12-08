#!/bin/bash
# Overcooked word channel WITHOUT positive signalling: do speaker-side incentives let a code form that TCHR/CHR pass on?
# IPPO, 3 seeds, 3e7 steps. Arms: MOA head (weight 1); social influence on the cook's actual policy (0.5);
# social influence through the speaker's MOA head (MOA 1 + SI 0.5). Reference: results/overcooked/ps0_moa0.json.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
O=results/overcooked; M=none,naive,tchr,chr
run() { echo "### $*"; $PY her_overcooked.py "$@" 2>&1 | grep -E "^layout|^none|^naive|^ad|^tchr|^chr|Error|error" ; }
run --seeds 3 --timesteps 3e7 --ps 0 --moa 1 --methods $M --out $O/ps0_moa1.json
run --seeds 3 --timesteps 3e7 --ps 0 --si 0.5 --si_src policy --methods $M --out $O/ps0_si.json
run --seeds 3 --timesteps 3e7 --ps 0 --moa 1 --si 0.5 --si_src moa --methods $M --out $O/ps0_moasi.json
echo DONE
