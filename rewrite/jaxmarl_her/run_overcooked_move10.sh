#!/bin/bash
# Overcooked-V2 test_time_simple as published (movement channel only), 3 seeds, 1e7, no MOA.
# rho 0.8 (paper) for every rule; rho 0.3 for TCHR/CHR (M7: concentration is rho-driven).
cd "$(dirname "$0")"
export XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.80
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
O=results/overcooked
echo "### move rho 0.8"; $PY her_overcooked.py --channel move --seeds 3 --timesteps 1e7 --methods none,naive,ad,tchr,chr --out $O/move10_rho0.8.json
echo "### move rho 0.3"; $PY her_overcooked.py --channel move --seeds 3 --timesteps 1e7 --ratio 0.3 --methods naive,tchr,chr --out $O/move10_rho0.3.json
echo DONE
