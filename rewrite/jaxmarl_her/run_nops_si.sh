#!/bin/bash
# Without positive signalling: can a speaker-side incentive form the code that TCHR/CHR then pass on?
# Discrete S-L, sparse, rho=0.8, 32 seeds, 1e7 steps, --ps 0. Arms: MOA head only (weight 0.1; weight 1 collapsed the
# shared MLP in the earlier screen); social influence on the listener's Q-values (Jaques et al. 2019, --si 0.5);
# social influence through the MOA head (--moa 0.1 --si 0.5). MLP K=3 and attention K=8.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
O=results/nops; M=none,naive,consistent,canon
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
for cfg in "moa:--moa 0.1 --si 0" "si:--moa 0 --si 0.5" "moasi:--moa 0.1 --si 0.5"; do
  n=${cfg%%:*}; f=${cfg#*:}
  run --k 3 --seeds 32 --ps 0 $f --methods $M --out $O/mlp_K3_$n.json
  run --k 8 --seeds 32 --ps 0 --listener attn $f --methods $M --out $O/attn_K8_$n.json
done
run --k 8 --seeds 32 --ps 0 --listener attn --methods $M --out $O/attn_K8_ref.json
echo DONE
