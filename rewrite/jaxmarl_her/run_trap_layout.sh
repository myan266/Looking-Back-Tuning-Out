#!/bin/bash
# H1' (achievement diversity): fixed landmark layout, so a word-deaf listener reaches the same landmark every episode
# (as the cook in Overcooked delivers the same recipe first). Discrete S-L, MLP K=3, PS 0.1, radius 0.1, 32 seeds, 1e7.
# Random-layout reference: results/traps/radius0.1.json. rho 0.8 and 0.3.
export XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.10
FL=${FL:-1}
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
for rho in 0.8 0.3; do
  M=none,naive,consistent,canon; [ $rho = 0.3 ] && M=naive,consistent,canon
  echo "### fixed layout $FL, rho $rho"
  $PY her_slk.py --k 3 --seeds 32 --fixed_layout $FL --ratio $rho --timesteps 1e7 --methods $M \
    --out results/traps/fixed${FL}_rho$rho.json 2>&1 | grep "^K="
done
echo DONE
