#!/bin/bash
# Replicates (seed keys 1, 2) of the PS arm of run_csr_settings.sh: CHR vs CHR + CSR, MLP K=3, attention K=3 and K=8.
cd $(dirname $0)
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
O=results/csr_settings; C="--seeds 32 --timesteps 1e7 --neval 50 --probe 1 --ratio 0.8 --csr_ratio 1.0 --methods canon,chr_csr"
run() { o=$1; shift; echo "### $o $*"; $PY her_slk.py $C "$@" --out $O/$o.json 2>&1 | grep -vE "^Importing|^Submoduled|cuda_timer"; }
for s in 1 2; do
  run rep_ps_mlp_K3_s$s  --seed $s --k 3
  run rep_ps_attn_K3_s$s --seed $s --k 3 --listener attn
  run rep_ps_attn_K8_s$s --seed $s --k 8 --listener attn
done
echo DONE
