#!/bin/bash
# CHR vs CHR + CSR (chr_csr, csr_ratio 1.0, rho 0.8) on the paper's six discrete S-L settings, 32 seeds, seed key 0, 1e7.
# PS arm = paper defaults (shared net, PS 0.1, speaker relabel all). No-PS arm (learned speakers only): separate nets,
# own-goal speaker updates, reached mask, PS 0. Fixed speakers have no PS, so one arm. K = 8 adds csr_ratio 0.5.
# MLP K = 3 with PS is results/habit/k3_ps_r08.json (same configuration), not rerun.
cd $(dirname $0)
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
O=results/csr_settings; mkdir -p $O
C="--seeds 32 --seed 0 --timesteps 1e7 --neval 50 --probe 1 --ratio 0.8 --csr_ratio 1.0"
NOPS="--net separate --spk_relabel own --spk_mask reached --ps 0"
run() { o=$1; shift; echo "### $o $*"; $PY her_slk.py $C "$@" --out $O/$o.json 2>&1 | grep -vE "^Importing|^Submoduled|cuda_timer"; }
run ps_attn_K3   --k 3 --listener attn --methods canon,chr_csr
run ps_attn_K8   --k 8 --listener attn --methods canon,chr_csr
for q in 0.5 0.75 0.9; do run fixed_q${q}_K3 --k 3 --listener attn --fixed_speaker $q --methods canon,chr_csr; done
run nops_mlp_K3  --k 3 $NOPS --methods canon,chr_csr
run nops_attn_K3 --k 3 --listener attn $NOPS --methods canon,chr_csr
run nops_attn_K8 --k 8 --listener attn $NOPS --methods canon,chr_csr
run ps_attn_K8_s05   --k 8 --listener attn --csr_ratio 0.5 --methods chr_csr
run nops_attn_K8_s05 --k 8 --listener attn $NOPS --csr_ratio 0.5 --methods chr_csr
echo DONE
