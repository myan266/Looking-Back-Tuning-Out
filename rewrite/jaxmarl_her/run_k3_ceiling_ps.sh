#!/bin/bash
# K = 3: (1) listener ceiling under a fixed injective code at 3e7 (CHR vs CHR + CSR);
# (2) does CSR remove PS's dead words? PS 0.1 main setting (shared net, speaker relabel all, rho 0.8): CHR vs CHR + CSR.
cd $(dirname $0)
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
C="--k 3 --seeds 32 --neval 50 --probe 1"
run() { o=$1; shift; echo "### $o $*"; $PY her_slk.py "$@" --out results/habit/$o.json; }
run k3_fixed_inj_3e7 $C --timesteps 3e7 --fixed_speaker 1.0 --fixed_eps 1 --ratio 0.5 --csr_ratio 1.0 --methods canon,chr_csr
P="$C --timesteps 1e7 --net shared --spk_relabel all --ps 0.1"
run k3_ps_r08 $P --ratio 0.8 --csr_ratio 1.0 --methods canon,chr_csr
run k3_ps_r05 $P --ratio 0.5 --csr_ratio 1.0 --methods canon,chr_csr
echo DONE
