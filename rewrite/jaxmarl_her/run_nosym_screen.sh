#!/bin/bash
# Symmetry-free fixes for the early-habit trap (ONTOLOGY M22 items 10, 16): chr_bal (arrival-balanced relabeling) and
# chr_sens (relabel only word-sensitive episodes), seed key 0, 32 seeds, 1e7. Baselines (CHR, CHR+CSR) are the
# same-configuration runs named in analyze_nosym.py.
cd $(dirname $0)
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
O=results/nosym; mkdir -p $O
C="--seeds 32 --seed 0 --timesteps 1e7 --neval 50 --probe 1 --methods chr_bal,chr_sens"
NOPS="--net separate --spk_relabel own --spk_mask reached --ps 0"
run() { o=$1; shift; echo "### $o $*"; $PY her_slk.py $C "$@" --out $O/$o.json 2>&1 | grep -vE "^Importing|^Submoduled|cuda_timer"; }
run fixed_pool04 --k 2 --fixed_speaker 1.0 --fixed_eps 1 --fixed_map_early 0,0 --map_switch 0.4
run ps_mlp_K3    --k 3 --ratio 0.8
run ps_attn_K8   --k 8 --listener attn --ratio 0.8
run nops_mlp_K2  --k 2 $NOPS --ratio 0.8
run nops_mlp_K3  --k 3 $NOPS --ratio 0.8
echo DONE
