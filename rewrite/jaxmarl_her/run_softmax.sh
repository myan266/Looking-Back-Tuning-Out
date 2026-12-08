#!/bin/bash
# K = 3 speaker symmetry breaking without PS: probability-matching (softmax) speaker with TCHR + CSR (sampled words, M13),
# three temperatures; eps-greedy TCHR + CSR control; held goal-consistent exploration with CHR + CSR. K = 2 checks.
# Replay mix rho 0.5, swap 1.0 (best K = 2 mix). 32 seeds, 1e7.
cd $(dirname $0)
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
L="--seeds 32 --timesteps 1e7 --neval 50 --probe 1 --net separate --spk_relabel own --spk_mask reached --ps 0 --ratio 0.5 --csr_ratio 1.0"
run() { o=$1; shift; echo "### $o $*"; $PY her_slk.py $L "$@" --out results/habit/$o.json; }
for k in 3 2; do
  for t in 0.02 0.05 0.1; do run sm${t}_k$k --k $k --spk_policy softmax --spk_temp $t --methods tchr_csr; done
  run eps_tchrcsr_k$k --k $k --methods tchr_csr
done
run held_chrcsr_k3 --k 3 --spk_explore goal --explore_period 1000000000 --methods chr_csr
echo DONE
