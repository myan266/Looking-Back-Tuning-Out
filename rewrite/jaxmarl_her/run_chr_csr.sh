#!/bin/bash
# CHR + CSR together (chr_csr): CHR relabels w.p. ratio with canonical words; samples kept under their original goal get
# the CSR swap w.p. csr_ratio. Learned speaker, no PS, 32 seeds, 1e7, K = 2 and 3. Compare results/habit/learned_k*.
cd $(dirname $0)
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
L="--seeds 32 --timesteps 1e7 --neval 50 --probe 1 --net separate --spk_relabel own --spk_mask reached --ps 0 --methods chr_csr"
for k in 2 3; do
  run() { o=$1; shift; echo "### k$k $o $*"; $PY her_slk.py --k $k $L "$@" --out results/habit/chrcsr_k${k}_$o.json; }
  run r08_s05 --ratio 0.8 --csr_ratio 0.5
  run r08_s1  --ratio 0.8 --csr_ratio 1.0
  run r05_s1  --ratio 0.5 --csr_ratio 1.0
done
echo DONE
