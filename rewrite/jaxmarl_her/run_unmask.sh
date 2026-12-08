#!/bin/bash
# M22 causal test: lift the reached mask after warm-up so failures of a pooled word reach the speaker's values
cd $(dirname $0)
B="--k 3 --seeds 32 --ps 0 --timesteps 1e7 --neval 50 --probe 1 --net separate --spk_relabel own --spk_mask reached --methods consistent,canon"
for u in 0.5 0.7; do
  echo "### unmask at $u"
  /tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python her_slk.py $B --spk_mask_until $u --out results/pool/unmask_${u}.json
done
echo DONE
