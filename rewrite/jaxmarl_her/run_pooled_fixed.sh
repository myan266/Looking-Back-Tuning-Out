#!/bin/bash
# M22 diagnosis: listener alone under a fixed noiseless speaker with an injective code (0,1,2) vs a pooled code (0,1,1)
cd $(dirname $0)
B="--k 3 --seeds 32 --ps 0 --timesteps 1e7 --neval 50 --probe 1 --fixed_speaker 1.0 --methods naive,consistent,canon"
for m in 0,1,2 0,1,1; do
  echo "### fixed_map $m"
  /tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python her_slk.py $B --fixed_map $m --out results/pooled_fixed/map_${m//,/}.json
done
echo DONE
