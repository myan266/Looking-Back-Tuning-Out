#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
out=moa_replay/p1_message_ablation/confirm32
mkdir -p "$out"
py=${PYTHON:-python3}
"$py" -u - <<'PY'
import jax, numpy as np, hashlib
from pathlib import Path
keys=lambda r,n:jax.random.split(jax.random.PRNGKey(r),n)
k=np.vstack([keys(r,8) for r in range(6120701,6120705)]+[keys(17,8)]+[keys(r,32) for r in range(3)])
assert len(np.unique(k,axis=0))==len(k)
print(jax.devices(), 'disjoint keys verified',hashlib.sha256(Path('her_slk.py').read_bytes()).hexdigest())
PY
for root in 6120701 6120702 6120703 6120704; do
  for mode in logged replay; do
    file="$out/${root}_$mode.json"
    if [[ -s $file ]]; then continue; fi
    echo "$(date) starting $root $mode"
    "$py" -u her_slk.py --k 8 --listener attn --methods canon --moa 1 --moa_message "$mode" --seeds 8 --seed "$root" --timesteps 10000000 --out "$file.partial"
    mv "$file.partial" "$file"
  done
done
"$py" moa_replay/p1_message_ablation/report32.py
