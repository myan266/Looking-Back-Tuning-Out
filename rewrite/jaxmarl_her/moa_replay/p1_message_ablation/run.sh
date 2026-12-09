#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
py=${PYTHON:-python3}
out=moa_replay/p1_message_ablation/results
mkdir -p "$out"
for arm in logged replay base; do
  weight=1; msg=replay
  if [[ $arm == logged ]]; then msg=logged; fi
  if [[ $arm == base ]]; then weight=0; fi
  file="$out/$arm.json"
  if [[ -s $file ]]; then continue; fi
  "$py" -u her_slk.py --k 8 --listener attn --methods canon --moa "$weight" --moa_message "$msg" \
    --seeds 8 --seed 17 --timesteps 10000000 --out "$file.partial" | tee "$out/$arm.log"
  mv "$file.partial" "$file"
done
"$py" moa_replay/p1_message_ablation/report.py
