#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
out=moa_replay/p1_message_ablation/extra32
mkdir -p "$out"
py=${PYTHON:-python3}
export MPLCONFIGDIR=/tmp/p1mpl XDG_CACHE_HOME=/tmp/p1cache
trap 'echo "$(date) stopped at line $LINENO" >&2' ERR
shasum -a 256 her_slk.py
for root in 6120701 6120702 6120703 6120704; do
  for mode in original_goal zero base; do
    file="$out/${root}_$mode.json"
    if [[ -s $file ]]; then continue; fi
    case "$mode" in
      original_goal) opts=(--moa 1 --moa_message original_goal);;
      zero) opts=(--moa 0 --keep_moa_head);;
      base) opts=(--moa 0);;
    esac
    echo "$(date) starting $root $mode"
    "$py" -u her_slk.py --k 8 --listener attn --methods canon "${opts[@]}" --seeds 8 --seed "$root" --timesteps 10000000 --out "$file.partial"
    mv "$file.partial" "$file"
  done
done
echo "$(date) finished all 12 jobs"
