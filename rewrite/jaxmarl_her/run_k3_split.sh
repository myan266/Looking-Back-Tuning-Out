#!/bin/bash
# K = 3 without PS: is the remaining failure listener-side or speaker-side? CHR + CSR (rho 0.5, swap 1.0), 32 seeds.
#  fixed speaker: injective from the start; one word until 40% then injective (the habit trap at K = 3)
#  learned speaker: one-hot goal input (M20 diagnostic) and 3e7 steps (slowness)
cd $(dirname $0)
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
C="--k 3 --seeds 32 --neval 50 --probe 1 --ratio 0.5 --csr_ratio 1.0"
L="$C --net separate --spk_relabel own --spk_mask reached --ps 0"
run() { o=$1; shift; echo "### $o $*"; $PY her_slk.py "$@" --out results/habit/$o.json; }
run k3_fixed_inj      $C --timesteps 1e7 --fixed_speaker 1.0 --fixed_eps 1 --methods canon,chr_csr
run k3_fixed_pool04   $C --timesteps 1e7 --fixed_speaker 1.0 --fixed_eps 1 --fixed_map_early 0,0,0 --map_switch 0.4 --methods canon,chr_csr
run k3_onehot         $L --timesteps 1e7 --goal_obs onehot --methods canon,chr_csr
run k3_chrcsr_3e7     $L --timesteps 3e7 --methods chr_csr
echo DONE
