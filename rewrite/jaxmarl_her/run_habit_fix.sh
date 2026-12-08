#!/bin/bash
# Early-habit trap (ONTOLOGY M22 item 10): does CSR with canonical words (swap the goal's and the reached landmark's
# positions in the listener's replay, so the habit trajectory reaches the goal under the goal's word) break it?
# Held goal-consistent speaker exploration as a reference. No PS, 32 seeds, 1e7.
cd $(dirname $0)
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
C="--seeds 32 --timesteps 1e7 --neval 50 --probe 1"
L="$C --net separate --spk_relabel own --spk_mask reached --ps 0"
run() { o=$1; shift; echo "### $o $*"; $PY her_slk.py "$@" --out results/habit/$o.json; }
run fixed_pool04 --k 2 $C --fixed_speaker 1.0 --fixed_eps 1 --fixed_map_early 0,0 --map_switch 0.4 --methods canon,csr_canon
run learned_k2   --k 2 $L --methods consistent,canon,csr,csr_canon
run learned_k3   --k 3 $L --methods canon,csr_canon
run held_k2      --k 2 $L --spk_explore goal --explore_period 1000000000 --methods canon,csr_canon
run held_k3      --k 3 $L --spk_explore goal --explore_period 1000000000 --methods canon,csr_canon
echo DONE
