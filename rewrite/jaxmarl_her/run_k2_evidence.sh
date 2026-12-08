#!/bin/bash
# (2) K = 2, no PS: does the full solution reach a signalling system where Lewis-game theory says reinforcement learners do
#     (Argiento et al. 2009)? Reached mask (current solution) and evidence mask, vs standard HER and no relabeling; PS 0.1 ref.
# (4) speaker evidence mask at K = 3: train the speaker only on episodes whose outcome would change with the word
cd $(dirname $0)
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
SEP="--seeds 32 --timesteps 1e7 --neval 50 --probe 1 --net separate --spk_relabel own"
run() { o=$1; shift; echo "### $o $*"; $PY her_slk.py "$@" --out $o; }
run results/k2/reached_ps0.json      --k 2 $SEP --ps 0   --spk_mask reached  --methods none,naive,consistent,canon
run results/k2/evidence_ps0.json     --k 2 $SEP --ps 0   --spk_mask evidence --methods consistent,canon
run results/k2/reached_ps01.json     --k 2 $SEP --ps 0.1 --spk_mask reached  --methods naive,canon
run results/pool/evidence.json       --k 3 $SEP --ps 0   --spk_mask evidence --methods consistent,canon
run results/pool/evidence_slow.json  --k 3 $SEP --ps 0   --spk_mask evidence --spk_select slow --slow_tau 0.0005 --methods consistent,canon
echo DONE
