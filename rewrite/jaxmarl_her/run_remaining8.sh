#!/bin/bash
# Remaining matched runs at 8 seeds (runs already started finish at 32 seeds): continuous seed keys 1, 2; reference and
# hold the door seed key 2; HER + A&D refresh (naive_regen) on discrete S-L, K=3, seed keys 1, 2.
# Usage: run_remaining8.sh cont|ref|door|ad
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
O=results/matched; mkdir -p $O
f() { grep -vE "^Importing|^Submoduled"; }
case $1 in
  cont) for s in 1 2; do echo "### cont s$s"; $PY her_sl_cont.py --seed $s --seeds 8 --spk_hidden 128 --match_noise 1 \
          --methods none,naive,consistent,canon_rel,post_all --out $O/cont_s$s.json 2>&1 | f; done ;;
  ref)  echo "### ref s2"; $PY her_ref.py --seed 2 --reward sparse --ontarget --mixer vdn --seeds 8 --net separate \
          --methods none,naive,consistent,chr,post_all --out $O/ref_s2.json 2>&1 | f ;;
  door) echo "### door s2"; $PY her_door.py --seed 2 --seeds 8 --net separate \
          --methods none,naive,consistent,chr,post_all --out $O/door_s2.json 2>&1 | f ;;
  ad)   for s in 1 2; do echo "### ad s$s"; $PY her_slk.py --seed $s --k 3 --seeds 8 --net separate --spk_policy eps \
          --methods naive_regen --out results/chr_t_sep/ad_K3_s$s.json 2>&1 | grep -E "^K=|rror"; done ;;
esac
echo "REMAINING_$1_DONE"
