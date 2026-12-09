#!/bin/bash
# Matched-agent reruns of the four-task comparison: speaker and listener are separate networks of the same architecture
# with the same exploration policy. Rules: no relabeling, standard HER, TCHR, CHR (relabeled samples only, the speaker's
# noiseless word) and all-message replay as an upper bound. 3 runs x 32 seeds (seed keys 0, 1, 2).
# Discrete speaker-listener is in results/chr_t_sep (run_chr_t.sh, run_chr_rel.sh, run_her_sep.sh).
# Usage: run_matched_tasks.sh cont|ref|door
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
O=results/matched; mkdir -p $O
f() { grep -vE "^Importing|^Submoduled"; }
case $1 in
  cont) for s in 0 1 2; do echo "### cont s$s"; $PY her_sl_cont.py --seed $s --seeds 32 --spk_hidden 128 --match_noise 1 \
          --methods none,naive,consistent,canon_rel,post_all --out $O/cont_s$s.json 2>&1 | f; done ;;
  ref)  for s in 0 1 2; do echo "### ref s$s"; $PY her_ref.py --seed $s --reward sparse --ontarget --mixer vdn --seeds 32 \
          --net separate --methods none,naive,consistent,chr,post_all --out $O/ref_s$s.json 2>&1 | f; done ;;
  door) for s in 0 1 2; do echo "### door s$s"; $PY her_door.py --seed $s --seeds 32 --net separate \
          --methods none,naive,consistent,chr,post_all --out $O/door_s$s.json 2>&1 | f; done ;;
esac
echo "MATCHED_$1_DONE"
