#!/bin/bash
# Appendix comparisons with matched agents: separate MLP speaker and listener, both eps-greedy, K=3, 8 seeds, seed keys
# 0, 1, 2. Usage: run_matched_app.sh rules|pl01|pl001|dense
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
O=results/matched_app; mkdir -p $O
C="--k 3 --seeds 8 --net separate --spk_policy eps"
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|rror"; }
for s in 0 1 2; do
  case $1 in
    rules) run --seed $s $C --methods none,regen,naive,naive_regen,consistent,canon_rel,borrow_gate,smodel_rel,mask,masknull,maskdiff,reweight --out $O/rules_s$s.json ;;
    pl01)  run --seed $s $C --pl 0.1 --methods naive,consistent --out $O/pl0.1_s$s.json ;;
    pl001) run --seed $s $C --pl 0.01 --methods naive,consistent --out $O/pl0.01_s$s.json ;;
    dense) run --seed $s $C --reward dense --methods none,regen,naive,naive_regen,consistent,canon_rel --out $O/dense_s$s.json ;;
  esac
done
echo "APP_$1_DONE"
