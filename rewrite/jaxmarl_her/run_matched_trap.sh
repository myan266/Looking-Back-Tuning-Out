#!/bin/bash
# Trap-section and appendix reruns with matched agents (separate speaker and listener networks of the same architecture
# and exploration; a fixed speaker has no network), 8 seeds. Usage: run_matched_trap.sh scaleL|scaleP|scaleA|ratio|switch|abl
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
O=results/matched_trap; mkdir -p $O
C="--seeds 8 --net separate --spk_policy eps"
M="none,naive,consistent,canon_rel"
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|rror"; }
case $1 in
  scaleL) for k in 5 8; do run --seed 0 --k $k $C --methods $M --out $O/learned_mlp_K$k.json; done ;;
  scaleP) for k in 3 5 8; do run --seed 0 --k $k $C --fixed_speaker 1.0 --methods $M --out $O/perfect_mlp_K$k.json; done ;;
  scaleA) for k in 3 5 8 12; do run --seed 0 --k $k --seeds 8 --listener attn --fixed_speaker 1.0 --methods $M --out $O/perfect_attn_K$k.json; done ;;
  ratio)  for r in 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9; do run --seed 0 --k 3 $C --ratio $r --methods naive,consistent,canon_rel --out $O/ratio_$r.json; done ;;
  switch) for spec in "none none" "none naive" "none consistent" "naive consistent" "naive canon_rel"; do set -- $spec
            run --seed 0 --k 3 $C --timesteps 2e7 --switch_at 0.5 --methods $1 --after $2 --out $O/switch_$1_to_$2.json; done; set -- switch ;;
  abl)    run --seed 0 --k 3 $C --ps 0 --methods $M --out $O/abl_nops.json ;;
esac
echo "TRAP_$1_DONE"
