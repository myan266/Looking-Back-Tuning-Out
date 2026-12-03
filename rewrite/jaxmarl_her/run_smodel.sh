#!/bin/bash
# Speaker-free CHR: the listener's own speaker model from logged (stored goal, message) pairs, no speaker access.
# smodel: every sample's message -> model's word for its reward goal (discrete: recency-weighted most likely word,
# relabeling only to goals the model is confident about; continuous: running per-goal median); smodel_rel: relabeled
# samples only; smean (continuous): running per-goal mean. 3 runs x 32 seeds, seed keys 0,1,2, paired with
# results/canon_rep (CHR, TCHR, none, standard). q=0.5 is a correctness check (the model's word is the goal's word).
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
S=32; O=results/smodel; M=smodel,smodel_rel
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
for s in 0 1 2; do
  run --seed $s --k 8 --seeds $S --listener attn --methods $M --out $O/attn_K8_s$s.json
  run --seed $s --k 3 --seeds $S --methods $M --out $O/mlp_K3_s$s.json
  run --seed $s --k 3 --seeds $S --listener attn --methods $M --out $O/attn_K3_s$s.json
  run --seed $s --k 3 --seeds $S --listener attn --fixed_speaker 0.5 --methods $M --out $O/attn_q0.5_K3_s$s.json
done
for s in 0 1 2; do
  echo "### continuous S-L seed $s"
  $PY her_sl_cont.py --seed $s --seeds $S --methods smodel,smodel_rel,smean --out $O/cont_sl_s$s.json 2>&1 | grep -vE "^Importing|^Submoduled"
done
echo DONE
