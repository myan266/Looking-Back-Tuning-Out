#!/bin/bash
# All-message replay on reference (sparse, on-target, VDN) and continuous S-L, 3 runs x 32 seeds (keys 0, 1, 2),
# pairing with the existing none/standard/TCHR/CHR replicates in results/canon_rep.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
O=results/all_rep; mkdir -p $O
f() { grep -vE "^Importing|^Submoduled"; }
for s in 0 1 2; do
  echo "### ref s$s"; $PY her_ref.py --seed $s --reward sparse --ontarget --mixer vdn --seeds 32 --methods post_all --out $O/ref_s$s.json 2>&1 | f
done
for s in 0 1 2; do
  echo "### cont s$s"; $PY her_sl_cont.py --seed $s --seeds 32 --methods post_all --out $O/cont_sl_s$s.json 2>&1 | f
done
echo AMR_TASKS_DONE
