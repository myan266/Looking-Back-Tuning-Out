#!/bin/bash
# Speaker-side HER: the speaker's hindsight relabels the goal and keeps the logged word, so each update moves a word's value
# for every goal at once. own: train the speaker only on the goal the word was sent for; consistent: relabel to goal kk only
# if the speaker's current word for kk is the logged word. --ps 0, benchmark colours, argmax code, 32 seeds, 1e7.
# References (spk_relabel all): results/code/mlp_K3_argmax.json, mlp_K3_separate_argmax.json, attn_K8_argmax.json.
export XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.10
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
O=results/spkrel; M=none,naive,consistent,canon
mkdir -p $O
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
for r in own consistent; do
  run --k 3 --net shared --seeds 32 --ps 0 --spk_relabel $r --methods $M --out $O/mlp_K3_shared_$r.json
  run --k 3 --net separate --seeds 32 --ps 0 --spk_relabel $r --methods $M --out $O/mlp_K3_separate_$r.json
  run --k 8 --listener attn --seeds 32 --ps 0 --spk_relabel $r --methods $M --out $O/attn_K8_$r.json
done
echo DONE
