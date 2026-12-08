#!/bin/bash
# One relabeling rule for both agents (--spk_relabel match): none = no relabeling for either; standard = relabel both,
# keep words; TCHR = listener's word redrawn, speaker's relabeled sample weighted by pi_s(word | new goal); CHR = listener's
# word canonical, speaker's relabeled sample kept iff its word is the canonical word for the new goal.
# --ps 0, benchmark colours, argmax code, 32 seeds; 1e7 for three settings, 5e7 for MLP K=3 shared.
export XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.10
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
O=results/spkrel; M=none,naive,consistent,canon
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
B="--seeds 32 --ps 0 --spk_relabel match --methods $M"
run --k 3 --net shared $B --out $O/mlp_K3_shared_match.json
run --k 3 --net separate $B --out $O/mlp_K3_separate_match.json
run --k 8 --listener attn $B --out $O/attn_K8_match.json
run --k 3 --net shared --timesteps 5e7 $B --out $O/mlp_K3_shared_match_T5e7.json
echo DONE
