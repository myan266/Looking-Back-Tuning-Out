#!/bin/bash
# One replay rule for both agents: the speaker trains on the listener's samples with the same reward goal
# (--spk_relabel hindsight: on-target w.p. ratio, else the original goal; plain HER on its word since it sees the goal),
# with and without the positive-signalling crutch. Then the self-normalised likelihood-ratio door rule (post_is).
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
until grep -q V2_DONE results/prr/v2.log; do sleep 30; done
S=8; O=results/prr; M=none,consistent,canon,post
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
for ps in 0.1 0; do
  run --seed 7 --k 3 --seeds $S --spk_relabel hindsight --ps $ps --methods $M --out $O/uni_mlp_K3_ps$ps.json
  run --seed 7 --k 8 --seeds $S --listener attn --spk_relabel hindsight --ps $ps --methods $M --out $O/uni_attn_K8_ps$ps.json
done
echo "### door post_is (self-normalised)"
$PY her_door.py --seed 7 --seeds 8 --methods post_is --out $O/screen_door_is2.json 2>&1 | grep -E "success|Error|Traceback"
echo UNI_DONE
