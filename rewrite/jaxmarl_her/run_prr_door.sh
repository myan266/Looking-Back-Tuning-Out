#!/bin/bash
# Screen: posterior-reward replay with a physical teammate (hold the door). post = exact expectation over the speaker's
# door action, post_is = per-goal likelihood ratio on the logged door action (clipped at 10). 8 seeds, seed key 7.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
until grep -q DONE results/prr/screen.log; do sleep 30; done
$PY her_door.py --seed 7 --seeds 8 --methods none,consistent,canon,post,post_is --out results/prr/screen_door.json 2>&1 | grep -E "success|Error|Traceback"
echo DOOR_DONE
