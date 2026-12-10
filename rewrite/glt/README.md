# Goal-grounded listener training (GLT)

GLT is the listener-training method of the paper. The archived landmark runs use single-goal CHR-1
(`canon`), not all-message CHR (`post_all`). CHR-1 sets the replayed message; GLT changes collection and the loss. With `h` the
Huber function (threshold 1), `Y_g` the TD target under goal `g` clipped to `[0, 1/(1-gamma)]`, `k` the replayed goal
and `c(g)` the speaker's canonical word for goal `g`, the listener minimizes

    2 h(Q(s, c(k), a) - Y_k)  +  2 L_word  +  0.6 L_sup

on data in which a scripted navigator steers 10% of the training episodes to a uniformly drawn landmark.

| Part | What it does |
|---|---|
| Supervision | `L_sup`: squared error of the displacement head against the offset to the landmark that the logged word names |
| Unused words | inside `L_sup`: the i-th unused word is paired with the i-th goal that still shares its word |
| Exploration | the navigator share of 10% |
| Every goal’s current word | `L_word = (1/K) sum_g h(Q(s, c(g), a) - Y_g)`: the recorded action is trained under the canonical word of every goal, with that goal's own reward. Shared words repeat the Q input; unused words have no direct TD term. |
| Bounded targets | Huber loss and clipped targets in every TD term |

The loss has no move-imitation term. The replay data include scripted navigation trajectories.

## Layout

| Path | Contents |
|---|---|
| `landmarks/` | Speaker-listener task with K landmarks, attention listener: trainer (`her_slk.py`), rule compiler (`rules.py`), runner (`search_round.py`), pinned environment (`environment.txt`) |
| `landmarks/rounds/` | Round files. Each holds the candidates of one run as loss, replay rule and exploration weights. `b21`, `b22`, `b23`: K = 8, 12, 16 with the reference arms and the GLT variants. `b27`, `b26`, `b25`: the owner-goal variant at K = 8, 12, 16. `b31`, `b32`, `b33`: leave-one-out ablation at K = 8, 12, 16. `b37`: replay-rule control at K = 16 |
| `landmarks/results/` | One summary per candidate: success, per-seed success, learning curve, where episodes end, message interventions |
| `reference/`, `door/`, `dialogue/` | Two-way reference, hold the door and three-turn dialogue: trainer with the GLT options, the launcher, the batch files that define each variant, and `results/` (summary and log per variant) |

In the round files GLT is the candidate `codex_no_teacher`; `no_teacher_start` is the version with original-goal
supervision. The candidate names are the ones the runs were logged under.

## Number of goals (attention listener, 32 held-out seeds, 10M steps per seed)

Success, mean ± standard error.

| Training | K=8 | K=12 | K=16 |
|---|---|---|---|
| CHR-1 | 0.590 ± 0.036 | 0.544 ± 0.024 | 0.008 ± 0.001 |
| CHR-1 + supervision + exploration | 0.841 ± 0.016 | 0.718 ± 0.016 | 0.028 ± 0.016 |
| CHR-1 + supervision + exploration + clipped targets | 0.827 ± 0.017 | 0.704 ± 0.019 | 0.336 ± 0.025 |
| CHR-1 + GLT, original-goal supervision | 0.964 ± 0.011 | 0.919 ± 0.012 | 0.793 ± 0.054 |
| **CHR-1 + GLT** (the rule in the paper) | 0.992 ± 0.005 | 0.958 ± 0.017 | 0.930 ± 0.012 |
| CHR-1 + GLT, TD on owner goals only, navigator 30% | 0.995 ± 0.004 | 0.998 ± 0.002 | 0.893 ± 0.033 |
| With a scripted-move teacher (upper reference) | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.996 ± 0.002 |

## Leave-one-out (same 32 seeds)

Each row removes one part of GLT and changes nothing else. The first row repeats the full rule in the same round, so
its distance from the table above shows how much two runs of one rule differ.

| Rule | K=8 (`b31`) | K=12 (`b32`) | K=16 (`b33`) |
|---|---|---|---|
| Full GLT (repeat of the rule above) | 0.979 ± 0.008 | 0.977 ± 0.009 | 0.938 ± 0.011 |
| without supervision | 0.884 ± 0.015 | 0.829 ± 0.018 | 0.725 ± 0.016 |
| without the unused-word pairing | 0.860 ± 0.028 | 0.917 ± 0.025 | 0.734 ± 0.024 |
| without navigator exploration | 0.975 ± 0.008 | 0.935 ± 0.011 | 0.867 ± 0.016 |
| without the every-word TD term | 0.942 ± 0.014 | 0.870 ± 0.023 | 0.722 ± 0.048 |
| without bounded targets (squared error, no clip) | 0.977 ± 0.010 | 0.937 ± 0.014 | 0.059 ± 0.021 |
| without the clip only | 0.979 ± 0.008 | 0.975 ± 0.010 | 0.882 ± 0.034 |
| without the Huber loss only | 0.967 ± 0.010 | 0.937 ± 0.014 | 0.796 ± 0.023 |

## Replay rule of the sampled-goal term (K=16, `b37`, same 32 seeds)

Each row keeps the GLT loss, the every-word TD term, supervision, the navigator share and the update budget, and
changes only the replay rule of the first TD term (the candidate field `code`). The difference is paired by seed
against the full GLT run of `b33`.

| Replay rule of the first term | Success | Full GLT minus this row | Shuffled messages | Words used |
|---|---|---|---|---|
| CHR-1 (`canon`, the `glt` run of `b33`) | 0.938 ± 0.011 | | 0.068 | 15.9 |
| TCHR (`consistent`) | 0.720 ± 0.033 | 0.218 ± 0.036 | 0.066 | 13.6 |
| Standard relabeling (`naive`) | 0.704 ± 0.023 | 0.235 ± 0.024 | 0.063 | 13.8 |
| No relabeling (`none`) | 0.647 ± 0.023 | 0.292 ± 0.027 | 0.056 | 13.7 |

## Other tasks (32 new seeds)

The 0.214 reference and 0.317 hold-the-door endpoints are the original CHR-1 baselines
(`confirm_canon`). The augmented recipes are task-specific.

| Task and matched additions | CHR-1 | TCHR | No relabeling | Standard relabeling |
|---|---:|---:|---:|---:|
| Reference: original-goal/spare supervision, navigator, Huber and all-goal TD | 0.980 | 0.957 | 0.918 | 0.682 |
| Hold the door: 30% navigator only | 0.981 | 0.961 | 0.941 | 0.647 |

The matched reference runs are `confirm_full` and `confirm_full_other_rules`; the door runs are
`confirm_navigator30` and `confirm_rules_navigator30`. Separately, `refined_decode` reported
0.988 on reference and 0.992 on hold the door under a different recipe. The archived 0.988
precedes masking surplus reference words and does not measure the corrected trainer. The door
recipe also applies Huber to the speaker's door-action TD. The batch files record each recipe.

Dialogue (three turns, original-goal supervision with weight 0.3): `k3_base` and `k3_full` (three goals), `oracle_base_confirm`
and `oracle_full_confirm` (eight goals, truthful speaker), `base_confirm` and `full_confirm` (eight goals, learned
speaker). The last line of each log gives the success.

## Running

Install `landmarks/environment.txt` (JAX 0.4.38 with CUDA 12, JaxMARL 0.2.0) on a GPU machine. One candidate of one
round, from `landmarks/`:

    SEARCH_ROOT=. ROUND=b21 CANDIDATE=codex_no_teacher SEARCH_RUN_TAG=rerun1 python3 -u search_round.py --k 8 --listener attn

The number of goals must match the `k` of the round file. The cohort `confirm` in the round file selects the 32
held-out seeds. The other tasks run through `run_variant.sh NAME [arguments]` with the arguments in the batch files.

The runner rejects settings incompatible with the manifest and archived loss. Set `SEARCH_VALIDATE_ONLY=1`
for a configuration check without starting training. Use a fresh `SEARCH_RUN_TAG` when rerunning an archived
candidate; existing artifacts are not overwritten.
