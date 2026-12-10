"""Trains one candidate listener-training rule and writes its summary.

Run beside her_slk.py and rules.py as
    SEARCH_ROOT=/root/search/AGENT ROUND=r01 CANDIDATE=name python3 -u search_round.py --k 8 --listener attn
The round file SEARCH_ROOT/rounds/ROUND.json holds the cohort and the candidates. A candidate has a loss body,
and optionally a replay body and the seven exploration weights of her_slk.py. Every run uses 10M steps per seed.
"""
import hashlib
import json
import os
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import her_slk as trainer
from rules import compile_rule

COHORT_OFFSET = {'dev': 0, 'val': 1000, 'confirm': 2000}
COHORT_SEEDS = {'dev': 8, 'val': 8, 'confirm': 32}
root = Path(os.environ['SEARCH_ROOT'])
round_name, candidate_name = os.environ['ROUND'], os.environ['CANDIDATE']
round_bytes = (root / 'rounds' / f'{round_name}.json').read_bytes()
round_spec = json.loads(round_bytes)
candidate = round_spec['candidates'][candidate_name]
cohort = round_spec['cohort']
goal_count = trainer.K
expected = {'k': round_spec['k'], 'listener': round_spec['listener'],
            'timesteps': 10_000_000, 'batch': 32, 'reward': 'sparse', 'gamma': 0.9}
for field, value in expected.items():
    actual = getattr(trainer.a, field)
    if actual != value:
        raise SystemExit(f"{round_name} requires --{field.replace('_', '-')}={value}; got {actual}.")
if trainer.NU * trainer.NE * trainer.T != expected['timesteps']:
    raise SystemExit("Rollout geometry does not produce exactly 10,000,000 environment steps.")
directory = root / 'results' / round_name
run_tag = os.environ.get('SEARCH_RUN_TAG')
if run_tag:
    if Path(run_tag).name != run_tag or run_tag in {'.', '..'}:
        raise SystemExit("SEARCH_RUN_TAG must be a single directory name.")
    directory /= run_tag
summary_path = directory / f'{candidate_name}.json'
arrays_path = directory / f'{candidate_name}.npz'
# Rules are written for eight goals; arange(8) is the only place where the goal count appears.
trainer.loss_rule = compile_rule('loss', candidate['loss'].replace('arange(8)', f'arange({goal_count})'))
trainer.replay_rule = compile_rule('replay', candidate.get('replay', 'return goal').replace('arange(8)', f'arange({goal_count})'))
weight_values = candidate.get('weights', [.1, .1, 0., .3, 0., 0., 0.])
if len(weight_values) != 7:
    raise SystemExit("A candidate must specify seven weights.")
if os.environ.get('SEARCH_VALIDATE_ONLY') == '1':
    print(f"{round_name}/{candidate_name}: configuration valid (no training started).")
    raise SystemExit(0)
if summary_path.exists() or arrays_path.exists():
    raise SystemExit("Result already exists. Set SEARCH_RUN_TAG to a new name for a rerun.")
if jax.default_backend() != 'gpu':
    raise SystemExit("Landmark confirmation runs require a JAX GPU backend.")
weights = jnp.array(weight_values, dtype=jnp.float32)
replay_method = candidate.get('code', 'canon')
phase = trainer.make_phase(trainer.CODE[replay_method], trainer.NU)
first_seed = 2027000000 + 10000 * goal_count + COHORT_OFFSET[cohort]


def single(seed):
    key = jax.random.PRNGKey(seed)
    _, data = phase(jax.random.fold_in(key, 1), jax.random.fold_in(key, 2), weights)
    return data['final'], data['curve'][:, 1], data['goal'], data['ordinary']


started_at = time.time()
batch = jax.jit(jax.vmap(single))
finals, curves, outcomes = [], [], []
for start in range(first_seed, first_seed + COHORT_SEEDS[cohort], 8):
    final, curve, goal, distances = jax.device_get(batch(np.arange(start, start + 8, dtype=np.uint32)))
    finals.append(final)
    curves.append(curve)
    # Per episode: the landmark the listener ends within reach of, or none.
    nearest = distances.argmin(axis=-1)
    arrived = distances.min(axis=-1) < trainer.a.radius
    outcomes.append(np.stack([(arrived & (nearest == goal)).mean(axis=1), (arrived & (nearest != goal)).mean(axis=1),
                              (~arrived).mean(axis=1)], axis=1))
final, curve, outcome = np.concatenate(finals), np.concatenate(curves), np.concatenate(outcomes)
seed_count = len(final)
summary = dict(
    candidate=candidate_name, k=goal_count, listener=trainer.a.listener, cohort=cohort, seeds=seed_count,
    run_config=dict(vars(trainer.a), round=round_name, run_tag=run_tag, replay_method=replay_method,
                    manifest_sha256=hashlib.sha256(round_bytes).hexdigest(),
                    seed_ids=list(range(first_seed, first_seed + seed_count))),
    finite=bool(np.isfinite(final).all()),
    success=float(final[:, 1].mean()), success_se=float(final[:, 1].std(ddof=1) / np.sqrt(seed_count)),
    shuffled=float(final[:, 3].mean()), distinct_words=float(final[:, 4].mean()),
    new_goal_from_start=float(final[:, 5].mean()), new_goal_after_switch=float(final[:, 7].mean()),
    old_goal_after_switch=float(final[:, 8].mean()),
    ends_at_goal=float(outcome[:, 0].mean()), ends_at_other_landmark=float(outcome[:, 1].mean()),
    ends_nowhere=float(outcome[:, 2].mean()),
    success_by_seed=[round(float(value), 4) for value in final[:, 1]],
    success_curve=[round(float(value), 3) for value in curve.mean(axis=0)],
    seconds=round(time.time() - started_at),
)
directory.mkdir(exist_ok=True, parents=True)
with arrays_path.open('xb') as f:
    np.savez_compressed(f, final=final, curve=curve, outcome=outcome)
with summary_path.open('x') as f:
    f.write(json.dumps(summary, indent=1) + '\n')
print(candidate_name, round(summary['success'], 4), flush=True)
