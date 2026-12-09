"""Trains one candidate listener-training rule and writes its summary.

Run beside her_slk.py and rules.py as
    SEARCH_ROOT=/root/search/AGENT ROUND=r01 CANDIDATE=name python3 -u search_round.py --k 8 --listener attn
The round file SEARCH_ROOT/rounds/ROUND.json holds the cohort and the candidates. A candidate has a loss body,
and optionally a replay body and the seven exploration weights of her_slk.py. Every run uses 10M steps per seed.
"""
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
assert trainer.a.timesteps == 10_000_000 and jax.default_backend() == 'gpu'
root = Path(os.environ['SEARCH_ROOT'])
round_name, candidate_name = os.environ['ROUND'], os.environ['CANDIDATE']
round_spec = json.loads((root / 'rounds' / f'{round_name}.json').read_text())
candidate = round_spec['candidates'][candidate_name]
cohort = round_spec['cohort']
goal_count = trainer.K
# Rules are written for eight goals; arange(8) is the only place where the goal count appears.
trainer.loss_rule = compile_rule('loss', candidate['loss'].replace('arange(8)', f'arange({goal_count})'))
trainer.replay_rule = compile_rule('replay', candidate.get('replay', 'return goal').replace('arange(8)', f'arange({goal_count})'))
weights = jnp.array(candidate.get('weights', [.1, .1, 0., .3, 0., 0., 0.]), dtype=jnp.float32)
assert weights.shape == (7,)
phase = trainer.make_phase(trainer.CODE['canon'], trainer.NU)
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
directory = root / 'results' / round_name
directory.mkdir(exist_ok=True, parents=True)
np.savez_compressed(directory / f'{candidate_name}.npz', final=final, curve=curve, outcome=outcome)
(directory / f'{candidate_name}.json').write_text(json.dumps(summary, indent=1) + '\n')
print(candidate_name, round(summary['success'], 4), flush=True)
