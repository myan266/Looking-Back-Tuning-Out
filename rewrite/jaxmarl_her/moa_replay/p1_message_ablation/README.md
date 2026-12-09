# P1 · Does MOA need the canonical word?

Run from rewrite/jaxmarl_her. The trainer is based on myan266/Looking-Back-Tuning-Out 0daa3ab. Required files are her_slk.py and moa_replay/p1_message_ablation/{run.sh,test_input.py,report.py}. CPU smoke environment was Python 3.12.7, JAX/jaxlib 0.4.38, JaxMARL 0.2.0, Flax 0.10.4, Optax 0.2.4. Check the actual accelerator before training. These CPU versions are not a tested GPU installation recipe.

```sh
export PYTHON=python3
"$PYTHON" -c 'import jax; print(jax.devices())'
"$PYTHON" moa_replay/p1_message_ablation/test_input.py
bash moa_replay/p1_message_ablation/run.sh
```

The script runs three conditions sequentially and skips completed JSONs under moa_replay/p1_message_ablation/results. Use an empty results directory for a different environment or code version. If interrupted, rerun the script to restart the unfinished arm from scratch. The trainer saves no intermediate checkpoints. To regenerate summaries run python moa_replay/p1_message_ablation/report.py.

All arms use learned speaker, attention listener, K=8, sparse CHR (ratio 0.8), 10M steps per training key, root 17 split into eight slots, no SI. Primary contrast is replay minus logged final success. Replay and logged both use weight 1, identical architecture and key schedule. Logged replaces only the action classifier's message slice with the observed training channel at that time, zero at t=0. Both predict the same recorded action on a given transition. TD input and target construction are unchanged. Different gradients can change subsequent experience. Base uses weight 0 and the original smaller output architecture, so it is contextual, not a parameter-matched control.

Secondary measures include normal minus shuffled success, follow rates, mean over 20 evaluations and last-window MI. Rates are fractions. Intervals are exploratory paired percentile bootstraps of eight training slots (10,000 draws). A positive primary contrast supports a benefit of canonical conditioning in this setting. A near-zero estimate cannot establish equivalence. This design does not separate removal of speaker noise from hindsight reassignment, nor does it identify why None + MOA fails.

## Independent 32-pair confirmation

Run bash moa_replay/p1_message_ablation/run32.sh from rewrite/jaxmarl_her with PYTHON set to the JAX interpreter, then python3 moa_replay/p1_message_ablation/plot32.py with Matplotlib. The script skips completed JSONs. The run log records the trainer hash. Roots 6120701–6120704 each supplied eight paired keys, disjoint from P0 and the eight-pair screen. The three follow-up controls use the same keys. See ../ANALYSIS.md for the complete five-arm results. See confirm32/effects.csv for percentile intervals from 10,000 resamples of 32 pairs, RNG seed 20261207. Secondary analyses are descriptive. The curve and final evaluation use separate draws.

Holding CHR's TD replay rule fixed, conditioning the auxiliary action predictor on the canonical replay word increased final success from 66.2% to 88.4% (22.2 percentage points, paired 95% bootstrap interval 14.2–30.5). The gain was positive in 26 of 32 pairs. Success with shuffled words changed by 0.35 points (−0.10 to 0.81). The results support a benefit of matching auxiliary inputs to replay. This contrast jointly changes treatment of hindsight goals and denoising of unchanged goals, and the trained policies can collect different trajectories. It cannot distinguish those mechanisms or isolate speaker adaptation.
