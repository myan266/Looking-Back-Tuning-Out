# P0 · Replay and listener action prediction

Run `python3 analyze.py` from this directory. Tested with NumPy 1.26.4 and Matplotlib 3.9.2. No training, checkpoint loading or network access. Input snapshot myan266/Looking-Back-Tuning-Out at 0daa3ab. The script reads 24 archived JSONs and overwrites only the analysis outputs here.

## Suggested caption

**The effect of auxiliary action prediction depends on replay.** (A) Change in final success with MOA relative to the same replay rule without MOA, in percentage points. (B–D) Eight-goal attention listener. Message use is the success drop under shuffled messages. Goal–message information remains similar across MOA conditions within each replay rule, while message use and arrival–message information diverge. Solid lines include MOA. Points and curves average three batches of 32 training keys per condition. Bars and bands show pointwise 95% within-batch bootstrap intervals.

## Interpretation

At 1.5M steps, CHR with MOA shows 17.95 pp of message use versus 2.98 pp without it. None with MOA never exceeds 0.18 pp on average across the 20 evaluations. The aggregate pattern suggests failure to acquire a measurable benefit from messages. It cannot establish individual policy insensitivity or loss of a previously acquired protocol. The final mid-episode follow rate rises from 47.9% to 64.3% for CHR and falls from 26.3% to 12.3% for None.

In CHR the arrival MI curves cross. At 3M steps MOA has lower arrival MI despite higher message use. Arrival MI is computed from logged words and the first future hit after a sampled step, conditional on a hit. It depends on the visited replay distribution. It does not measure terminal task success. Similar goal MI cannot exclude changes in speaker codes or co-adaptation. None retains the logged goal and word. Its low MOA success cannot be attributed to HER label mismatch. P1 should change only the auxiliary observation's message, preserving first-step masking and the TD replay rule.

## Data and uncertainty

- CSV rates are fractions, MI is in bits. Multiply rate differences by 100 for pp. Methods none, naive, consistent, canon and smodel denote None, HER, TCHR, CHR and CHR-log. MOA predicts the listener's recorded move. SI is off in the MOA runs.
- summary.csv gives means and intervals. effects.csv reports MOA minus baseline and each root contrast. CHR_minus_None subtracts the None effect from the CHR effect. batches.csv and seed_metrics.csv expose the batch and training-key values. Slot is the stored array index within a root.
- success, shuffled, use, distinct, cf_follow/stay and swap_follow/stay come from the separate final evaluation. cf changes the goal word from the start, swap at halfway. GM, KM and ZM are last-window MI for logged goal and word, replay goal and replay word, and future hit and logged word. mean_success and mean_use weight the 20 curve evaluations equally. trajectories.csv uses curve and window MI only. The 10M curve point and final evaluation use different evaluation draws.
- 10,000 percentile draws (seed 20261207), resampling training slots within roots 0, 1 and 2, retaining equal batch weights. Each condition is resampled independently because identical historical initializations cannot be verified. Shared random keys may induce covariance these intervals omit. These are descriptive intervals conditional on the three roots, without multiplicity adjustment or simultaneous coverage. Do not infer onset from band separation.
- sources.json records hashes and all saved arguments relative to results/. The archived baseline files lack some newer fields. The attn root-0 baseline lacks gamma and pl, and canon_rep has legacy t0, emb and align fields. Matching stored settings and key indices do not establish identical trainer versions. Individual run commits and runtime environments are not recorded in these JSON files.
