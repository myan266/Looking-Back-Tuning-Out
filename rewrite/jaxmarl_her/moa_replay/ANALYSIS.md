# Which message makes action prediction useful under CHR?

**Takeaway.** With eight goals, conditioning the auxiliary classifier on the replay goal's canonical word achieved **88.4%** success. The recorded word yielded **66.2%** and the original goal's current canonical word yielded **60.4%**. Both canonical conditions use a clean speaker code. Their 27.9 percentage point gap makes the choice of goal central to the explanation. The experiment leaves the precise learning mechanism open.

![Training curves and final success](p1_message_ablation/moa_message_ablation.png)

## 1. Why we ran P1

[P0](p0_replay_interaction/effects.csv) compared archived training conditions. At eight goals, adding MOA changed success by **−27.2 pp** without hindsight and **+23.8 pp** with CHR. Each condition pooled three batches of 32 keys. Historical trainer versions and initializations are incompletely documented. P1 asks a narrower question under fixed CHR. Which message should the action classifier see? P1 cannot directly explain the drop without hindsight.

## 2. What gets supervised

In the [attention listener](../her_slk.py), a message query attends to landmark features. The Q head and a five-class action classifier share the resulting representation and velocity input. MOA adds cross-entropy against **the listener's actual recorded move**, including exploratory moves. The auxiliary gradient reaches the classifier and the listener's attention features. It has no direct path into the speaker or the separate Q output layers. The speaker can still adapt to changes in listener behavior. With social influence disabled, evaluation selects moves through Q values alone.

Let G denote the original goal, K the goal used for this replay update, and c the current speaker's greedy code. The TD branch uses c(K) throughout. At the first step the word is masked because delivery has not happened yet. The three active arms change only the auxiliary message field on a given transition. There is no goal-classification label.

| Arm in the JSON files | Auxiliary input | Weight | Purpose |
|---|---|---:|---|
| base | Head absent | 0 | CHR alone |
| zero | Head present, loss skipped | 0 | Control for architecture and initialization effects |
| logged | Word heard during collection | 1 | Preserve the historical channel |
| original_goal | c(G) | 1 | Refresh the code while retaining the original goal |
| replay | c(K) | 1 | Match the message used by the TD branch |

**Example.** Alice intended blue, Bob heard “orange” during exploration, and Bob reached green. Suppose replay rewards green and the current code uses the color names. The three classifiers receive “orange”, “blue” and “green”, respectively. All three predict Bob's same recorded move. When K equals G the two canonical inputs coincide. Differences between logged and c(G) can reflect both exploration and code drift. “Original” alone is therefore ambiguous.

## 3. Design and provenance

- Learned speaker, eight landmarks, attention listener, sparse reward, radius 0.1, CHR method `canon`, configured relabel ratio 0.8, gamma 0.9, batch size 32, SI off. The configured ratio does not measure how often the goal actually changed. This study uses the sampled replay goal in this trainer. It does not evaluate GLT or the later all-goal objective.
- Each arm has 10M environment steps per key. Four roots 6120701–6120704 each produced eight slots. Pairing uses root and slot. The earlier eight-key pilot and P0 are excluded. Matched keys do not guarantee identical trajectories after learning diverges.
- [Core log](p1_message_ablation/confirm32/run.log) records trainer SHA-256 prefix `9b1ef54b` for logged and replay. [Follow-up log](p1_message_ablation/extra32/run.log) records `33864329` for original_goal, zero and base. The local trainer at review had prefix `80252e8d`. Saved common arguments agree after excluding output paths, keys and experimental switches. The hashes differ, so exact historical code equivalence remains unverified. Replay versus logged is the cleanest same-version comparison. Replay versus original_goal spans versions.
- [Analysis code](p1_message_ablation/report_five.py) checks arguments, column consistency, shapes and finite values. Intervals resample the 32 paired differences 10,000 times with replacement, RNG seed 20261207. These are pointwise percentile intervals with no multiplicity adjustment. The plot's marginal intervals describe individual arm means. Use the paired table for differences. The final evaluation has separate draws from the last curve point.

## 4. Results

All entries below are percentages. Use equals normal minus shuffled success in percentage points. Follow changes the indicated goal from the start. Swap changes it halfway. The training mean gives equal weight to 20 evaluations.

| Condition | Final | Shuffled | Use (pp) | Follow | Swap | Training mean |
|---|---:|---:|---:|---:|---:|---:|
| No MOA | 62.2 | 12.4 | 49.8 | 62.9 | 47.1 | 42.8 |
| Zero weight | 62.2 | 12.1 | 50.1 | 62.4 | 46.4 | 41.7 |
| Logged word | 66.2 | 12.6 | 53.6 | 66.4 | 50.2 | 42.0 |
| Original goal | 60.4 | 12.8 | 47.7 | 59.8 | 44.8 | 39.2 |
| Replay goal | **88.4** | 13.0 | **75.4** | **88.1** | **63.8** | **61.0** |

| Final success contrast | Gain (pp) | Paired 95% interval (pp) | Wins / 32 |
|---|---:|---:|---:|
| Replay − logged | +22.2 | [14.2, 30.5] | 26 |
| Replay − original goal | +27.9 | [18.5, 37.5] | 27 |
| Replay − zero | +26.2 | [19.2, 33.2] | 29 |
| Replay − base | +26.2 | [18.2, 34.4] | 28 |
| Logged − base | +4.0 | [−6.4, 14.5] | 17 |
| Original goal − logged | −5.8 | [−15.0, 3.4] | 13 |
| Zero − base | +0.02 | [−9.5, 10.0] | 14 |

Differences use unrounded means. Replay beats every control on average in each of the four root batches. The replay–logged batch gaps range from 12.9 to 32.6 pp. The small zero–base point estimate and broad interval leave room for moderate architecture effects. Neither logged nor original-goal conditioning shows a clear gain over base.

## 5. What might explain the gain?

**Consistent supervision of shared features.** On a relabeled success, TD can reward a move toward the reached landmark. Conditioning action prediction on that landmark's word may teach attention to associate the same word with movement toward it. Under c(G), prediction can instead associate the original word with movement away from its goal. This account predicts a larger benefit when G and K differ and their words differ. An individual move can still be unhelpful even on a successful trajectory. No gradient alignment was measured.

**More effective response to messages.** Replay versus logged changes shuffled success by only +0.35 pp [−0.10, 0.81]. Shuffled performance lies near the 12.5% uniform reference across arms. The large gain with intact messages, together with better counterfactual following and mid-episode redirection, supports improved message-conditioned behavior. Message use alone is partly mechanical because it includes normal success.

**Speaker quality alone looks insufficient.** Comparing replay with original goal, last-window goal–word information changes by −0.006 bits [−0.060, 0.046], replay goal–word information by +0.013 [−0.055, 0.081], and arrival–word information by +0.765 [0.521, 1.010]. Similar aggregate information can hide different codes, instability or timing. Co-adaptation, exploration and changes in replay composition remain plausible.

**Why might MOA hurt without hindsight?** Predicting early behavior may reinforce features useful for copying a message-insensitive policy. CHR can associate those same movements with words for achieved goals. P0 motivates this hypothesis. P1 contains no no-hindsight intervention and cannot establish that causal chain.

## 6. Most informative next checks

1. Repeat replay and original_goal under one pinned trainer and environment. This removes the main provenance caveat.
2. On identical replay batches, separate unchanged goals, changed goals with shared words, and changed goals with distinct words. Compare auxiliary and TD gradients on shared attention parameters within each stratum.
3. Freeze a one-to-one speaker and repeat the two canonical arms. A remaining gap would show that speaker adaptation is unnecessary for that gain. The saved summaries contain no checkpoints for these tests.

[Full means](p1_message_ablation/extra32/five_means.csv) · [All pairwise effects and per-root differences](p1_message_ablation/extra32/five_effects.csv) · [Reproduction instructions](README.md)
