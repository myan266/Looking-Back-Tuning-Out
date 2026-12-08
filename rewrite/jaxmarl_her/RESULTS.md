# Continuous actions and speaker ablation (32 seeds)

Continuous speaker-listener (`her_sl_cont.py`; TD3 listener, continuous message vectors learned from scratch):
| | no HER | naive | consistent |
|---|---|---|---|
| sparse success | 0.850 ± .035 | 0.356 ± .006 | **0.989 ± .002** |
| sparse msg-use (success gap) | 0.561 | 0.014 | 0.656 |
| sparse AUC (return) | −34.8 | −49.0 | **−19.9** |
| dense return | −14.92 ± .29 | −35.12 ± .62 | **−13.51 ± .12** |
Sanity check: TD3 listener with oracle one-hot messages reaches −14.5 in 3e6 steps (scripted oracle −14.9).

Speaker-design ablation (sparse S–L, r=.8): without positive signalling, or with a JaxMARL-style TD speaker, the
speaker maps 3 goals to 1.2–1.8 distinct messages and consistent ≈ naive in success (0.328 vs 0.326; 0.317 vs 0.330),
though consistent keeps more message use. Precondition: a protocol must be able to form.

# Scale-up (32 seeds; `scale_up.sh`, log in results/scale_up.log)

| task / reward / ratio | no HER | naive HER | consistent HER |
|---|---|---|---|
| S–L sparse success, r=.8 | 0.248 ± .027 | 0.331 ± .003 | **0.504 ± .024** |
| S–L sparse success, r=.5 | 0.222 ± .023 | 0.336 ± .003 | **0.477 ± .025** |
| S–L sparse success, r=.2 | 0.223 ± .023 | 0.265 ± .019 | **0.376 ± .021** |
| S–L dense return, r=.8 | **−17.25 ± .11** | −36.26 ± .56 | −19.51 ± .24 |
| S–L dense return, r=.5 | **−17.19** | −17.54 | −18.45 |
| S–L dense return, r=.2 | −17.34 | **−17.28** | −17.53 |
| Ref sparse both-success, r=.8 | 0.056 ± .008 | 0.085 ± .005 | **0.119 ± .009** |
| Ref sparse both-success, r=.5 | 0.052 | 0.053 | **0.137 ± .016** |
| Ref dense return, r=.8 | −48.07 ± .54 | −51.48 ± .12 | **−31.16 ± 1.25** |
| Ref dense return, r=.5 | −48.07 | −51.60 | **−25.95 ± .99** |

Message use (true minus shuffled) follows the same ordering everywhere: naive drives it towards 0 at high ratio.
Honest exception: on dense speaker–listener (a task no-HER already solves near the oracle) consistent HER only
avoids the damage that naive HER does at r=.8 and does not improve on no-HER.

## Joint act: hold the door (`her_door.py`, sparse, 32 seeds)
| | no HER | naive | consistent |
|---|---|---|---|
| joint-act success (true key) | 0.185 ± .023 | 0.170 ± .025 | **0.275 ± .021** |
| joint-act steps / episode | 2.10 | 1.86 | **3.27** |
| msg-use | 0.084 | 0.034 | **0.140** |
| training episodes with a true-key joint act | 0.062 | 0.069 | **0.099** |
At 8 seeds the same comparison was inconclusive (±.04–.06); use 32.

## Abandoned: custom "keyed rendezvous" env (`collab.py`)
Scripted agents solve it (oracle 1.00, blind walker 0.16), but our learner learned nothing goal-directed there, even
for the helper with own-distance reward (final distance ≈ random). Unresolved bug in that env/learner; replaced by
the door task built on the verified JaxMARL speaker–listener. Not used in the paper.

# Update (diagnosis day): GO

## What was missing
1. **Protocol emergence.** With the speaker trained only through the joint TD target, its goal→message map stayed
   non-injective (1.0–1.75 distinct messages for 3 goals), so no protocol existed for relabeling to preserve or corrupt.
   Fix (applied identically to every method): one message per episode, learned by *grounded* hindsight regression on
   what the goal-blind partner did, plus the standard positive-signalling bias (Eccles et al. 2019, weight .1).
   Result: 3/3 distinct messages in all runs.
2. **Credit in the reference task.** Its per-agent reward is mostly the partner's distance. Independent learners did
   not learn to move even with oracle messages (−54); with own-distance reward they reached −16.1 (oracle −16.0),
   which confirms the pipeline works. Movement therefore uses VDN, like the official baseline.

## Main results (8 seeds, 1e7 steps, JaxMARL hyperparameters; `her_sl.py`, `her_ref.py`)
Speaker–listener (`--mixer iql --speaker bandit --ps .1`):
| | no HER | naive HER | consistent HER |
|---|---|---|---|
| sparse, on-target relabel: success | 0.170 | 0.326 | **0.448 ± 0.036** |
| sparse: msg-use (success gap) | 0.107 | 0.001 | **0.259** |
| dense (original reward): return | −17.20 | −37.34 | **−19.08** |
| dense: msg-use (return gap) | 26.6 | 7.6 | **26.5** |

Reference, two-way (`--mixer vdn --ps .1`):
| | no HER | naive HER | consistent HER |
|---|---|---|---|
| dense (original reward): return | −47.58 | −51.28 | **−29.58 ± 2.33** |
| dense: msg-use | 1.00 | −0.03 | **11.45** |
| sparse, on-target: success (both) | 0.076 | 0.064 | **0.144 ± 0.033** |
| sparse: msg-use | 0.064 | 0.006 | **0.113** |

References: speaker–listener oracle −14.9, blind −31.0, official PQN −33.5, official VDN −71.4. Reference task oracle −16.0, blind −35.0, official PQN −41.8, official VDN −54.5.

Caveat for the paper: the gains over the *official* numbers combine our speaker design (grounded + positive
signalling) with consistent relabeling. The fair comparison for the relabeling claim is within each table row
(same learner, only the relabeling rule changes).

## Still to do
More seeds (≥32), relabel-ratio sweep, continuous actions (MPE CONTINUOUS_ACT), the collaboration-only task, and an
ablation of the speaker design without HER and with official-style speakers.

---

# JaxMARL port: MPE_simple_speaker_listener_v4 (status 2026-12-01 evening)

All runs: 1e7 env steps, 8 seeds, JaxMARL hyperparameters from `vdn_ff_mpe.yaml`, RTX 5090.
Return = JaxMARL convention (2 × episode sum of reward). Success = listener within 0.1 of goal at the last step.
"msg-use" = return/success with the true message minus with a message shuffled across episodes.

## Official baselines (unchanged code; `official/`, only change: scan returns metrics)
| | return |
|---|---|
| VDN-FF (official config, linear Q) | −71.38 ± 1.89 |
| PQN-VDN-FF (official, "most performant") | −33.53 ± 0.33 |

## Reference policies (`refs_sl.py`)
| oracle listener (knows goal) | −14.92, success 1.00 |
|---|---|
| message-blind (to landmark centroid) | −31.03, success 0.015 |
| static | −67.17, success 0.007 |

So neither official baseline learns to communicate (VDN ≈ static, PQN ≈ blind).

## Our episode-buffer reimplementation
* Reproduction: VDN, linear Q, no HER: −70.36 ± 0.67 (official −71.38 ± 1.89).
* VDN, 2 hidden layers, dense reward, no HER: −28.3 to −28.8, **msg-use 9.3 ± 1.5** → communication emerges.
* Dense reward, HER ratio .8 (VDN or IQL): naive, consistent, split all ≈ −43 to −45 and **msg-use 0.00**. HER destroys communication in all variants. At ratio .2: all ≈ −32 to −33, msg-use ≈ 1.2–1.3.
* Sparse reward (IQL, ratio .8): none 0.04 success; naive 0.32 (msg-use 0.000); consistent 0.30 (msg-use 0.065); split 0.32 (msg-use 0.071). The fix preserves *some* message use, which naive kills, but success is equal at ≈ 1/3 (commit-to-one-landmark level).

## Interpretation so far
* The mechanism partly replicates: naive relabeling reliably zeroes message use; the consistent/split variants keep a small, significant amount.
* It does **not** yet produce a performance gain on this benchmark, and in the dense-reward original task HER of any kind hurts.
* The benchmark's bottleneck is protocol *emergence* under Q-learning (the official baselines don't communicate at all), which differs from the grid pilot, where the protocol emerged without HER (0.82 success).

---

# Without positive signalling (2026-12-05; `run_nops_long.sh`, `run_nops_si.sh`, results/nops/)

Discrete S-L, sparse, rho=0.8, 32 seeds, `--ps 0`. Success (message use); speaker's distinct words.

| setting | none | standard | A&D | TCHR | CHR |
|---|---|---|---|---|---|
| MLP K=3, 1e7 | 0.036 (0.001) | 0.332 (0.000) | 0.342 (0.000) | 0.336 (0.043) | 0.336 (0.052) |
| MLP K=3, 5e7 | 0.246 (0.000) | 0.342 (0.001) | 0.337 (0.001) | 0.343 (0.014) | 0.361 (0.058) |
| MLP K=3, SI 0.5 (Q-values) | 0.048 (0.000) | 0.322 (0.000) | – | 0.331 (0.108) | 0.347 (0.053) |
| MLP K=3, MOA 0.1 | 0.003 | 0.007 | – | 0.007 | 0.007 |
| MLP K=3, MOA 0.1 + SI 0.5 | 0.003 | 0.007 | – | 0.006 | 0.007 |
| attn K=8, any of ref / MOA / SI / MOA+SI | 0.123–0.130 | 0.130–0.133 | – | 0.130–0.134 | 0.131–0.132 |

* The trap persists without PS: standard and A&D drain I(K;M) to 0.01-0.02 bits with message use 0; TCHR/CHR keep it.
* No arm forms a code: 1.0-1.8 distinct words of 3 (MLP), 1.0 of 8 (attention). Training 5x longer does not help.
* SI helps only together with TCHR (message use 0.043 -> 0.108, I(G;M) 0.41 -> 0.51 bits); with standard relabeling the
  listener is deaf, so there is nothing to influence. Success does not move.
* MOA at 0.1 collapses the shared MLP (as weight 1 did with PS); with attention at K=8 the speaker sends one word for all goals.

## Speaker-side lock-in and the lift code (2026-12-05; `run_code_screen.sh`, results/code/)

MLP K=3, sparse, rho=0.8, 32 seeds, 1e7, `--ps 0`. "Goal-independent share": of the variation across words, the part
that is the same for every goal (word main effect / (main effect + interaction)); 0.33 is the level of a table of pure
noise at K=3. Q_s: the speaker's values; response: the listener's actual P(reach k | forced word m).

| code | rule | success | msg use | distinct | I(G;M) | I(K;M) | share Q_s | share response |
|---|---|---|---|---|---|---|---|---|
| argmax | none | 0.059 | 0.001 | 1.2 | 0.06 | 0.06 | 0.86 | 0.38 |
| argmax | standard | 0.338 | 0.001 | 1.7 | 0.26 | 0.02 | 0.61 | 0.31 |
| argmax | TCHR | 0.328 | 0.035 | 1.6 | 0.35 | 0.32 | 0.41 | 0.33 |
| argmax | CHR | 0.337 | 0.063 | 1.4 | 0.28 | 0.35 | 0.41 | 0.32 |
| lift | none | 0.059 | 0.025 | 1.5 | 0.25 | 0.25 | 0.88 | 0.33 |
| lift | standard | 0.332 | 0.000 | 2.1 | 0.57 | 0.04 | 0.43 | 0.33 |
| lift | TCHR | 0.338 | 0.164 | 2.0 | 0.76 | 0.80 | 0.35 | 0.34 |
| lift | CHR | 0.336 | 0.194 | 2.0 | 0.76 | 0.93 | 0.35 | 0.31 |

* The goal-independent part is in the speaker's estimates (0.41-0.86), not in the listener's behaviour (chance level).
* lift doubles to triples the speaker's channel; with TCHR/CHR message use rises 3-5x; standard relabeling stays trapped
  (I(K;M) 0.04 with a 0.57-bit speaker). Success does not move. 2.0-2.1 distinct words is the level of a random
  goal-to-word map (expected 2.11 at K=3): lift removes the collapse but the code is not yet refined.

## Why the speaker forms no code without PS: mechanism diagnostics (2026-12-06; `run_diag.sh`, `run_factorial.sh`, results/diag/)

Discrete S-L, MLP K=3, sparse, rho=0.8, 32 seeds, 1e7, `--ps 0` unless noted. `--probe 1` logs, at 50 windows plus
before learning, the speaker's Q_s and the listener's response to every word played from the same 256 start states
(paired). Analysis: `analyze_diag.py`, `analyze_factorial.py`.

**What is ruled out.**
* Stale or one-sided speaker values (only the sent word updated): the speaker's gap between its greedy word and the others
  is 0.01-0.04 while the true gap in the listener's response is <= 0.005; all words' values rise together with the
  listener's competence (0.05 -> 0.37). Exact values for every word (re-simulating the listener) would give ties.
* A goal-dependent signal at navigation onset: the listener reaches no landmark until windows 15-25 (sparse target is 0
  everywhere before that). Its destination given reaching something is word-independent in every run, PS included, at
  the level of a resampling null (e.g. shared standard, window 20: 0.07 observed vs 0.08 null). With PS + CHR it departs
  from the null only at window 20 (0.35 vs 0.10), after the speaker has held 3 distinct words for 20 windows: codes form
  by the listener learning a code the speaker already holds, not by the speaker following the listener.

**What is found.**
* PS = a constant bias of 0.37 on the greedy word from window 1 (true gap 0). PS + standard: code never learned by the
  listener (true gap 0 throughout); PS + CHR: true gap 0 -> 0.61.
* Separate networks: the speaker's goal input dies during the zero-target phase. Its values vary across goals by exactly
  0.000 from window 10 on, while the true targets differ by goal (window 50: reach 0.01/0.01/0.99, speaker 0.368 for
  every goal). In the shared network the listener's inputs keep the same units alive; spread recovers to 0.27-0.42.
* Shared network without PS: CHR forms a partial code in 30/32 seeds (true gap 0.24, ~1.4 distinct words, churning);
  standard relabeling in 0/32.

**Factorial** (no PS; speaker hindsight all goals vs own goal; `--spk_mask reached` = train the speaker only on episodes
in which the listener came within radius of some landmark, the condition the listener's hindsight already uses).
Coded = seeds with true gap > 0.1 at the end. Goal spread = std of Q_s across goals at windows 10/30/50.

| net | speaker hindsight | mask | rule | success | msg use | coded /32 | true gap | distinct | goal spread |
|---|---|---|---|---|---|---|---|---|---|
| shared | all | none | CHR | 0.332 | 0.057 | 30 | 0.242 | 1.4 | 0.000/0.261/0.293 |
| shared | all | reached | CHR | 0.309 | 0.102 | 15 | 0.084 | 1.9 | 0.014/0.249/0.362 |
| shared | own | none | CHR | 0.353 | 0.094 | 30 | 0.279 | 1.6 | 0.001/0.209/0.235 |
| shared | own | reached | CHR | 0.292 | 0.163 | 24 | 0.159 | 1.9 | 0.013/0.198/0.336 |
| separate | all | none | CHR | 0.340 | 0.000 | 0 | 0.003 | 1.0 | 0/0/0 |
| separate | all | reached | CHR | 0.345 | 0.104 | 15 | 0.081 | 1.7 | 0.013/0.313/0.323 |
| separate | own | none | CHR | 0.337 | 0.000 | 0 | 0.001 | 1.0 | 0/0/0 |
| separate | own | reached | CHR | **0.365** | **0.167** | **23** | 0.167 | 1.8 | 0.014/0.288/0.273 |
| any of the 8 | | | standard | 0.31-0.34 | <= 0.001 | **0** | <= 0.003 | 1.0-1.9 | |
| shared, PS 0.1 | all | none | CHR | 0.614 | 0.411 | 32 | 0.613 | 3.0 | 0.174/0.271/0.339 |

* The mask keeps the separate speaker's goal input alive and lets CHR form codes there (0 -> 15-23 seeds). Standard
  relabeling forms none in any cell: CHR is necessary with or without PS.
* On the shared network the mask raises message use and distinct words but costs 2-6 points of success, under standard
  relabeling too (0.341 -> 0.309) where no code exists; likely interference of the larger speaker targets with the
  listener in shared layers. Report the mask as the fix for separate networks.
* Own-goal speaker updates help (message use and coded seeds up), but not by decorrelating tie-breaking across goals as
  hypothesised: the share of the speaker's value change common to all goals is unchanged (0.71-0.79). Cause open.
* Gap to PS remains (0.365 vs 0.614; ~1.8 vs 3 words): the symmetric tie at onset is broken slowly by chance splits.

## Overcooked-V2: speaker diagnostics and the reached-only mask (2026-12-06; `run_overcooked_mask.sh`)

test_time_simple, talk channel (V=4, word every step), IPPO, separate networks, 3 seeds, 1e7. Deliveries per episode
(correct / wrong recipe); msg use = correct - correct when the cook hears the words for the other recipe. Speaker goal
TV: total variation between the speaker's word policies under the two recipes; cook word TV: change in the cook's move
distribution across words.

| PS | mask | rule | correct | wrong | msg use | I(G;M) | I(K;M) | spk goal TV | cook word TV |
|---|---|---|---|---|---|---|---|---|---|
| 0 | none | none | 3.91 | 3.12 | 0.01 | 0.02 | 0.02 | 0.137 | 0.035 |
| 0 | none | standard | 4.26 | 4.32 | 0.00 | 0.02 | 0.00 | 0.134 | 0.020 |
| 0 | none | TCHR | 4.16 | 4.23 | 0.00 | 0.03 | 0.01 | 0.135 | 0.008 |
| 0 | none | CHR | 1.53 | 0.66 | 0.43 | 0.08 | 0.57 | 0.226 | 0.491 |
| 0 | reached | none | 3.92 | 3.49 | 0.01 | 0.01 | 0.01 | 0.095 | 0.027 |
| 0 | reached | standard | 4.27 | 4.27 | -0.01 | 0.01 | 0.00 | 0.108 | 0.019 |
| 0 | reached | TCHR | 4.14 | 4.11 | 0.00 | 0.02 | 0.00 | 0.131 | 0.010 |
| 0 | reached | CHR | 1.85 ± 0.68 | 0.73 | 1.08 | 0.12 | 0.70 | 0.342 | 0.485 |
| 0.1 | none | none | 4.09 | 3.33 | 0.20 | 0.69 | 0.69 | 0.581 | 0.064 |
| 0.1 | none | TCHR | 4.38 | 4.27 | 0.06 | 0.34 | 0.08 | 0.410 | 0.033 |
| 0.1 | none | CHR | 3.84 | 2.66 | 0.01 | 0.34 | 0.34 | 0.076 | 0.044 |

* No zero-target phase here: shaped rewards give a delivery in 80% of episodes by 10% of training, and the speaker's
  word policy stays goal-dependent (TV 0.10-0.20) without PS. M10 does not apply; the mask changes nothing for
  none/standard/TCHR.
* Without PS only CHR makes the cook use words (cook TV 0.49, I(K;M) 0.57-0.70; with the mask the cook follows swapped
  words: follow 1.30 > stay 0.77), but deliveries fall from ~4.2 to 1.5-1.9: consistent with the mode/sample mismatch
  (M13): the cook is trained on the speaker's mode word, but hears a freshly sampled, high-entropy word every step.
  The mask strengthens CHR's code (speaker TV 0.23 -> 0.34, msg use 0.43 -> 1.08; high variance).
* **Superseded for TCHR and CHR** (two bugs, found 2026-12-06, see below). The none/standard rows and the mask's lack of
  effect stand.

### Debugging the TCHR anomaly (2026-12-06)

With PS, TCHR's I(K;M) was 0.08 vs the speaker's I(G;M) 0.34. Three findings (3 seeds, 4e6, PS 0.1, TCHR):
1. **Ceiling, not a bug:** the cook ignores words and always cooks one default recipe first, so hindsight recipes
   concentrate on it: H(K) of the batch is ~0.50 bits, which bounds I(K;M). (An earlier debug metric restricted to
   "first delivery was the wrong recipe" episodes was degenerate: those episodes all share one true recipe.)
2. **Bug: off-distribution redraws.** Redraws swapped the recipe at the logged states. The PS-trained speaker's words
   depend on its position as well as the indicator, and those positions were reached under the other recipe. Fixed
   by re-simulating the speaker's room under the reward recipe from the logged start state (cook's logged actions and
   env keys; walls keep its trajectory exact: check passes) and taking the speaker's words along it (`--redraw resim`,
   default; old behaviour `--redraw state`). Words from resim under the other recipe carry as much about it as sent
   words about the true one (0.23 vs 0.21, 0.32 vs 0.34 bits; saved params, 64 episodes).

   | redraw | I(G;M) sent | I(K;M) batch | H(K) | I(K;M) / H(K) |
   |---|---|---|---|---|
   | state swap (old) | 0.51 | 0.12 | 0.49 | 24% |
   | resim (new) | 0.60 | 0.30 | 0.50 | 60% (= sent 0.60 / 1 bit) |

3. **Bug: CHR never relabeled** in Overcooked (relabel condition covered codes 1-3 only), so "CHR" was canonical words
   at rho=0. Fixed (`--chr_rel 1`, default). All Overcooked TCHR/CHR results before this need rerunning.

### Overcooked rerun with the fixes (2026-12-06; `run_overcooked_fixed.sh`, results/overcooked/fixed_*.json)

Same settings (3 seeds, 1e7, separate networks); TCHR/CHR with resim redraws, CHR relabels. none/standard rows from
`mask_*.json` (unaffected by the bugs). H(K) = entropy of the batch's reward goal (ceiling on I(K;M)).

| PS | mask | rule | correct | wrong | msg use | I(G;M) | I(K;M) | H(K) | spk goal TV | cook word TV |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.1 | none | none | 4.09 | 3.33 | **0.20** | 0.69 | 0.69 | 1.0 | 0.581 | 0.064 |
| 0.1 | none | A&D | 4.14 | 4.12 | 0.02 | 0.36 | **0.04** | 0.46 | 0.377 | 0.016 |
| 0.1 | none | TCHR | 4.23 | 4.13 | 0.00 | 0.32 | 0.16 | 0.46 | 0.056 | 0.027 |
| 0.1 | none | CHR | 4.33 | 4.08 | 0.02 | 0.24 | 0.20 | 0.47 | 0.134 | 0.036 |
| 0 | none | none | 3.91 | 3.12 | 0.01 | 0.02 | 0.02 | | 0.137 | 0.035 |
| 0 | none | standard | 4.26 | 4.32 | 0.00 | 0.02 | 0.00 | | 0.134 | 0.020 |
| 0 | none | TCHR | 4.29 | 4.23 | 0.00 | 0.01 | 0.00 | 0.46 | 0.095 | 0.009 |
| 0 | none | CHR | 3.13 ± 0.43 | 2.14 | **0.86** | 0.12 | 0.20 | 0.48 | 0.352 | 0.418 |
| 0 | reached | TCHR | 4.18 | 4.14 | -0.01 | 0.01 | 0.00 | 0.46 | 0.090 | 0.009 |
| 0 | reached | CHR | 2.87 | 2.32 | 0.32 | 0.12 | 0.20 | 0.47 | 0.326 | 0.387 |

* The trap reproduces with IPPO: with PS, A&D drains the cook's batch to 0.04 bits (standard: 0.11 at 3e7) while no
  relabeling keeps 0.69 bits and the only message use (0.20). TCHR/CHR keep 35-43% of the ceiling H(K) (0.16-0.20 bits),
  4-5x A&D, but message use is not recovered at 1e7.
* Relabeling concentrates hindsight on the cook's default recipe (H(K) 0.46 bits, M7): 80% of delivered episodes are
  relabeled to the recipe the word-blind cook already makes, so even consistent words carry little about K, and the
  relabeled arms deliver both recipes about equally (correct ≈ wrong). Lower rho is the obvious next test.
* Without PS, CHR is again the only rule whose cook uses words (msg use 0.86, cook word TV 0.42, correct 3.13 > wrong
  2.14), with a throughput cost (3.13 vs ~4.2; one seed 4.12) that is smaller than with the buggy CHR (1.5). The mask
  now lowers it (0.32): the earlier "mask strengthens CHR" came from the buggy CHR and is withdrawn.

## Trap search in Overcooked (2026-12-06; H4–H13; `run_trap_*.sh`, `run_overcooked_move10.sh`, results/traps/)

Question: after the fixes above, TCHR/CHR still do not recover channel use in Overcooked. Is there a trap we have not
named? Each hypothesis was stated with a prediction before running; verdicts and the full table are in
`../ONTOLOGY.md` §10, the census in §10.1.

**Design choices that change what the numbers mean.**
* IPPO, separate speaker/cook CNNs, `test_time_simple`, K=2 recipes, 1e7 steps. 3 seeds unless marked 8; seed
  differences of ~0.1 correct are noise at 3 seeds.
* *Fixed speaker* (`--fixed_speaker q`, `--fixed_cover c`) is a diagnostic. It replaces the learned speaker's words by
  the recipe index with probability q, at a fraction c of steps (constant word elsewhere). This removes speaker
  learning and co-adaptation.
* `--mask_uncovered` uses the logged coverage, which is privileged: diagnostic only. `--rel_informative` (drop or
  down-weight relabeled steps whose word or cook view is the same under both recipes) and `--resim_obs` (re-simulate
  the cook's view under the relabeled recipe) use only the simulator access TCHR already needs, so they are realistic.
* "msg use" = correct − correct when the cook gets the other recipe's word or movement (stay). On the movement channel
  it measures use of the speaker's movement.
* Talk-channel runs use positive signalling (PS) 0.1 unless marked PS 0. The movement channel has no word head, so no
  PS.

**1. The cook side is not the problem (H4).** With a fixed perfect speaker every rule reaches 8.2 correct. With a
noisy fixed speaker (q 0.75, 0.54 bits), standard and TCHR collapse onto one recipe and CHR denoises out of it:

| q 0.75 | correct | msg use | H(K) |
|---|---|---|---|
| none | 5.96 ± 0.88 | 4.80 | 0.99 |
| standard | 4.13 | 0.07 | 0.46 |
| TCHR | 4.36 | 0.04 | 0.46 |
| CHR | **7.44** | **7.44** | 0.99 |

This is the S-L result "noisy redraws × concentration" (M5 × M7) reproduced in Overcooked. Episode-level relabeling of
multi-dish episodes (H5) does not block learning either: CHR relabels whole episodes and still succeeds.

**2. A partial code is enough to trap every rule (H6, H7).** The learned speaker's greedy word differs between recipes
in only ~20% of states when the cook starts delivering (update 40). A fixed perfect speaker coded at 50% of steps
reproduces the failure, and splits it into two separate traps:

| cover 0.5, CHR | msg use | H(K) |
|---|---|---|
| none (no relabeling) | 0.17 | 0.99 |
| ρ 0.8 | 0.00 | 0.46 |
| ρ 0.8 + mask uninformative steps | 0.43 | 0.47 |
| ρ 0.3 | −0.02 | 0.93 |
| ρ 0.3 + mask | 2.43 (1 of 3 seeds) | 0.95 |
| ρ 0.8 + mask on policy and value | −0.03 | 0.46 |

* **Concentration (M7) is set by ρ.** Lowering ρ restores the recipe spread; the value function is not involved.
* **M16, new: hindsight self-confirmation at uninformative steps.** At a step whose relabeled word is the same for
  every recipe, a relabeled sample says "this action achieved k" with no evidence of k in the input, so it rewards
  the cook's default. Masking those steps restores code use; lowering ρ does not.
* With 8 seeds, ρ 0.3 + mask gives 0/8 full codes (CHR msg use 0.07 vs none 0.17): the 1-in-3 seed was luck.

**3. Two further talk-channel effects (H9–H11).**
* **PPO's on-policy treatment of edited inputs is not a trap (H9).** Old log-probs under the logged input: 0.10 vs
  0.07.
* **H10, stale embodied cue.** Even without relabeling the cook reads the recipe from what the speaker hands over
  (swapped words: stay 3.75 > follow 2.86). Talk-channel relabeling keeps the logged cook view, so that cue contradicts
  the relabeled recipe. Re-simulating the cook's view restores part of it (stay − follow over failed seeds: none 0.89,
  CHR 0.16, CHR + resim 0.48). With M7, M16 and H10 removed, CHR ≥ none (1/8 vs 0/8 full codes). The rest is shared
  with none: a 50% code is hard for a memoryless cook at 1e7.
* **M13 confirmed (H11): mode vs sample.** Learned speaker, PS 0, ρ 0.3, 8 seeds. CHR's canonical (greedy) words carry
  0.45 bits about the reward recipe in training, but the sampled words carry 0.08 bits at execution. The cook learns to
  react to words (TV 0.45) and correct falls from 3.9 to 1.7. Canonical relabeling needs a committed speaker.
* **M17, environment property, not a trap.** With PS 0.1, none uses a 0.48-bit word code for only 0.06 deliveries:
  the word is redundant with the handover cue. On the talk channel this bounds what any rule can add, and none of
  TCHR/CHR with ρ 0.3 + resim + realistic mask beats none (msg use −0.02 to 0.03).

**4. The movement channel (Overcooked as published).**

| ρ | rule | msg use | correct | H(K) |
|---|---|---|---|---|
| – | none | 0.54 | 4.03 | 0.99 |
| 0.8 | standard / A&D / TCHR / CHR | 0.05 / 0.03 / −0.01 / −0.03 | 4.40 / 4.34 / 3.95 / 4.22 | ≈0.46 |
| 0.3 | standard / TCHR / CHR | 0.26 / 0.31 / −0.14 | 4.22 / 4.08 / 3.72 | 0.93 |
| 0.3 | standard / TCHR + informative mask | 0.50 / **0.74** | 3.63 / 3.51 | 0.93 |

* At ρ 0.8 every rule concentrates (M7). CHR fails at ρ 0.3 because it re-simulates the speaker greedily (M13).
* Only 34% of cook views change with the speaker's behaviour, so M16 is large here. Dropping relabeled steps whose
  re-simulated cook view is identical under both recipes lifts TCHR above none and above standard. This is the
  consistency principle (M3) again once M7 and M16 are out of the way.
* The mask costs deliveries (3.51 vs 4.03). A soft weight λ on those steps (H13) trades the two monotonically, and no λ
  beats none on both:

| λ | TCHR msg use / correct | standard msg use / correct |
|---|---|---|
| 0 (hard mask) | 0.74 / 3.51 | 0.50 / 3.63 |
| 0.25 | 0.56 / 3.74 | 0.32 / 3.87 |
| 0.5 | 0.47 / 3.77 | 0.25 / 3.96 |
| 1 (no mask) | 0.31 / 4.08 | 0.26 / 4.22 |

**Census.** Every gap between a relabeling rule and no relabeling in Overcooked is accounted for by named mechanisms:
* M5 × M7: noisy code × concentration.
* M7: concentration, set by ρ.
* M16: self-confirmation at uninformative steps.
* H10: the stale embodied cue, on the talk channel.
* M13: greedy vs sampled canonical messages, for CHR.

M17 bounds the talk channel.

Refuted:
* H2′/H9: PPO importance correction.
* H4: a cook-side trap.
* H5: multi-dish episodes.
* H7b: value bootstrapping.
* H8: seed bimodality; low ρ alone rescuing the learned speaker.

Not settled:
* Whether the masked TCHR's delivery cost is slower learning or a lower ceiling (needs 3e7).
* A fix for M13: canonical messages drawn from the speaker's sampled behaviour.
* The residual embodied-cue gap after cook re-simulation (0.48 vs 0.89).
