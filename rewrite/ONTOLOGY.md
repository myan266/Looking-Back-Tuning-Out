# Ontology of findings: hindsight relabeling with a goal-blind listener

Status as of 2026-12-06 (CHR is the paper's method; §2 P13–P20, §3 M9–M14, §5.2 and §9 add the no-positive-signalling,
speaker-side and Overcooked work of 2026-12-05/06). **R** = replicated (3 independent runs × 32 seeds), **1** = one run of 32 seeds,
**8s** = one screen of 8 seeds (indicative only). Numbers are final sparse-reward success unless marked AUC (success
averaged over training, a speed measure). Data: `jaxmarl_her/results/`; paper: `paper/main.tex`.

---

## 1. Entities

### 1.1 Agents and signals
| Symbol | Entity | Notes |
|---|---|---|
| speaker | sees goal `G`, emits message `M ~ π_s(·∣G)` | learned (hindsight regression + positive signalling) or fixed channel with reliability `q` |
| listener | goal-blind; acts on observation `o` and `M` | MLP or attention-over-landmarks Q-learner; TD3 for continuous messages |
| `G` | original goal of an episode | |
| `Z` | hindsight goal: first task goal reached after `t` (on-target) | |
| `K` | reward goal of a replayed sample (`G`, or `Z` if relabeled) | |
| `B` | relabel indicator, `Pr(B=1)=ρ` | realised fraction can differ from nominal `ρ` |

### 1.2 Information quantities (replay diagnostics)
| Quantity | Meaning |
|---|---|
| `I(G;M)` | speaker's channel |
| `I(K;M)` | what replay teaches the listener about messages |
| `I(Z;M)` | whether the listener's outcomes depend on messages (grounding) |
| message use | performance drop when messages are shuffled |
| follow / stay | counterfactual and mid-episode swap interventions |

### 1.3 Replay operations (what a rule can do to a sample)
| Operation | Changes | Example rules |
|---|---|---|
| relabel goal | `K := Z`, recompute reward | standard HER |
| keep message | `M` stays as sent for `G` | standard HER |
| refresh message for `G` | `M := π_s(·∣G)` (current speaker) | A&D correction |
| redraw message for `K` (sampled) | `M := m ~ π_s(·∣K)` | TCHR |
| borrow message for `K` | `M :=` message of a fresh episode with goal `K` | TCHR-log |
| canonicalise message for `K` | `M := mode / noiseless π_s(·∣K)` | canon, canon_rel |
| reweight | weight `π_s(M∣K)/π_s(M∣G)` | importance weighting |
| drop / mask message | `M := ∅` | masking variants |
| gate ratio | `ρ_eff = ρ(1 − Î(Z;M)/Î(G;M))` | borrow_gate (TCHR-log) |

---

## 2. Phenomena (what we observed)

| ID | Phenomenon | Evidence | Status |
|---|---|---|---|
| P1 | **Communication trap**: standard relabeling keeps the listener message-blind; success settles at ≈1/K | S–L K=3: message use 0.001; I(K;M) peaks 1.20 → drains to 0.17 bits while I(G;M)=1.34 | R |
| P2 | **Silent**: return/success still rise (0.24 → 0.33 at K=3), tiny seed variance | `K3_sparse_mech.json` | R |
| P3 | Graded in ρ, no sharp threshold; message use ≈ halves per +0.1 ρ, ~0 from ρ=0.5 | ratio sweep, 16 seeds | 1 |
| P4 | **Prevents more than destroys**: switching a communicating listener to standard relabeling only erodes use (0.148→0.097); TCHR rescues a trapped one (0→0.127) | `app:switch` | 1 |
| P5 | Trap at every K (3–12) with the attention listener; MLP listener's K≥8 collapse is a binding limit, not communication | scaling + perfect-speaker MLP control | R (K=3,8,12) |
| P6 | Protocols are referential (counterfactual follow ≈ success; swap mid-episode changes course) but partly pair-specific (cross-play drop) | interventions, cross-play | 1 |
| P7 | **Channel-noise inheritance**: sampled (noisy) replayed messages cost success; noiseless ones do not | CHR − TCHR: 0 with a perfect speaker (identical runs), +0.07 at q=0.9, +0.19 at q=0.75, +0.23 at q=0.5 | R |
| P8 | **Co-adaptation**: with a learned speaker, cleaner listener training also gives the speaker a better learning signal | CHR vs TCHR largest with learned speaker at K=8 (0.65 vs 0.37) | R |
| P9 | Heavy relabeling with sampled messages hurts final success with an unreliable speaker (q=0.5: TCHR 0.35 < none 0.45); CHR turns it into a gain (0.58) | `canon_rep/summary.json` | R |
| P10 | Masking fails below 1/K; zeroing messages *without* relabeling also collapses → empty-message input is the problem | dropmsg 0.15 (MLP) | 1 |
| P11 | Transfers to LM hint training when hint meaning must be learned (hint use 0.20 vs 0.73 TCHR); natural-language hints: slowdown only | `llm_pilot/` | 3 seeds |
| P12 | Dialogue: regenerating only the speaker's turns fails with a responsive listener (0.19 < standard 0.33); full/lazy regeneration works | `app:dialogue` | 1 |
| P13 | **Without positive signalling (PS) no complete code forms**, under any rule: 1.0–1.8 distinct words of 3 (MLP), 1 of 8 (attn); 5× longer training does not help | `results/nops/` | 1 |
| P14 | The listener-side trap persists without PS: standard and A&D drain I(K;M) to 0.01–0.02 bits, message use 0; TCHR/CHR keep I(K;M) 0.35 | `results/nops/` | 1 |
| P15 | **CHR is necessary for a code with or without PS**: PS + standard never forms one (listener's true gap 0 throughout); PS + CHR does (0 → 0.61); without PS standard relabeling forms a code in 0/32 seeds in every one of 8 speaker configurations, CHR in up to 30/32 | `results/diag/` | 1 |
| P16 | Separate-network speaker's values become exactly goal-independent (std across goals 0.000 from window 10) while true targets differ by goal (reach 0.01/0.01/0.99, speaker 0.368 for every goal) | probe, `K3_separate_ps0.json` | 1 |
| P17 | Under the sparse target the listener reaches no landmark until windows 15–25; its destination is word-independent at onset in every run (resampling null), PS included; with PS + CHR it departs from the null only after the speaker held 3 words for ~20 windows | probe + null | 1 |
| P18 | Shared network, no PS: CHR forms a partial, churning code (30/32 seeds, true gap 0.24, ~1.4 words, churn 0.3–0.7 per window) | probe | 1 |
| P19 | Own-goal speaker updates give larger speaker margins (0.071 vs 0.052, separate+mask) and lower churn *before* the listener responds (true gap ≈ 0), then earlier listener uptake | probe, windows 12–30 | 1 |
| P20 | Overcooked-V2 with IPPO and PS 0.1: the trap reproduces (none: I(K;M) 0.69, message use 0.20; A&D 0.04, standard 0.11 at 3e7, no use). TCHR/CHR keep 0.16-0.20 bits (ceiling H(K) 0.46) but do not restore use at 1e7. Without PS only CHR yields word use (0.86) at a throughput cost (3.13 vs ~4.2 deliveries) | `results/overcooked/fixed_*.json` | 3 seeds |

---

## 3. Mechanisms (why)

| ID | Mechanism | Formal / empirical support | Explains |
|---|---|---|---|
| M1 | **Dilution**: `I_train(K;M) ≤ (1−ρ)I(G;M) + ρI(Z;M)`; `I(Z;M)=0` while the listener ignores messages | Lemma 1 (assumes B ⊥ (G,Z,M); on-target relabeling violates this) | P1, P3 |
| M2 | **Self-confirming lock-in**: ignoring word `m_j` is self-confirming iff `d_j − d_n ≥ s* = log(w_j/w_n)/log(1/γ)` | Prop 1 (fixed-point, commitment level); parameter-free test: 29 locked cells ≤0.016 use, 9 free ≥0.023; ranks no better than Lemma bound (0.87/0.92 vs 0.79/0.94) | P1, P3, TCHR failure at q=0.75, ρ=0.8 (MLP) |
| M3 | **Consistency principle**: a relabeled sample's goal-dependent inputs must agree with its relabeled goal | TCHR, TCHR-log, dialogue (Prop 3), LLM hints | P1 fix, P12 |
| M4 | **Relabeling's value = rewarded on-target samples** (speed) | reweighting escapes but adds nothing (0.213 vs 0.239); any-goal relabel keeps comm but loses speed (AUC 0.05 vs 0.22) | why redraw > drop |
| M5 | **Training-input noise**: TD on noisy messages learns values averaged over the goals a word was sent for; the speaker's noiseless code gives exact per-goal values | Prop. CHR (i)–(iii): I_train(K;M)=H(c(K)), goal-conditioned fixed point, w_n=0; CHR vs TCHR | P7, P9 |
| M6 | **Speaker–listener feedback**: listener quality → speaker's learning signal → channel quality | I(G;M) differences across rules | P8, large gaps with learned speaker |
| M7 | **Concentration**: heavy relabeling concentrates replay on landmarks already reached (cf. coverage collapse, Bonin 2026); when a word-deaf listener's outcomes concentrate on one goal, relabeled data cover that goal only, I(K;M) is capped by H(K), and noisy (sampled) redraws teach that words do not matter for it, so TCHR can fall below no relabeling; noiseless redraws (CHR) escape | gate helps where channel noisy (+0.08 K=8 learned, +0.05 q=0.75); fixed-layout test (§10 H1′): TCHR 0.53 < none 0.68, CHR 0.93 | P9, Overcooked H(K) 0.46 |
| M8 | Empty-message input never seen at test breaks learning | dropmsg collapse | P10 |
| M9 | **Symmetric tie (who goes first)**: with a deaf listener all codes are equally good for the speaker; with a non-injective speaker the listener has nothing to learn. Not a data defect: exact, unbiased values are tied. PS breaks it with a constant bias (0.37 on the greedy word from window 1, true gap 0) | speaker value gap 0.01–0.04 vs true gap ≤ 0.005; null test of P17 | P13, gap to PS |
| M10 | **Goal-input death in the zero-target phase**: under a sparse target the speaker regresses to 0 for every goal until the listener can navigate; a separate speaker network stops using its goal input and never recovers. In a shared network the listener's inputs keep the units alive | P16; mask restores spread (0 → 0.27–0.32) | P13 (separate), P16 |
| M11 | **All-goal speaker hindsight erases commitment**: training the sent word's value for every goal (mostly toward 0) pulls all goals' values for that word to a common level and wipes arbitrary per-goal preferences, so tie-splits flip before the listener can learn them | P19: larger margins, longer runs (2.4 → 4.0 windows), corr 0.42 → 0.79 under own-goal; not a cross-goal error correlation (share 0.71–0.79 either way) | slow nucleation, P18 |
| M12 | **Codes form listener-side**: the listener learns a code the speaker already holds; the speaker does not follow the listener's early, untargeted word sensitivity | P17 | why CHR (listener rule) is the bottleneck fix |
| M13 | **Mode vs sample mismatch for stochastic speakers** (hypothesis; with relabeling CHR the throughput cost persists but is smaller: 3.13 vs ~4.2 deliveries, PS 0): CHR trains on the speaker's mode word while a high-entropy PPO speaker sends a freshly sampled word every step | Overcooked PS 0, 1e7: CHR is the only rule whose cook uses words (cook word TV 0.49, I(K;M) 0.57–0.70) but deliveries fall 4.2 → 1.5–1.9 (0 at 3e7) | P20 |
| M15 | **Off-distribution redraws**: when the teammate's state depends on its goal (its position), redrawing its message for the relabeled goal at the logged states queries states it never visits under that goal; consistency requires re-simulating the teammate's trajectory under the relabeled goal | Overcooked TCHR, PS 0.1: I(K;M)/H(K) 24% (state swap) vs 60% (resim) = sent channel 60% | extends M3 to embodied teammates |
| M14 | Shared-layer interference: the reached-only mask's larger speaker targets cost the shared listener 2–6 points even without a code | shared standard 0.341 → 0.309, separate unchanged | mask cost on shared nets |

---

- **M16 Hindsight self-confirmation at uninformative steps** (2026-12-06, Overcooked, trap search H6–H7). At a step whose relabeled word is the same for every goal (the canonical/redrawn word does not depend on k there), a relabeled sample tells the listener "this action, under this input, achieved k" with no evidence of k in the input, so it rewards whatever the listener does by default. Code use is suppressed even when the code is perfect where it exists (fixed speaker, 50% coverage: none uses it, every relabeling rule incl. CHR does not; masking those steps' policy gradient restores it, 0.00 → 0.43 at ρ 0.8, → 2.43 at ρ 0.3). Separate from M7: lowering ρ removes the concentration (H(K) 0.46 → 0.93) but not this suppression. Explains the learned-speaker CHR failure in Overcooked: when the cook starts delivering, the learned code separates recipes in only ~20% of states. Implication for methods: relabel (or take the gradient) only at steps whose canonical word depends on the goal — computable from the speaker's (or the listener's estimate of its) word distribution, without privileged access.

- **M13 (confirmed 2026-12-06, Overcooked H11)**: mode vs sample. CHR with a learned speaker and no PS: canonical (greedy) words carry 0.45 bits about the reward recipe in training, the sampled words 0.08 bits at execution; the cook learns to react to the word (TV 0.45) and correct deliveries fall from 3.9 to 1.7. Canonical relabeling needs a committed speaker, or canonical words drawn from the speaker's distribution.
- **M17 Embodied redundancy** (environment property, not a relabeling trap; Overcooked talk channel): the speaker's actions (what it hands over) already reveal the recipe to the cook (swapped words: the cook still delivers the true recipe, stay − follow ≈ 1.0), so a word code is redundant; `none` uses a 0.48-bit code for only 0.06 deliveries. Relabeling that keeps the logged cook observations erases this cue (H10), re-simulating them restores part of it.

- **M18 Code churn (moving target)** (2026-12-07, from logged codes; `results/diag/`, `results/code/`). Without PS the speaker's greedy word per goal changes between evaluation windows in 60–70% of windows early (1–15) and 30–60% later; with PS 0.1 churn is **0.00 in every window from the first**, with 3 distinct words. A one-to-one code ("assign": 3 distinct words, I(G;M) 1.1 bits) still churns 0.26–0.38 and gets the same success as no-PS CHR (0.361 vs 0.614 with PS), so distinctness alone is not what PS supplies: PS supplies a **stable** code (its constant bias, 0.37, dwarfs the value margins, 0.05–0.13, so argmax never flips). The listener learns a word→landmark map only if it stays fixed long enough; CHR's canonical words inherit the churn. Related: M11 (all-goal hindsight shrinks margins, so more flips). Candidate PS-free fixes (decision rules only): speaker acts greedily on its slow target network; hysteresis (switch word only when another's value exceeds the current one by a margin).
- **M18′ No code to keep (corrected 2026-12-07)**. A first reading from the logged code (most-sent word per goal) suggested a 2-word random code that collapses to 1 word before the listener navigates. That was partly an artefact: while ε ≈ 1 (windows 0–5) the most-sent word is noise. The speaker's **greedy code from its values** starts at 1.3–1.5 distinct words of 3 (M20: weak goal input) and falls to 1.0 by window 10, then rises to 1.7 once the listener navigates; with PS it is 3 words from window 1. So there is little code to keep alive: without PS the speaker **never has a goal-dependent code before the listener can learn one**. Stability screen (`run_stable_screen.sh`, separate + own + reached, CHR, 32 seeds): slow greedy (τ 0.0005) and hysteresis (margin 0.15) cut late churn to 0.00–0.03 and raise seeds with a code (22 → 30) and the true gap (0.16 → 0.25–0.27), but success stays 0.34–0.37 and codes end at 1.8–1.9 words (partial pooling). Stability is necessary (PS has churn 0) but not sufficient; the missing piece is a goal-dependent code early (M9 × M20). Speaker values early are ≈ 1/3 for every pair (with the reached mask the targets are P(reach g | reached something)), goal spread 0.04 → 0.01 by window 10, word spread ≈ 0.05.
- **P21 Without PS, a full code is as good as PS's (2026-12-07)**. Pooling the no-PS CHR runs (10 cells × 32 seeds, final greedy code from the speaker's values): seeds ending with 1 word 0.334 success (n = 94), 2 words 0.348 (n = 213), 3 words 0.497 (n = 13); on **separate networks the 3-word seeds reach 0.52–0.63, PS 0.1 reaches 0.614**, while the 3 shared-network ones stay at 0.35 (M14). So once the speaker holds an injective code, separate + own-goal + reached + CHR works without PS: the remaining gap is how rarely an injective code arises (≈ 1 seed in 32), i.e. symmetry breaking (M9) and partial pooling, not a trap in learning. Partial pooling is almost worthless here (2 words ≈ 1 word), which is itself unexplained.
- **H-pool (refuted, 2026-12-07)**: "CHR locks partial pooling because unused words are never replayed; rules that replay sampled words (TCHR, CHR on relabeled only) let the listener learn the unused word and the speaker split pooled goals" (`run_pool_screen.sh`, separate + own + reached, no PS, 32 seeds, 1e7 and 3e7). The unused word stays meaningless under every rule (TV to the nearest used word 0.005–0.29, no larger than CHR's), splits 0–2 of 7–24 pooled seeds in every cell, and at 3e7 codes drift back toward one word (CHR on relabeled only: 25/32 one-word seeds). With ε = 0.05 the unused word is too rare in replay to acquire a meaning.
- **M22 No destination under a pooled word (2026-12-07)**. In 2-word codes (two goals share a word) the listener reaches the single-word goal 92–99% of the time and the two pooled goals 1–4%: under the shared word it reaches no landmark (P(within radius of any) 0.14–0.16) and ends nearest to a pooled goal no more often than chance (0.43–0.56 vs 2/3 uniform). It is not a compromise between the two pooled goals but the loss of any destination, including the blind policy's habitual landmark. (The exact averaged value of Equation (1) would make it commit to the nearer pooled goal, so the cause lies in learning, not in the fixed point; unexplained.) So a 2-word code earns (≈1 + 0 + 0)/3 ≈ 0.33, the blind level (P21: 2 words 0.348 vs 1 word 0.334), and the reward landscape over codes is flat from 1 to 2 words and steep only at a full code. Neither agent sees a gradient toward splitting (corrected below: the speaker's value for the shared word is not ≈ 0 but stale at ≈ 0.2). This is why partial pooling is absorbing here, and why PS (injective from window 1) never meets it. It also sharpens the paper's shared-word remark: with this listener a pooled word does not produce confusion within its set but no destination at all.
- **M22 diagnosis (2026-12-07; runs `results/pool/`, `results/pooled_fixed/`, `run_pooled_fixed.sh`, `run_unmask.sh`).**
  1. *Not slowness, not churn.* The pooled goals map to the shared word in 95% of windows 25–50 (sent 97%), and at 3e7 steps the pooled reach stays at 0.01–0.02 (CHR, TCHR, CHR on relabeled only).
  2. *Not a listener limit.* With a fixed noiseless pooled code (0,1,1) the same listener follows the shared word in 22 of 32 seeds (reach any 0.62, each pooled goal 0.30; success 0.468 vs 0.675 injective; CHR = TCHR). With the learned speaker, every pooled word in every seed is dead (26/26 CHR, reach 0.00–0.09), while every unpooled word is followed (0.96–1.00). So the learned 2-word codes are not a random sample of pooled codes: pooling survives exactly where the listener has no destination for the word.
  3. *Speaker side: stale value under the reached mask.* For pooled goals the speaker values the dead word at 0.21 (CHR; 0.19 at window 25) vs 0.075 for the other words, while its true value is 0.01. Episodes in which the listener reaches nothing are masked out of the speaker's update (S2 fix for M10), and under the dead word those are almost all its episodes, so its value is frozen; the other words send the listener to A (reached, target 0) and are pushed down. The mask turns a dead word into the speaker's preferred word.
  4. *Lifting the mask after warm-up is not enough* (mask until 0.5 / 0.7 of training): the stale value shrinks (0.21 → 0.15) and pooled reach rises (0.02 → 0.17, CHR), but no code splits (0/22), more seeds fall to one word (6 → 15–17 of 32, M10 back), and success is unchanged (0.34–0.36). The learning rate decays linearly to 0, so late corrections are small; and no other word is better for a pooled goal, because the listener sends every non-shared word to A (unused word → A 0.94).
  5. *Open: why the listener never learns the shared word with a learned speaker* while it does with a fixed one. Candidates: its default "go to A" generalised across two of three words (A's word churns between two words, P(m_A|A) 0.71), and under CHR every A-arrival under the shared word is rewritten to A's word, so the shared word's replay holds only failures (TCHR keeps some: shared word → A 0.47–0.81).
  6. *A-habit candidate refuted* (`run_m22_fix.sh`, fixed code 0|2,1,1: A's word alternates between two words). The listener still follows the shared word in 21–22 of 32 seeds, as with the plain pooled code. Side result (M13 again): CHR rewrites every A sample to A's first word, so the listener never learns the second one (A under it 0.11) and success falls to 0.34 vs 0.45 for TCHR.
  7. *Fix screen, all null (no PS, 32 seeds, 1e7).* Competence-gated mask (`--spk_mask gated`: mask only while the replayed reach rate is below a threshold):
     - Gate 0.5 never opens in trapped seeds (a 2-word code reaches something ≈ 0.35 of the time), so it behaves like the reached mask: no splits (0/12), success 0.34–0.35. Adding hysteresis, slow selection or UCB: 0–2 splits, success 0.33–0.36.
     - Gate 0.15 opens once the listener reaches anything, around window 20. The stale value goes (shared 0.076 vs other 0.058), but the code dies: 28–32 of 32 seeds end with one word (M10 back), message use 0.00–0.03.
     - So the reached mask is double-edged: on, it hides a dead word's failures (M22); off, any time after the zero-target phase, it brings back goal-input death (M10). No threshold or timing threads it, and stable selection or UCB do not change that.
  8. *Speaker evidence mask refuted* (`--spk_mask evidence`, `run_k2_evidence.sh`). The speaker trains only on episodes whose outcome would change with the word, from re-simulating the greedy listener under every word from the logged start state (V4 for the speaker). Every seed ends with a one-word code (32/32 at K = 3, injective 1–2/32 at K = 2), use 0.00–0.01. Before the listener responds to words no episode is evidence, so the speaker never trains: the mask removes the only signal that starts a code (M12: codes form listener-side).
  9. *M22 without pooling: the dead word at K = 2* (`results/k2/`, no PS, separate networks, own-goal, reached mask, 32 seeds).
     - Current solution: injective 29/32, but signalling systems (injective and both words followed > 0.5) only 10/32, success 0.646 (TCHR 4/32, 0.567; standard HER 0/32, 0.508; PS 0.1 30/32, 0.943).
     - At 3e7 steps: 9/32, flat from window 30, so it's a ceiling, not slowness. The failures: one word followed, the other dead (14), or both words the same (8).
     - Under a fixed noiseless injective speaker the same listener passes through a one-dead-word phase (26/32 at window 20) and leaves it (27/32 signalling at window 50, success 0.907). The learned speaker makes that transient absorbing.
     - *Not exploration noise:* a fixed speaker naming correctly w.p. 0.9 still gives 28/32 under CHR (TCHR 12/32: CHR's denoising works).
     - *Not churn:* slow selection or hysteresis cut late churn 0.15 → 0.01 and give 12/32 and 5/32. Slow selection turns all deaf seeds (8 → 0) into dead-word seeds (20).
     - Open: what differs between a fixed code and a stabilised learned code, at equal noise and stability. The remaining candidates are the listener's history before the code forms (window ≈ 20) and the code being assigned by the listener's response (M12): the dead goal gets the leftover word.
  10. **Cause found: the blind habit captures the listener before a code exists** (K = 2, `run_k2_freeze.sh`; `--freeze_at`, `--fixed_eps`, `--fixed_map_early`/`--map_switch`; results/k2/).
     - *History, not ongoing speaker learning.* Freezing the learned speaker's code at window 20 or 30 (constant in 32/32 seeds afterwards) leaves the outcome unchanged: 9/23 and 10/29 injective frozen codes become signalling systems (unfrozen 10/32). A fixed speaker from the start gets 27/32 with the same learning-rate schedule.
     - *Not early exploration noise.* A fixed speaker that explores like the learned one (uniform word w.p. ε, ε 1 → 0.05) still gives 29/32.
     - *An uninformative early code is enough.* A fixed speaker sending one word for both goals until a switch, then an injective code: switch at 0% 29/32, at 20% 18/32, at 40% 3/32 (CHR; TCHR alike).
     - *Mechanism.* At the 40% switch 31/32 listeners have a habit, a landmark they go to under every word. Afterwards the word for the habit goal works in 100% of these seeds and the other goal's word in 10%. Under the other goal's word the listener goes to the habit landmark. CHR/TCHR move that arrival to the habit goal's word, and the sample under the other word keeps reward 0, so that word's replay holds failures only. It gains a destination only if exploration reaches the other landmark under it, which the habit prevents. (Standard HER would instead credit the arrival to the word itself: dilution, M1.)
     - *So the trap is a race:* the listener's blind habit forms while the speaker's goal input is weak (M20) and its code is uninformative. Every goal whose word appears after the habit stays dead, unless its goal is the habit's landmark. At K = 3 that's the dead shared word (items 2–3): the single-word goal is the habit goal. **This is what PS supplies:** an informative code before the habit forms. It also explains why stability (M18 fixes), noise removal and mask changes did not help.
  11. **Fix screen for the habit trap: CSR** (`run_habit_fix.sh`, results/habit/, no PS, 32 seeds, 1e7). CSR keeps the goal and word and swaps the goal's and the reached landmark's positions in the listener's replay; csr_canon also uses CHR's words.
     - *Fixed one-word-until-40% speaker:* csr_canon 31/32 signalling (success 0.949) vs CHR 3/32 (0.536). The mechanism test passes: the swap supplies the arrivals the dead word never gets.
     - *Learned speaker, K = 2:* CSR 28/32 (0.879), csr_canon 25/32 (0.881), vs CHR 10/32 (0.646), TCHR 4/32 and PS 0.1 30/32 (0.943). Close to PS without PS.
     - *Learned speaker, K = 3: fails.* csr_canon success 0.187, below the blind 0.33; codes collapse to one word (24/32). The swap slows the listener's first arrivals (reach any at window 30: 0.08 vs 0.53 under CHR), so under the reached mask the speaker barely trains and keeps its near-one-word initial code (M20; 1.0–1.2 distinct words through window 50). With an uninformative word, swapped samples spread the reward over every landmark index and the listener gets no destination. At K = 2 the same delay is shorter (0.19 vs 0.38 at window 20) and the code still forms.
     - *Held goal-consistent exploration (reference):* K = 2 13/32 with csr_canon, 4/32 with CHR; K = 3 no 3-word codes. Not a fix.
     - So CSR removes the habit trap but trades it for slower early competence, which the speaker's masked training depends on (S2/M10). Next candidate: CHR relabeling and CSR swaps together, so arrivals from hindsight keep early competence while swaps supply the goal's arrivals.
  12. **CHR + CSR together** (`chr_csr`, `--csr_ratio`; `run_chr_csr.sh`; no PS, 32 seeds, 1e7). CHR relabels w.p. ρ with canonical words; samples kept under their original goal get the CSR swap w.p. csr_ratio.
     - *K = 2:* ρ 0.5 / swap 1.0 gives 27/32 signalling (success 0.893), as good as CSR alone (28/32) and near PS (30/32). ρ 0.8 leaves too few samples to swap: 14/32 at swap 0.5, 20/32 at swap 1.0.
     - *K = 3: still no full codes.* 1–3/32 seeds with three words, success 0.31–0.37 (CHR 0.365). Early competence is back (reach any at window 30: 0.46–0.52 at ρ 0.8, CHR 0.53), and the shared word gains some destination at ρ 0.5 (pooled reach 0.26 vs 0.09), but codes stay pooled (18–24 two-word, 7–11 one-word; splits 1–3).
     - So at K = 3 the listener's habit is no longer the binding constraint. What remains is speaker-side symmetry breaking: the initial code is near one-word (M20) and no word does better for a pooled goal, so the speaker never splits. That is the N > 2 partial pooling of Lewis-game reinforcement dynamics.
  13. **K = 3 speaker symmetry breaking: probability matching and held exploration, both null** (`run_softmax.sh`, `--spk_policy softmax --spk_temp`, rule `tchr_csr`; ρ 0.5, swap 1.0; no PS, 32 seeds, 1e7).
     - *K = 3, three-word codes / success:* softmax speaker with TCHR + CSR: temperature 0.02 4/32 (0.386), 0.05 1/32 (0.283), 0.1 0/32 (0.246). ε-greedy TCHR + CSR 1/32 (0.300); CHR + CSR 1/32 (0.311); held goal-consistent exploration with CHR + CSR 0/32 (0.343). No seed is a full signalling system.
     - *K = 2:* softmax is worse than ε-greedy: 16/32 (0.02), 9/32 (0.05), 2/32 (0.1), vs ε-greedy TCHR + CSR 23/32 and CHR + CSR 27/32. Higher temperatures never commit, because value gaps are small (≤ 0.3).
     - Pooled words still carry a stale speaker value (shared 0.28–0.41 vs other words 0.08–0.17) with low pooled reach (0.13–0.28): the mask half of M22 (item 3) is still active.
     - Our K = 3 failure rate (≈ 97% of seeds partially pooled) is still far above what is reported for urn learners in the 3×3 Lewis game (to be checked; roughly 10%). Matching the urn learners' word choice did not close the gap, so the difference lies in value learning: function approximation with a weak goal input (M20), the masked speaker update (M10/M22), and a sparse, temporally extended listener task.
  14. **Loosened criterion: equilibrium instead of injective code** (`analyze_equil.py`; 2026-12-07, at the user's request: injectivity is too strong an assumption). A pooled code is a signalling-game equilibrium if the listener goes to one of the goals sharing each word. So count a seed as an *equilibrium* when every word in use works (the listener reaches one of its goals > 0.5), *informative* when that holds with ≥ 2 words, and report *efficiency* = success / (distinct words / K). The pathology is the dead word, not pooling.
     - *K = 3, learned speaker, no PS:* equilibrium 10–19/32 (CHR 10, CHR + CSR ρ 0.8 13, CHR + CSR at 3e7 19), but informative only 1–5/32. Dead words in 13–30/32. Efficiency 0.55–0.78 vs PS 0.1's 0.61: given the code they form, no-PS pairs use it about as well as PS pairs do. What they lack is code size (ceiling 0.54–0.69 vs 1.00).
     - *PS at K = 3 is not clean either:* only 6/32 seeds have every word working (26/32 have a dead word), success 0.614.
     - *K = 2:* CHR + CSR equilibrium 28/32, informative 27/32, efficiency 0.91 (PS 30/30/0.94).
     - *Fixed speaker at K = 3 (listener only, true code):* injective code, CHR + CSR: all three words work in 16/32 at the end, still rising (window 30: 1/10/21 seeds with 3/2/1 working words; window 50: 16/14/2); CHR alone 4/12/16. One word until 40%, then injective: CHR + CSR 0/9/23, CHR 0/1/30. So at K = 3 the listener is also slower and the habit trap only partly lifted by CSR.
     - *Speaker side:* one-hot goal input (M20) did not help (CHR + CSR: informative 1/32, success 0.356); 3e7 steps raised equilibria (19/32) but not informative ones (5/32).
  15. **K = 3 listener ceiling and PS + CSR** (`run_k3_ceiling_ps.sh`, results/habit/k3_fixed_inj_3e7, k3_ps_r0*; 32 seeds).
     - *Fixed injective code, 3e7:* CHR + CSR plateaus: all three words work in 20/32 at windows 40 and 50 (11 seeds keep one dead word), success 0.856. CHR alone is slower and still rising: 3 → 9 → 13 at windows 30 / 40 / 50, success 0.733. So at K = 3 part of the dead-word problem is speed, and part is a listener ceiling that CSR does not remove (about a third of seeds keep one dead word even with a perfect speaker).
     - *PS 0.1, main setting (shared net, speaker relabel all), CHR vs CHR + CSR:* success 0.613 → 0.747 (ρ 0.8) and 0.543 → 0.762 (ρ 0.5); seeds with every word working 5 → 14 and 3 → 15; message use 0.41 → 0.50–0.51. The dead word is not a no-PS problem: it is the early-habit mechanism (item 10) under PS too, and CSR improves the paper's main PS result by about 0.14.
  16. **CHR + CSR across the paper's discrete settings** (`run_csr_settings.sh`, `run_csr_settings_rep.sh`, `analyze_csr_settings.py`; results/csr_settings; ρ 0.8, CSR ratio 1.0, 32 seeds, 1e7). PS 0.1, pooled over seed keys 0–2 (96 seeds), CHR → CHR+CSR: MLP K=3 0.633 → 0.732 (+0.099 [+0.062, +0.134], every run positive); attention K=8 0.607 → 0.718 (+0.111 [+0.066, +0.155], every run positive); attention K=3 0.811 → 0.843 (+0.032 [−0.022, +0.086]; seed key 0 alone +0.109, keys 1–2 ≈ 0, so the first run was a low CHR draw). CSR ratio 0.5 at K=8 is worse than 1.0 (0.674 vs 0.727). Fixed speakers (attention K=3, q 0.5/0.75/0.9, seed key 0): no change (−0.03 to −0.01, CIs span 0). No PS (separate nets, own-goal speaker, reached mask): no change (MLP K=3 0.355 both; attention K=3 0.37 vs 0.35; attention K=8 0.13, message use 0 for both, a one-word code). Reading: CSR helps where the listener must learn a multi-word code from a committed but learned speaker and dead words are common (PS settings with 27–30/32 dead-word seeds under CHR); with a fixed speaker the code exists from the start (no early habit); without PS the speaker side (small codes, M22 speaker half) binds first. Prior work: CSR is a symmetry/counterfactual augmentation of replay — CoDA (Pitis et al. 2020, swaps locally independent subprocesses, treats goal relabeling as a case), Invariant Transform Experience Replay (Lin et al. 2019, known symmetries in HER), ESP (Yu et al. 2023, symmetry augmentation of MARL replay), Other-Play (Hu et al. 2020, symmetries against arbitrary conventions). Claimable as ours: the early-habit trap and that a landmark-swap augmentation is what removes it under hindsight replay; not the augmentation itself.
  17. **Symmetry-free habit fixes** (`run_nosym_screen.sh`, `analyze_nosym.py`; results/nosym; seed key 0, 32 seeds, ρ 0.8; vs same-configuration CHR / CSR runs). chr_bal: arrival-balanced relabeling, each arrival relabeled w.p. min(1, ρ / (K f_j)) with f_j its landmark's share of batch arrivals (close prior work: CDP, Zhao & Tresp 2019, density-based prioritization of rare achieved goals; MEGA; DTGSH). chr_sens: relabel only episodes whose re-simulated outcome depends on the word (listener V4). Minus CHR [95% CI]: fixed one-word-until-40% K=2: bal +0.083 [+0.01, +0.16], sens +0.02 (CSR-canon +0.41); PS MLP K=3: bal −0.005, sens −0.24 (CHR+CSR +0.13); PS attention K=8: bal +0.072 [+0.00, +0.15], sens −0.05 (CHR+CSR +0.15); no PS K=2: bal −0.09, sens −0.14 (CHR+CSR +0.16); no PS K=3: bal −0.05, sens −0.17. Neither replaces CSR. Why: both only re-weight arrivals the listener actually makes, and under the habit almost no episode reaches a non-habit goal, so there is little correct evidence to up-weight; chr_sens also drops nearly all relabeling early (a naive listener is word-blind everywhere), losing CHR's speed (AUC 0.12 vs 0.27). CSR instead turns every habit trajectory into a positive for the sent goal's word, which is information only the symmetry supplies. A symmetry-free fix has to create real arrivals at non-habit goals under their words, i.e. act on exploration, not on replay weighting.
  18. **What a dead word is** (`analyze_coverage.py`, `analyze_diagcov.py`, `run_diagcov.sh`, `run_reset_diag.sh`; results/diagcov; per-slot replay-arrival log `arrivals` and `--reset_at/--reset_what` diagnostics added to her_slk.py). Revises item 10.
     (a) *A dead word is an unlearned landmark, not a mis-tied word.* Over every setting (fixed codes, learned K=2/3 with and without PS, attention K=8), of 22–145 dead goals per run at most 2 are reached under any other word: the listener cannot navigate to that landmark at all. Under the dead word it heads toward a learned landmark and stops short (ends nearest it 0.6–0.9, at it 0.04).
     (b) *The first landmark is learned word-specifically* (perfect code K=3 and PS K=3: reach 0.63 under its own word, 0.01 under the others at its first window), so no cross-word habit.
     (c) *K=3 with an informative code: slow independent per-landmark learning, no interference.* Perfect code K=3: no landmark reached before window 20; then landmarks are learned one at a time with a constant hazard (CHR, per landmark-window: 0.012 before the first is learned, 0.016 after; at 3e7 0.026 vs 0.027). P(landmark by the end) ≈ 1 − 0.988^50 ≈ 0.45 and 0.45³ ≈ 3/32 all three (observed 4/32). PS K=3 CHR (5/32 all words working, 0.613) is at the perfect-speaker level (0.546 at ρ 0.5), so the PS dead words at K=3 are listener learning speed, not a communication trap. CSR doubles the hazard after the first landmark (0.014 → 0.031; 3e7 0.035 → 0.056): the swap carries a learned landmark's trajectories to the others.
     (d) *Without an informative code early, a closed policy–buffer loop.* K=2, hazard of the second landmark once the first is learned: perfect code from the start 0.053 (higher than before, 28/32 both), one word until 20% 0.023 (17/32), until 40% 0.003 (3/32). During the one-word phase all arrivals are hindsight successes, so the goal-blind listener commits to one landmark (slot entropy of replay arrivals 1.0 → 0.2 bits). After the switch the non-goal landmark gets ~2% of replay samples as arrivals, mostly pass-throughs (16–26% end there); with the code from the start it already gets 7%, 61% ending there, 85% under its own goal, when the first landmark is learned: the landmarks are learned in parallel. Interventions at the switch: re-initialise the listener 0.517, restart the buffer 0.528, both 0.691 = a fresh start with the same budget (0.682; 15 vs 13/32 both landmarks). So no lasting network damage (not primacy bias): the a-centred buffer re-teaches any network, and the a-centred network refills any buffer.
     (e) *Timing in the learned runs* (code = speaker's greedy words distinct for every goal for 3 windows; first competence = any landmark reached > 0.5). PS K=3: code at window 1 in 32/32, listener's first landmark at ~22; 5/32 all words working (speed limit of (c)). No PS K=3: code never precedes the listener's first landmark (0/32; median code window 51 vs 26) and 0/32 end with all words working. No PS K=2: code first in 24/32 (weak measure: a random K=2 init is distinct half the time), all words working in 9/24 code-first vs 1/8 listener-first seeds.
     So the no-PS failure is timing: the code must be informative before the listener's first competence (window ~13), or the listener commits to one landmark and the loop holds; with PS the code is early enough and what remains at K=3 is per-landmark learning speed.
  So M22 is a joint freeze, one half per agent: a listener without a destination for the word, and a speaker whose mask hides that. A fix has to address both; lifting the mask alone does not, and the mask cannot be lifted at all without M10 (items 4, 7). Listener half: see item 10 (a habit formed before the code exists; item 6 tested habit spreading across words, a different question).
- **M19 Goal-blind exploration noise** (brainstorm L2, 2026-12-06; plausible, untested directly). ε-greedy speakers explore with a uniform word independent of the goal, so exploratory messages carry 0 bits; early in training (ε ≈ 1) the listener's replay is mostly such noise and it learns that words carry nothing before any code exists. CHR removes the noise from the listener's data only when the greedy code is informative. Held goal-consistent exploration (`--spk_explore goal`) did not help (moving target, M18).
- **M20 Weak goal input at initialisation** (brainstorm, 2026-12-06). The speaker's goal arrives as a colour vector in which one entry moves 0.15 → 0.65, so at init values vary ~3× more across words than across goals and the greedy word is mostly the same for every goal (1.34 distinct of 3 vs 2.11 for a random map). One-hot goal input raised distinct words to 1.5–1.6 and CHR msg use to 0.092 (shared), screen stopped early.
- Refuted speaker-side candidates (2026-12-06, D1–D3): S1 "only the sent word is updated" and S2 "the speaker's values are stale" (all words' values rise together; value gaps 0.01–0.04 vs true gaps ≤ 0.005); C1 "race against the listener's initial word sensitivity" (that sensitivity is untargeted, at null level).

## 4. Moderators (conditions that change outcomes)

| Moderator | Effect |
|---|---|
| ρ | larger → more dilution, lower s* (M1, M2) |
| speaker reliability q | q ≤ 0.5 (≤0.33 bits): nothing communicates without help; lower q → larger channel-noise penalty (M5) |
| γ | predicted to shift s*; sweep inconclusive (confounded with learnability) — dropped from paper |
| K | trap at all K; reliable-speaker benefit of fixes grows with K |
| listener architecture | MLP cannot bind words to landmarks at K≥8 (P5) |
| learned vs fixed speaker | learned adds co-adaptation (M6) |
| message type | discrete vs continuous: count-based rules excluded for continuous |
| dialogue responsiveness | decides which turns must be redrawn (Prop 3) |
| hint prior meaning (LLM) | grounded hints → slowdown only |
| positive signalling | supplies the tie-break (M9); without it codes are partial and slow, but CHR's advantage over standard remains |
| network sharing (S–L) | separate: speaker goal input dies (M10); shared: survives, but mask interferes (M14) |
| speaker hindsight (all vs own goal) | all-goal erases commitment (M11); own-goal: more codes, less accurate values |
| reward density | sparse target gives the speaker no signal until the listener navigates (M10); dense not tested for this |
| learner (Q-learning vs PPO) | trap reproduces with IPPO (P20); CHR's mode word may mismatch a stochastic speaker (M13) |

---

## 5. Interventions (methods) and their properties

| Rule | Op (§1.3) | Needs | Arch-blind | Continuous | Trap | Final vs none | Speed | Status | Prior work |
|---|---|---|---|---|---|---|---|---|---|
| standard HER | relabel + keep | goal labels | ✓ | ✓ | **falls in** | − | − | R | Andrychowicz 2017 |
| A&D refresh + HER | refresh for G | speaker policy | ✓ | ✓ | falls in | − | − | 1 | Ahilan & Dayan 2021 |
| reweighting | reweight | speaker likelihoods (discrete) | ✓ | ✗ | escapes | ≈ none | ≈ none | R | Rauber 2019 (HPG), Foerster 2017 |
| masking variants | drop | — | ✓ | ✓ | n/a (collapses) | ≪ none | — | 1 | — |
| **TCHR** | redraw (sampled) for K | speaker policy | ✓ | ✓ | escapes | + reliable/MLP; ≈ learned+attn; − noisy | ++ | R | variant of A&D (goal z instead of g) |
| **TCHR-log** (borrow) | borrow for K | recent episodes + goals | ✓ | ✓ | escapes | ≈ TCHR | ≈ TCHR | R | new (small) |
| borrow + gate | borrow + gate | + I estimates (counts) | ✓ | ✗ (counts) | escapes | ≥ TCHR on noisy | ≈ TCHR | R | new (small); gate ~ Bonin 2026 motivation |
| **CHR (canon)**; CHR-rel | canonicalise for K | speaker policy (mode / noiseless) | ✓ | ✓ | escapes; provably no lock-in | > none in all discrete settings | > TCHR | R | generalises A&D (reward goal, noiseless) |

Exploratory, discarded: count-only TCHR (drifts with learned speaker), any-goal TCHR (no speed), dropmsg (collapse).
Out of scope and removed from code: listeners trained on privileged goal labels (belief/decoder variants), which are not
replay rules.

### 5.1 CHR, three runs × 32 seeds (pooled final success; `canon_rep/summary.json`, `canon_rep/tasks_summary.json`)
| Setting | none | standard | TCHR | CHR |
|---|---|---|---|---|
| Discrete S–L (MLP, K=3) | 0.239 | 0.328 | 0.504 | **0.624** |
| Attn, learned, K=3 | 0.825 | 0.339 | 0.806 | **0.849** |
| Attn, learned, K=8 | 0.398 | 0.131 | 0.372 | **0.646** |
| Attn, q=0.5 | 0.453 | 0.338 | 0.353 | **0.583** |
| Attn, q=0.75 | 0.649 | 0.343 | 0.538 | **0.732** |
| Attn, q=0.9 | 0.757 | 0.338 | 0.704 | **0.770** |
| Continuous S–L | 0.916 | 0.353 | **0.991** | 0.989 (faster) |
| Reference | 0.056 | 0.077 | 0.130 | **0.156** |
| Hold the door | 0.172 | 0.155 | 0.275 | **0.297** |

---|---|---|---|---|
| MLP, K=3 | 0.199 | 0.391 | 0.556 | 0.547 |
| Attn, learned, K=3 | 0.808 | 0.803 | **0.946** | 0.826 |
| Attn, learned, K=8 | 0.523 | 0.423 | 0.594 | 0.572 |
| Attn, q=0.5, K=3 | 0.495 | 0.345 | 0.580 | **0.616** |

AUC moves the same way (e.g. attn K=3: canon 0.707 vs TCHR 0.552). Pending: q=0.75, 0.9, perfect K=8/12, continuous messages.


### 5.2 Speaker-side changes without PS (MLP K=3, sparse, 32 seeds, 1e7; `results/diag/`, `results/code/`, `results/spkrel/`)
| Change | Mechanism targeted | Result | Status |
|---|---|---|---|
| **reached-only speaker mask** (`--spk_mask reached`): train the speaker only on episodes where the listener reached some landmark, the condition the listener's hindsight uses | M10 | separate + CHR: coded seeds 0 → 15 (all-goal) / 23 (own-goal); success 0.365, msg use 0.167 (best without PS); costs 2–6 pts on shared nets (M14) | 1 |
| **own-goal speaker updates** (`--spk_relabel own`): no speaker hindsight | M11 | msg use up in every CHR cell (shared 0.057 → 0.094; separate+mask 0.104 → 0.167) | 1 |
| lift / assign code (centred values; one-to-one matching) | word main effect | lift: msg use 3–5× with TCHR/CHR, success flat at 1e7, +0.06–0.08 at 5e7. **Rejected** as explicit code construction | 1 |
| UCB word exploration; one-hot goal input | exploration; colour coding | not completed (screens stopped early; no conclusion) | — |
| held (goal-consistent) exploratory words | tie-break | separate: still 1 word, 0.335. Moving target, rejected | 1 |
| speaker relabel consistent / match (TCHR-style on the speaker's goal) | consistency | modest gains on shared, none on separate/K=8; the speaker's goal relabel is not inconsistent (goal reaches the listener only through the word) | 1 |
| social influence (SI), MOA | influence / prediction | SI + TCHR msg use 0.043 → 0.108, success flat; MOA 0.1 collapses MLP | 1 |
| re-simulating the listener for every word (A&D/TCHR mirrored on the speaker) | stale / one-sided values | **not built**: predicted to give exact ties (M9) | — |

---

## 6. Relations (how the pieces connect)

```
standard HER ──keeps M, relabels K──▶ inconsistent samples ──M1──▶ I(K;M) drains
        │                                                      │
        └── listener ignores M ──▶ I(Z;M)=0 ──M2──▶ self-confirming (P1, silent P2)

M3 (consistency) ─▶ redraw / borrow / canonicalise  ─▶ escape P1
M4 (on-target samples = speed) ─▶ redraw ≻ drop (reweight, mask)
M5 (channel noise) + M6 (co-adaptation) ─▶ sampled redraws (TCHR) inherit noise
                                        ─▶ canonical (noiseless) redraw (CHR) does not
M7 (concentration) ─▶ gate helps with noisy channels

speaker side (no PS):
sparse target ──zero phase──▶ M10 goal-input death (separate nets) ──fix──▶ reached-only mask
all-goal speaker hindsight ──▶ M11 commitment erased ──fix──▶ own-goal updates
deaf listener × non-injective speaker ──▶ M9 symmetric tie ──broken by──▶ PS (fast) / chance splits (slow)
any code ──M12 listener learns it──▶ needs CHR/TCHR (else M1/M2 trap)
```

---

## 7. Prior-work map (what is not ours)

| Idea | Closest prior work |
|---|---|
| regenerate replayed messages from current speaker | Ahilan & Dayan, ICLR 2021 (original goal; staleness) |
| HER validity when communication = goals | HRL relabeling: HAC (Levy 2019), HIRO (Nachum 2018); noted by A&D |
| act on a belief over goals | QMDP (Littman 1995), SOM (Raileanu 2018), BAD (Foerster 2019) |
| shared instruction/goal representation + hindsight | MCIL (Lynch & Sermanet 2021), GRIF (Myers 2023) |
| emergent language as HER relabeler | ETHER (Denamganaï 2023): goal-conditioned agent, no goal-blind follower |
| importance weighting across goals | Hindsight Policy Gradients (Rauber 2019) |
| relabeling collapse onto visited region | Bonin et al. 2026 (coverage collapse) |
| privileged-information teachers biasing students | Harne et al. 2026 |
| positive signalling / listening biases | Eccles et al. 2019 |
| independent learners babble without biases | Lowe et al. 2019; Eccles et al. 2019 |
| speaker chooses the word its listener model decodes as the goal | obverter: Batali 1998; Choi et al. 2018 |
| model of other agents; influence reward | Jaques et al. 2019 |
| value targets only from successful episodes | self-imitation (Oh et al. 2018), filtered behaviour cloning: check before claiming the mask |

Not found anywhere: the communication trap itself, its lock-in condition, the channel-noise/co-adaptation account, deliberately noiseless (canonical) message relabeling.

---

## 8. Open questions

1. Done: CHR at ρ=0 (denoising alone) helps with noisy speakers; relabeling adds speed everywhere and most final-success gain with a learned speaker or MLP listener.
2. Non-injective learned codes (shared argmax words) and the MAP-vs-Bayes cost of acting on noisy words.
3. CHR in dialogue (noiseless turns) and LLM hints (greedy hints).
4. CHR under dense reward and in the controls table.
5. Why the reached-only mask costs success on shared networks (M14) and whether a separate-network result suffices.
6. Closing the gap to PS (0.365 vs 0.614): longer runs (5e7) with mask + own-goal + TCHR/CHR; does the code keep growing toward 3 words?
7. Overcooked: M10 does not apply (deliveries from 10% of training). TCHR anomaly resolved (H(K) ceiling + off-distribution redraws, M15). Rerun done: TCHR/CHR beat A&D on I(K;M) but restore no message use at rho=0.8; open: lower rho (concentration, M7), longer runs, and a direct test of M13.

---

## 9. Experiment index (2026-12-05/06; all in `jaxmarl_her/`)

| Script | Question | Output | Status |
|---|---|---|---|
| `run_nops_long.sh`, `run_nops_si.sh` | do TCHR/CHR work without PS; SI/MOA | `results/nops/` | done (P13, P14) |
| `run_code_screen.sh`, `run_code_followup.sh` | lift / assign codes | `results/code/` | done, rejected |
| `run_explore_screen.sh`, `run_goalobs_screen.sh` | UCB exploration; one-hot goal | `results/*_screen*.log` | stopped early |
| `run_spkrel_screen.sh`, `run_match_screen.sh` | speaker hindsight own / consistent / match | `results/spkrel/` | done |
| `run_goalexplore_screen.sh` | held exploratory words | `results/goalexplore_screen.log` | done, rejected |
| `run_diag.sh` (`--probe 1`; `analyze_diag.py`) | D1–D3: listener sensitivity, available code, speaker tracking | `results/diag/K3_*_ps{0,0.1}.json` | done (P16–P18, M9, M10, M12) |
| `run_factorial.sh` (`analyze_factorial.py`) | net × speaker hindsight × mask × rule | `results/diag/K3_*_ps0_*.json` | done (§5.2, M11) |
| `run_overcooked.sh`, `run_overcooked_si.sh`, `run_overcooked_move.sh`, `run_overcooked_share.sh` | IPPO on Overcooked-V2: rules × PS × MOA/SI; movement channel; shared nets | `results/overcooked/` | partial; queue cancelled 2026-12-06 |
| `run_overcooked_move.sh` | Overcooked movement channel (standard env): none / standard / A&D / TCHR / CHR, ± MOA, 3e7 | `results/overcooked/move_*.json` | paused 2026-12-06 after the resim check (too slow at 3e7: first arm > 23 min); to relaunch at 1e7 after the trap tests |
| `run_overcooked_mask.sh` | Overcooked: speaker goal spread, cook word sensitivity, reached-only mask, PS reference | `results/overcooked/mask_*.json` | done: no zero-target phase (M10 n/a); TCHR/CHR rows superseded by `run_overcooked_fixed.sh` |
| `run_overcooked_fixed.sh` | Overcooked TCHR/CHR after the fixes (resim redraws, CHR relabels); A&D at PS 0.1 | `results/overcooked/fixed_*.json` | done: trap reproduces (A&D 0.04 bits vs none 0.69); TCHR/CHR keep 4-5x A&D but no message use at 1e7 (concentration, H(K) 0.46); no PS: CHR only rule with word use (0.86) at a throughput cost |

---

## 10. Trap search: hypotheses, tests, verdicts (started 2026-12-06)

Question: is there a trap besides M1/M2 (relabeling drains I(K;M)) that keeps a listener from using messages under
consistent relabeling? Trigger: Overcooked talk channel with PS 0.1: TCHR/CHR keep 4-5x A&D's I(K;M) but the cook's
message use is 0, while no relabeling gets 0.20. Each hypothesis: mechanism, prediction, test, verdict.

| ID | Hypothesis | Prediction | Test | Verdict |
|---|---|---|---|---|
| H1 | **Message predictable from own outcome**: on-target relabeling sets K = what the listener achieved; consistent redraws then make M a function of the listener's behaviour, so I(K;M \| Z) → 0 and "whatever you did was right" (HER hindsight bias, cf. USHER, Schramm et al. 2022, with the hidden goal as the stochasticity) | earlier listener competence → lower I(K;M\|Z) → TCHR/CHR lose message use relative to none | S-L, PS 0.1, success radius 0.1/0.2/0.3 (32 seeds, `run_trap_radius.sh`) | **Refuted for Q-learning**: at radius 0.3 the achieved fraction is 0.50 by window 3 and TCHR's I(K;M\|Z) falls to 0.18 (none 0.56), yet message use equals none's (0.60 vs 0.63; radius 0.2: 0.61 vs 0.59). Relabeled successes still teach "word k → behaviour reaching k" when outcomes vary. I(K;M\|Z) is low whenever the listener is competent, so it is not a failure diagnostic |
| H1′ | **Achievement concentration**: relabeled successes teach word→behaviour only for outcomes that vary across episodes. A word-deaf listener in a fixed layout always achieves the same goal (Overcooked: the cook's first dish is the default recipe, H(K) 0.46 bits), so relabeled data cover one goal and relabeling turns the failures (the only evidence about the other words) into successes | fixed S-L layout reproduces the Overcooked failure (TCHR/CHR ≤ none in message use) where random layout does not; lower ρ restores it | S-L fixed landmark layout, ρ 0.8 / 0.3 (`run_trap_layout.sh`) | **Manipulation failed** with landmarks fixed only: achievements stay diverse (H(Z) 1.4-1.58 of 1.58 bits, even for the deaf standard arm) because the listener's start varies; TCHR/CHR work (msg use 0.61-0.67 = none 0.67). Also: at ρ 0.3 standard relabeling escapes (0.62), as in P3. Retest with the listener's start fixed too (`FL=2`): **confirmed (= M7, now causal)**. Deaf standard arm: H(Z) 1.19 → 0.00, msg use 0. TCHR ρ 0.8 falls **below no relabeling** (success 0.53 vs 0.68, msg use 0.21 vs 0.45; H(Z) settles at 0.54; I(K;M) capped at 0.86 < 1.34); ρ 0.3 restores it partly (0.62 / 0.37). CHR escapes (0.93 / 0.63; its listener's H(Z) grows 1.23 → 1.50). CHR on relabeled samples only (canon_rel) escapes too (0.91 / 0.61): the TCHR failure is noisy redraws (sampled from the early, high-ε speaker) attached to the one achieved goal (M5 × M7), not missing denoised failures |
| H2 | **On-policy treatment of redrawn samples** (PPO only): relabeled episodes keep the listener's actions, which were taken under the logged message, and PPO treats them as on-policy under the redrawn one (no importance correction, cf. Hindsight Policy Gradients) | affects PPO, not Q-learning; correcting with π(a\|m_new)/π(a\|m_old) changes Overcooked results | pending | open |
| H3 | **Speaker channel decay under listener-side relabeling**: when the relabeled cook ignores words, the speaker's reward no longer depends on them; its channel decays (Overcooked TCHR, PS 0.1: I(G;M) 0.58 → 0.31 late) | consequence, not cause: the decay follows the cook's deafness | timing in existing logs | **Consequence (= M6)**: the TCHR cook's word sensitivity is flat at 0.03 from the start, while the speaker's channel rises (TV 0.19, I(G;M) 0.58 at update 160) and decays only afterwards (0.05 / 0.31): the decay follows the cook's deafness |
| H4 | **Cook-side trap specific to Overcooked**: S-L CHR escapes concentration (§H1′) but Overcooked CHR (talk, PS 0.1) does not (msg use 0.02 vs none 0.20) | with a fixed perfect speaker, CHR/TCHR still fail (cook-side) or succeed (speaker learning / co-adaptation) | `run_trap_oc_fixed.sh` (3 seeds, 1e7). q = 1: every rule 8.2 correct, msg use 8.2, H(K) 0.99. q = 0.75 (I(G;M) 0.54): none 5.96 ± 0.88 (one seed 3.8), standard 4.13 / msg use 0.07 / H(K) 0.46, TCHR 4.36 / 0.04 / 0.46, **CHR 7.44 / 7.44 / 0.99** | **refuted** as a cook-side trap: the cook learns from a fixed code under every rule; with a noisy one, standard and TCHR collapse onto one recipe (M5 × M7, the S-L H1′ result reproduced in Overcooked) and CHR denoises out of it. The learned-speaker failure is therefore speaker-side → H6 |
| H5 | **Multi-outcome episodes**: the cook delivers ~7 dishes of both recipes per episode; relabeling the whole episode to the first dish's recipe keeps the later dishes of the other recipe as zero-reward under it | relabeling per delivery segment, or to the majority recipe, changes the outcome | H4 runs: CHR relabels whole episodes to the first dish and reaches 7.44 (q 0.75) / 8.19 (q 1) | **refuted as a blocker**: episode-level relabeling does not stop the cook from learning a code (may cost efficiency; not tested) |
| H2′ | PPO on-policy treatment of edited samples blocks learning | `--relabel_lp behaviour` changes the outcome | CHR succeeds with recomputed log-probs (H4), so the correction is not needed to learn; not run | **not needed** to explain any remaining failure; deprioritised |
| H6 | **Race**: the cook concentrates on one recipe (M7) at the moment it learns to deliver (updates 20–80: deliveries 0.2 → 0.96, H(K) 0.97 → 0.47), while the learned speaker's code separates recipes in only ~20% of states (CHR: argmax differs 0.23 at update 40; TCHR 0.15; A&D 0.41). Canonical words then coincide for both recipes in most states, so CHR's relabeled data say the word carries nothing there; once concentrated, the speaker gets no differential feedback and its code decays (TCHR 0.19 → 0.05; M6) | a fixed perfect speaker whose code covers only 25% / 50% of steps (constant word elsewhere) reproduces the CHR collapse, while `none` still uses it | `run_trap_oc_cover.sh` (`--fixed_cover`) | cover 0.25: none msg use 0.05 (too sparse for a memoryless cook to use; control fails), all relabeling rules H(K) 0.46. **cover 0.5: none msg use 0.17, H(K) 0.99; standard 0.03 / 0.46; TCHR = CHR (identical at q = 1) −0.00 / 0.46** | **supported**: a code that is perfect where it exists but covers half the states is used without relabeling and collapses under every relabeling rule, CHR included. Refined as H6′ |
| H6′ | **Hindsight self-confirmation at uninformative states** (candidate M16): at a step whose (canonical or redrawn) word is the same for every goal, a relabeled sample says "this action led to goal k" with no goal evidence in the input, so it rewards the cook's current default; the default recipe gets reinforced until the cook delivers only it (M7), and the speaker loses its feedback (M6). Without relabeling these steps are rewarded only when correct (≈50%), so there is no bias | masking the cook's policy gradient on relabeled, uncovered steps restores code use at cover 0.5 | `run_trap_oc_covmask.sh` (`--mask_uncovered 1`, diagnostic: uses the logged coverage) | cover 0.5, ρ 0.8, 3 seeds: CHR + mask msg use **0.43** (vs 0.00 unmasked, none 0.17), I(K;M) 0.24, but H(K) still **0.47**, correct 3.68; standard + mask 0.05 / 0.46 | **partly supported**: uninformative relabeled steps are what suppress code use (masking them lifts CHR above none), but the cook still concentrates, so a second source of concentration remains → H7 |
| H7 | Remaining concentration comes from (a) the relabeling rate itself: with ρ 0.8, 80% of delivering episodes are scored as successes whatever was delivered, so the cheapest recipe dominates; or (b) value bootstrapping: V trained on relabeled uncovered steps leaks into the advantages of covered steps | (a) ρ 0.3 restores H(K) with or without the mask; (b) masking the value loss too (`--mask_uncovered 2`) restores it | `run_trap_oc_covrho.sh` | CHR, cover 0.5, 3 seeds: ρ 0.3 no mask: H(K) **0.93**, msg use −0.02; **ρ 0.3 + mask: H(K) 0.95, msg use 2.43, correct 4.95 ± 0.88 (seeds 7.10 / 3.93 / 3.83)**; ρ 0.8 + value mask: H(K) 0.46, msg use −0.03 | **(a) supported, (b) refuted.** Two separable traps: concentration is set by the relabeling rate (M7, ρ-driven; not value bootstrapping), and code use is suppressed by uninformative relabeled steps (M16). Removing one leaves the other; removing both gives a full code in 1 of 3 seeds |
| H8 | (a) with both removed, success is bimodal across seeds (a symmetry/race decided early: M9-type); (b) with the learned speaker, low ρ alone helps CHR/TCHR | (a) 8 seeds split into ≈7 and ≈4 correct; (b) CHR/TCHR at ρ 0.3 with PS 0.1 regain message use | `run_trap_h8.sh` | (a) 8 seeds, ρ 0.3 + mask: CHR 3.83 ± 0.06, msg use **0.07** (none 0.17), H(K) 0.93, **0/8** seeds with a code (the earlier 7.1 seed was 1 of 3; seeds are not paired across runs). (b) learned speaker, PS 0.1, ρ 0.3: TCHR msg use −0.01, CHR 0.02, both H(K) 0.93 | **(a) refuted**: no bimodality; removing M7 and M16 is not enough, CHR still trails none → H9. **(b) refuted as a rescue, consistent with M16**: low ρ removes concentration with the learned speaker too, but code use stays at zero |
| H9 | **On-policy treatment of edited inputs** (H2′ revived): relabeled covered steps swap the logged word for the canonical word of k, yet PPO's ratio treats the cook's logged action as drawn under the new input; when the cook did react to the logged word, those samples credit a reaction to the wrong word | `--relabel_lp behaviour` (ratio π(a\|edited)/π(a\|logged), clipped) brings CHR to or above none at ρ 0.3 + mask; sanity run: full coverage ρ 0.3 | `run_trap_h9.sh` | 8 seeds, ρ 0.3 + mask: behaviour log-probs msg use 0.10 (vs 0.07 recomputed; none 0.17), correct 3.62. Sanity, full coverage ρ 0.3: none 8.39, CHR 8.36 | **refuted**: the importance correction does not close the gap. Observation from these runs: `none` already infers the recipe without the word (swapped words: stay 3.75 > follow 2.86), so the cook has a second, embodied goal cue → H10 |
| H10 | **Stale embodied cue** (M15 on the listener's own input): the cook sees what the speaker hands over, which depends on the true recipe; talk-channel relabeling swaps goal and word but keeps the logged cook observations, so in relabeled episodes the handed-over ingredients contradict the relabeled recipe, teaching the cook that goal cues are unreliable (correct−wrong: none 1.02, CHR ρ 0.3 + mask 0.31) | re-simulating the cook's observations under the relabeled recipe (`--resim_obs 1`) brings CHR to or above none | `run_trap_h10.sh` | 8 seeds, CHR, cover 0.5, ρ 0.3. Per seed, word use is all-or-nothing: 1/8 seeds learn the full code (7.35 correct, follows the swapped word 7.41) in both resim runs (with / without mask), 0/8 without resim, 0/8 for `none`. Embodied cue (stay − follow over failed seeds): none 0.89, CHR no resim 0.16, **CHR + resim 0.48** | **partly supported**: re-simulating the cook's view restores part of the embodied goal cue that relabeling had erased, and with M7, M16 and H10 removed CHR matches or exceeds `none` (1/8 vs 0/8 full codes). The remaining failure at 50% coverage is shared with `none` (a sparse code is hard for a memoryless cook at 1e7), so it is not a relabeling trap. Residual cue gap (0.48 vs 0.89) may come from CHR re-simulating the speaker greedily (mode vs sample, M13) |
| H11 | With a learned speaker, the identified fixes (ρ 0.3 for M7; cook-observation resim for H10; a realistic M16 mask: drop relabeled steps where the speaker's greedy word is the same under both recipes) let TCHR/CHR form codes | TCHR/CHR msg use > `none` at ρ 0.3, PS 0.1 and PS 0, 8 seeds | `run_trap_h11.sh` | 8 seeds, ρ 0.3. PS 0.1: none msg use 0.06 (with a 0.48-bit code), TCHR 0.03 / 0.02 (+mask), CHR −0.02 / −0.01; all ≈3.85 correct. PS 0: none 0.01, TCHR 0.00; **CHR correct 1.71 (+mask 1.82), cook word TV 0.45, I(K;M) in training 0.45 but I(G;M) in rollouts 0.08** | **refuted as a rescue**; two findings. (1) **M13 confirmed**: without PS the speaker's greedy word differs by recipe but its sampled words barely do; CHR trains the cook on the greedy channel, the cook becomes word-sensitive (TV 0.45) and reacts to a channel that does not exist at execution, halving deliveries. (2) **M17 (environment property)**: even `none` hardly uses a 0.48-bit word code, because the cook already reads the recipe from what the speaker hands over (stay − follow ≈ 1.0): the word is redundant with the embodied channel in this layout. On the talk channel this bounds what any relabeling rule can add; the embodied channel is the movement channel the paper should report |
| H12 | **Movement channel (as published), 3 seeds, 1e7** (`run_overcooked_move10.sh`): none msg use 0.54 (H(K) 0.99). ρ 0.8: standard 0.05, A&D 0.03, TCHR −0.01, CHR −0.03, all H(K) ≈ 0.46 (M7). ρ 0.3: standard 0.26, **TCHR 0.31**, CHR −0.14 (M13: greedy re-simulation), all H(K) 0.93. Hypothesis: the remaining gap to `none` is M16. Only 34% of cook observations change with the speaker's behaviour (`--check_resim`), so most relabeled steps carry no recipe evidence | dropping the cook's policy gradient on relabeled steps whose view is identical under both recipes (`--rel_informative 1`, greedy re-simulations; realistic) lifts standard/TCHR to `none` or above | `run_trap_h12.sh` | with the mask, 3 seeds. ρ 0.3: standard msg use **0.50** (0.26 unmasked), **TCHR 0.74** (0.31 unmasked; none 0.54), correct 3.63 / 3.51 (none 4.03). ρ 0.8: standard 0.06, TCHR 0.23, H(K) 0.46, correct ≈1.7 | **supported**: M16 holds on the movement channel. With M7 (ρ 0.3) and M16 (mask) removed, TCHR uses the speaker's movement more than `none` and more than standard relabeling (consistency principle M3 visible again). Cost: the mask drops ~2/3 of the cook's relabeled gradient, so task learning slows (correct −0.5 at ρ 0.3; at ρ 0.8, where concentration is untouched, deliveries collapse to 1.7) |
| H13 | The hard M16 mask's delivery cost comes from dropping gradient; a soft weight λ on uninformative relabeled steps keeps cue use above `none` and recovers deliveries | some λ in (0, 1) gives TCHR cue use > 0.54 and correct ≈ 4.0 | `run_trap_h13.sh` (movement, ρ 0.3, 3 seeds, 1e7; `--inf_weight`). TCHR cue use / correct: λ 0 **0.74 / 3.51**, λ 0.25 0.56 / 3.74, λ 0.5 0.47 / 3.77, λ 1 0.31 / 4.08; standard: 0.50 / 3.63, 0.32 / 3.87, 0.25 / 3.96, 0.26 / 4.22; none 0.54 / 4.03 | **refuted**: λ trades cue use against deliveries monotonically and no λ reaches both; λ 0.25 only ties `none` on cue use (0.56) at 0.3 fewer deliveries. TCHR beats standard at every λ (consistency, M3). At ρ 0.3 and 1e7, no relabeling rule beats `none` on both axes on the movement channel |

### 10.1 Trap census (2026-12-06)

What blocks a goal-blind listener from using the speaker's channel under hindsight relabeling, by setting, after H1–H12. A gap counts as explained when removing the named mechanisms brings the relabeling rule to or above `none` on channel use.

| Setting | Mechanisms acting | Evidence that removing them closes the gap |
|---|---|---|
| S-L, learned speaker, PS | M1 dilution, M2 lock-in, M5 noise × M7 concentration | TCHR/CHR (M1/M2), CHR/canon-rel at fixed layout (M5 × M7: H1′) |
| S-L, learned speaker, no PS | + M9 tie, M10 goal-input death, M11 commitment erased, M12 listener-side codes, M14 shared-layer interference | factorial: separate + own-goal + reached mask, 23/32 seeds code |
| Overcooked talk, fixed speaker | M5 × M7 (noisy code); M16 + M7 + H10 (partial-coverage code) | q 0.75: CHR 7.44 vs none 5.96; cover 0.5: ρ 0.3 + mask + resim, CHR ≥ none |
| Overcooked talk, learned speaker | M7, M16, H10 (stale embodied cue), M13 (greedy vs sampled words); bounded by M17 (word redundant with the handover cue) | H11: none itself uses a 0.48-bit code for 0.06, so no rule can add much; CHR without PS fails by M13 |
| Overcooked movement (as published) | M7 (ρ 0.8, every rule), M16 (66% of cook views carry no recipe evidence), M13 (CHR) | H12: ρ 0.3 + informative-step mask → TCHR 0.74 > none 0.54 > standard 0.50 |

Refuted along the way: H1 (residual I(K;M\|Z) as the cause), H2′/H9 (PPO's on-policy treatment of edited samples), H4 (cook-side trap), H5 (episode-level relabeling of multi-dish episodes), H7b (value bootstrapping), H8 (seed bimodality; low ρ alone rescuing the learned speaker).

Open, not traps but costs or untested fixes: the M16 mask removes most of the cook's relabeled gradient, slowing task learning; a soft weight interpolates between cue use and deliveries without beating `none` on both (H13); M13 needs canonical messages drawn from the speaker's sampled behaviour (untested); the residual embodied-cue gap after cook re-simulation (0.48 vs 0.89) is unexplained (candidate: M13 in the re-simulated speaker actions).
