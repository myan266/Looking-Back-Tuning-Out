# Restructure plan: one theory of communication under hindsight replay (draft, 2026-12-07)

## Thesis

Independent RL learners *can* learn to communicate without positive signalling or other learner-side losses.
What stops them is their replay: hindsight samples that are not valid on-policy samples of a goal-conditioned
learner. Each known failure mode (M1–M17 in ONTOLOGY.md) is one way a replayed sample breaks validity. Each part
of our solution restores one part of validity, and removing that part brings back its trap.

## Unifying principle

**Teammate-consistent replay.** A replayed sample (input, action, reward under goal k) is valid for a goal-blind
learner if everything in its input that depends on the goal is distributed as it would be at execution under goal k.
That covers the teammate's message, its behaviour and its effect on the world. Then the learner's TD fixed point is
the goal-conditioned one (Prop. CHR ii), and hindsight relabeling is sound. Prop. 3 gives the speaker-side version.

The listener's four conditions, each with what breaks it and what restores it:

| Condition | Violation (mechanism) | Restored by |
|---|---|---|
| **V1 Agreement.** The replayed message agrees with the reward goal. | M1 dilution, M2 lock-in (Lemma 1, Prop. 1). | Regenerate the message for k (TCHR). |
| **V2 Execution match.** The replayed message has the distribution the speaker actually sends under k. | M5 × M7: noise plus concentration, so sampled redraws teach that words don't matter. M13: the canonical (mode) word differs from the sampled word at execution. | CHR when the speaker is committed (PS, or a low-entropy code). Sampled resim otherwise. |
| **V3 Whole teammate.** Every goal-dependent input is regenerated, not just the word: teammate position, handed-over items. | M15: off-distribution state-swap redraws. H10: stale embodied cue. | Re-simulate the teammate under k from the logged start state and keys. |
| **V4 Evidence.** A relabeled step is only informative where the input depends on the goal. | M16: self-confirmation at steps whose input is the same under every goal. M7: concentration grows with ρ. | Weight relabeled steps by whether the re-simulated input differs across goals. Moderate ρ. |

The speaker-side conditions:

| Condition | Violation | Restored by |
|---|---|---|
| **S1 Valid speaker hindsight.** The listener is goal-blind (Prop. 3). | — (holds) | — |
| **S2 Live goal input** through the zero-target phase. | M10: goal-input death with separate networks. | Train the speaker on episodes where the listener reached something (reached mask), the condition the listener's own hindsight already uses. |
| **S3 Keep commitments.** | M11: all-goal hindsight erases arbitrary preferences. | Own-goal speaker updates. |
| **S4 Symmetry breaking.** | M9: exact values are tied. M12: codes form on the listener side. | With S2 and S3, the listener's CHR-trained response breaks the tie. PS is one *external* tie-breaker, not required. |
| **S5 Stable code.** The word for each goal stays fixed long enough for the listener to learn it. | M18: without PS the greedy word flips in 60–70% of windows (0% with PS); even a one-to-one code that churns ~30% gains nothing. M19: goal-blind exploration words. M20: weak goal input at init. | Candidates (decision rules, no loss): act greedily on the speaker's slow target network; hysteresis on word switches. **This is what PS actually supplies.** |

M17 (the word is redundant with an embodied cue) and M14 (shared-layer interference) are properties of the
environment and the architecture, not violations. We report them as scope.

**Main theoretical claim** (to be stated and proved). Under V1–V4 and S1–S3, the message-blind policy is not a
self-confirming fixed point for either agent:
- **Listener:** w_n = 0 (Prop. CHR iii), extended to V3 and V4.
- **Speaker:** goal spread does not die (S2), and per-goal preferences persist (S3).

The pair's expected learning dynamics then reduce to independent learners in a Lewis signalling game with
navigation payoffs. There, reinforcement learners reach signalling systems in the 2×2 case (Argiento et al. 2009),
while partial pooling is possible for N > 2 (Hu, Skyrms & Tarrès 2011; Huttegger et al. 2010). That matches the
partial codes we see at K = 3 without PS.

So we claim **"no trap"**, not "always converges". We need to check prior work before stating the reduction as ours.

**How this fits the literature.** The two literatures point in opposite directions, and our account sits between them:
- **Deep MARL:** independent deep RL learners in referential games often never use the channel. Eccles et al.
  (2019) say "agents often fail to use the communication channel at all" as independent learners, and blame a joint
  exploration problem. Foerster et al. (2016) turned replay off for RIAL.
- **Lewis signalling games:** simple tabular reinforcement learners do reach signalling systems.

What separates the two is what deep RL adds: replay with relabeling, function approximation, and a sparse,
temporally extended task. Our claim is that the deep-RL failure comes from identifiable traps, mainly in replay,
rather than from independent learning as such. Once they are removed, the dynamics reduce to the Lewis case, where
communication is known to emerge.

## What has to be run (main results without PS)

1. **Full solution vs ablations, S–L.** Run each with one component removed:
   - CHR + resim + own-goal + reached mask, separate networks, PS 0.
   - Settings: MLP K = 3, attention K = 3 and K = 8, reference.
   - 3 × 32 seeds.
   - Prediction: each ablation brings back its trap (the factorial already covers MLP K = 3).
2. **Overcooked, movement channel** (standard environment):
   - TCHR + resim + informative weighting, ρ 0.3.
   - 3e7 steps, to see whether the delivery cost is speed or ceiling.
   - Ablation table as in 1.
3. **One table mapping mechanism → component → evidence across all settings.** This is the census in
   ONTOLOGY §10.1 turned into a paper table.

**MOA: not part of the paper.** Remove the "Combining with a model of other agents" appendix paragraph
(main.tex ~l.749) and the related-work clause citing CHR + MOA (0.65 → 0.89, ~l.515–517).

## Teammate's edits: what to keep

| Keep | Where | Why |
|---|---|---|
| Scoped abstract ("derive … in the commitment model; test with a fixed-policy intervention") | Abstract | More defensible. |
| "TCHR can still lock in when the speaker is unreliable and ρ is heavy" | §4 | Matches our sweep. |
| Lock-in test first; sweep detail to the appendix | §5 | Leaner main text. |
| B.1 fixed-policy replay check | Appendix (theory test) | Direct test of Prop. 1. Needs their code and data. |
| K.1 shared words (nearer-candidate bias) | Appendix, cited from the shared-word remark | Tests a theory claim. Needs code and data. |
| I.1 recovery after standard HER | One appendix paragraph | Honest negative: the warm-start deficit isn't specific to HER. |
| Copy edits, American spelling | Throughout | — |

**Drop:** §5.7 and L.1 (auxiliary goal-prediction heads, action/message/wrong-arrival losses, scripted navigator,
ranking loss). These are surrogate losses and privileged training signals, outside the method's scope.

**Undecided:** de-anonymisation and the AI disclosure, depending on the venue.

## New paper outline (8 pages)

1. **Intro.** Independent learners fail to communicate under replay because of traps, not inherent babbling. One
   principle, four listener conditions and three speaker conditions; a solution that needs no PS.
2. **Setting and measurements.** Unchanged, plus the Overcooked movement channel.
3. **Theory of the trap.** Teammate-consistent replay; Lemma 1 and Prop. 1 as V1 violations; V2–V4 with a short
   formal statement each; the speaker side (Prop. 3, S2–S4); main claim and Lewis-game reduction.
4. **Method.** Consistent hindsight for both agents:
   - Listener: CHR / TCHR with teammate re-simulation and informative-step weighting.
   - Speaker: own-goal updates with the reached mask.
   - CHR-log is the variant that doesn't need the speaker's policy.
5. **Experiments.**
   - 5.1 The lock-in test (fixed policy plus sweep).
   - 5.2 Full solution vs ablations, S–L, no PS.
   - 5.3 With PS, across the seven settings (current Table 2).
   - 5.4 Overcooked movement.
   - 5.5 Mechanism census table.
6. **Related work.** Add Lewis signalling dynamics, USHER and off-belief learning (OBL).
7. **Limitations.** M17, partial pooling, simulator access for re-simulation.
