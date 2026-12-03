# Off-policy correction of other agents' / higher levels' actions in replay (MARL + HRL), as candidates for a speaker-free CHR

Legend: **[PUBLISHED]** = what a cited paper actually does. **[EXTRAPOLATION]** = my proposal for adapting it to the speaker-free, goal-blind-listener setting; not in any paper I found.

## Q1. Ahilan & Dayan 2021, "Correcting experience replay for multi-agent communication" (ICLR 2021)

### Takeaway
A&D's Communication Correction (CC) re-runs each sender's *current* policy on the *stored sender observation* to regenerate the received message (then passes it through a known channel model). It needs the sender's policy network and the sender's stored observation, uses discrete Gumbel-softmax messages under centralised training (MADDPG/MAAC), never mentions hindsight goal relabeling, and has no speaker-free variant.

### Cited Findings
- [PUBLISHED] CC relabels "the received message to make it likely under the communicator's current policy"; environment actions and states are unchanged — [arXiv 2010.01192](https://arxiv.org/abs/2010.01192)
- [PUBLISHED] Mechanism: new message â ~ π_sender(· | o_sender,t) using the stored sender observation, then the new listener observation ô ~ p(o | â) from a known communication model (noise-free in all but one experiment; a Gaussian-noise channel is only an illustration; a 25% message-drop experiment samples drops from the channel model) — [ar5iv 2010.01192](https://ar5iv.labs.arxiv.org/html/2010.01192)
- [PUBLISHED] Ordered Communication Correction (OCC): for senders that are also receivers, sample k steps back and relabel forward through the communication graph; exact for DAGs with k = nilpotency index − 1, exact for episodic tasks if started at episode step 1; FCC is K=1 — [ar5iv 2010.01192](https://ar5iv.labs.arxiv.org/html/2010.01192)
- [PUBLISHED] Messages are discrete (Straight-Through Gumbel-Softmax, β=1) on MADDPG (Iqbal & Sha variant) and MAAC; centralised training with decentralised execution; feedforward policies only; experiments in MPE — [ar5iv 2010.01192](https://ar5iv.labs.arxiv.org/html/2010.01192)
- [PUBLISHED] The paper assumes access to "the current policies of other agents"; no decentralised version and no inference of the sender's policy is discussed; stated limitations include recurrent policies, loopy graphs, a known channel model, cheap talk, and the remaining need for importance sampling on environment actions — [ar5iv 2010.01192](https://ar5iv.labs.arxiv.org/html/2010.01192); [OpenReview](https://openreview.net/forum?id=xvxPuCkCNPO)
- [PUBLISHED] Semantic Scholar lists 13 citing papers (as fetched). None proposes a speaker-free message correction or combines message correction with hindsight goal relabeling. The replay-related ones are prioritisation or sharing methods: MAC-PO ([arXiv 2302.10418](https://arxiv.org/abs/2302.10418)), Selective experience sharing ([arXiv 2311.00865](https://arxiv.org/abs/2311.00865)), and Policy Constrained Replay (IJCNN 2026, trust-region replay filtering) — [Semantic Scholar API](https://api.semanticscholar.org/graph/v1/paper/arXiv:2010.01192/citations?fields=title,year,externalIds,abstract&limit=60)

### Inferences
- When the goal is the speaker's only observation, A&D's step "re-run π_speaker on the stored o_speaker" simply re-encodes the *stored* goal. A&D therefore fixes drift in the speaker's encoding but not the goal–message mismatch that HER creates. CHR's two changes are using the *relabeled* goal and using the noiseless message. A&D samples through the channel, so noise is re-sampled, not removed.
- A&D does not do "replace the replayed message with the sender's canonical/noiseless message for a relabeled goal." In the noise-free case its regenerated message equals the noiseless message for the *original* goal. I found no published method that does CHR's exact operation, apart from the user's own repo (next point).
- The only web hit for message regeneration under a relabeled goal is the user's own GitHub repo "Looking-Back-Tuning-Out" (TCHR), which a search engine summarised — [GitHub](https://github.com/myan266/Looking-Back-Tuning-Out). It is not independent prior work.

### Gaps
- I did not read the full text of the A&D appendix. Any per-experiment detail beyond the main text is unverified.
- The citation list may be incomplete. Semantic Scholar showed 13 citing papers, and Google Scholar may list more.

## Q2. HIRO, HAC and later HRL corrections: how they choose a replacement higher-level action, and whether a listener could choose a replacement message by maximising its own likelihood

### Takeaway
HIRO replaces a stored high-level goal with the candidate (out of 10) that maximises the likelihood of the *recorded low-level actions* under the *current* low-level policy. HAC replaces the proposed subgoal with the subgoal actually achieved. Both correct the *higher* level's data using the *lower* level's behaviour, which is the reverse of our direction. A listener-side HIRO analogue ("choose the message under which my current policy best explains what I did") needs no speaker access and works for continuous messages. However, it anchors meaning to the listener's current interpretation, not the speaker's code, and it is uninformative while the listener still ignores messages.

### Cited Findings
- [PUBLISHED] HIRO relabels the high-level transition (s_t, g_t, ΣR, s_{t+c}) with g̃_t that maximises log μ^lo(a_{t:t+c−1} | s_{t:t+c−1}, g̃_{t:t+c−1}). With a deterministic low-level policy plus Gaussian exploration this is ∝ −½ Σ‖a_i − μ^lo(s_i, g̃_i)‖². The motivating question is "for which goals would this new controller have taken the same actions as the old one?" — [ar5iv 1805.08296](https://ar5iv.labs.arxiv.org/html/1805.08296)
- [PUBLISHED] HIRO's candidates are 10 in total: the original g_t, the displacement s_{t+c}−s_t, and 8 Gaussian samples around the displacement, clipped to the action range. The argmax is "only an approximation"; direct importance weighting was unbiased but "very high variance"; the authors say the correction "is still not perfect" — [ar5iv 1805.08296](https://ar5iv.labs.arxiv.org/html/1805.08296)
- [PUBLISHED] HAC "hindsight action transitions": if a subgoal level proposed state A but the agent reached B, the stored transition uses B as the action. This makes the lower level look optimal so the upper level trains as if under a stationary lower level. A separate "hindsight goal transition" mechanism is HER-style goal relabeling — [arXiv 1712.00948](https://arxiv.org/abs/1712.00948); [ar5iv](https://ar5iv.labs.arxiv.org/html/1712.00948)
- [PUBLISHED] Follow-ups target HIRO's goal-selection step:
  - A flow-based inverse model computes the relabeled goal directly instead of using HIRO's 10 candidates — [arXiv 2107.08183](https://arxiv.org/abs/2107.08183)
  - Model-based rollout with "soft relabeling" exists because vanilla correction suffers from cumulative transition error; it is sensitive to its shift magnitude — [arXiv 2309.13508](https://arxiv.org/abs/2309.13508)
  - HTB uses truncated relabeling; it is a recent preprint whose peer review I have not verified — [arXiv 2610.05446](https://arxiv.org/abs/2610.05446)

### Inferences
- [EXTRAPOLATION] **Listener-likelihood message relabeling ("HIRO-for-messages").** For a replayed segment, set m̃ = argmax_m Σ log π_L(a_t | o_t, m), or minimise squared error for deterministic continuous actors, searching over candidates (the stored m, messages the listener has stored for goals near g′, and Gaussian perturbations). It is speaker-free and architecture-blind (it only queries the listener's own actor), and it works for continuous messages (candidates or gradient ascent on m). Risks:
  - (a) This finds the message that *the listener* associates with its behaviour, not the message the *speaker* would send for g′, so the language can drift toward the listener's interpretation and the speaker never sees these relabeled data.
  - (b) In the failure mode we care about (the listener ignores messages), π_L is flat in m, so the argmax is arbitrary and cannot break the "ignore messages" fixed point.
  - (c) It is circular: the relabeled data then trains π_L to be consistent with itself, a form of confirmation bias.
  - (d) The cost is K forward passes per sample per candidate.
  Overall it is a poor fit for the main failure mode, and more plausible as a late-stage refinement.
- [EXTRAPOLATION] **HAC-style "hindsight message".** In HAC the replaced action is something *observable* (the achieved state). The message analogue would replace m with a message the speaker *actually sent* when the goal equalled the achieved outcome g′. Under HER-"final"/"future" relabeling, g′ is an achieved outcome, so a listener buffer that stores (stored goal, received message) pairs can look up or regress the messages actually received in episodes whose stored goal was g′ (or near g′). This is the bridge to Q3's learned speaker model, and it is the most promising route.
- HIRO's direction (lower-level behaviour corrects higher-level labels) is suitable when the corrected party is trained on the relabeled data (the high level adapts to the low level). In our setting the corrected quantity (the message) belongs to an agent that is *not* trained on the listener's buffer, so HIRO's self-consistency rationale does not carry over.

### Gaps
- I did not survey all HRL relabeling follow-ups (e.g., HRAC, HIGL, LESSON). None I saw does relabeling without querying the lower-level policy.

## Q3. MADDPG approximate inference of other agents' policies, and teammate/opponent modelling (LIAM etc.) used to regenerate others' actions in replay

### Takeaway
MADDPG learns an approximate policy μ̂_j for each other agent by maximum likelihood (with entropy regularisation) on that agent's observations and actions from the buffer, updated online. It uses μ̂_j only for the critic target, not to rewrite replayed actions, and it requires the other agent's observations. LIAM models teammates from local information only. Neither regenerates messages in replay. The listener's buffer contains stored goals and received messages, though, so a learned speaker model m̂(g) is directly trainable, and that is the strongest speaker-free CHR candidate.

### Cited Findings
- [PUBLISHED] MADDPG §4.2: each agent keeps approximate policies μ̂_i^j, trained by maximising the log-probability of agent j's actions with an entropy regulariser λ, on j's observations and actions from the replay buffer. They are used in place of the true policies only when computing the critic target ŷ. They are trained "in a completely online fashion" with one gradient step on recent samples before each critic update — [ar5iv 1706.02275](https://ar5iv.labs.arxiv.org/html/1706.02275)
- [PUBLISHED] In MADDPG's cooperative-communication task (speaker/listener) with λ=0.001, approximate policies matched true-policy success rates without significant slowdown, even though the learned approximation of the listener policy had fairly large KL from the true policy — [ar5iv 1706.02275](https://ar5iv.labs.arxiv.org/html/1706.02275)
- [PUBLISHED] Papoudakis, Christianos and Albrecht (NeurIPS 2021), "Agent Modelling under Partial Observability for Deep RL" (LIAM): encoder–decoder representations of other agents, trained using those agents' observations and actions but conditioned at execution "only on the local observations of the controlled agent". Replay relabeling is not mentioned — [arXiv 2006.09447](https://arxiv.org/abs/2006.09447)
- [PUBLISHED, analogous single-agent] HIGhER learns an instruction generator (state → instruction) from the agent's own past *successful* trajectories and uses it to relabel failed episodes with an instruction matching the achieved outcome. No external oracle is needed — [arXiv 1910.09451](https://arxiv.org/abs/1910.09451)
- [PUBLISHED, analogous] ETHER uses a referential-game speaker and listener as HER's goal-relabelling and predicate functions (BabyAI PickupDist). It is an arXiv preprint labelled "work in progress" — [arXiv 2307.15494](https://arxiv.org/abs/2307.15494)

### Inferences
- [EXTRAPOLATION] **Learned speaker model ("listener-side CHR").** Train f_φ(g) → m by regression on the listener's own buffer pairs (stored goal g, received message m):
  - For a Gaussian channel, MSE regression estimates E[m | g], which is the noiseless message, so denoising comes free.
  - For discrete messages, cross-entropy gives p̂(m | g), and the replacement is its mode.
  - At replay, replace m with f_φ(g′) for the relabeled goal g′. This is MADDPG §4.2 with the goal as the speaker's observation, plus HIGhER's idea of a generator that maps achieved outcomes to the communication used for relabeling.
  - It is speaker-free and architecture-blind: it is a separate small network, and the listener is unchanged.
  - It works for continuous messages.
  - It needs the stored goal in the listener's buffer. That holds in the user's setup, but it is privileged: the listener cannot see goals at execution time, only in the training data. That is the same information HER itself uses.
- [EXTRAPOLATION] Drift handling for f_φ:
  - (i) Train online with one or a few steps per update, as MADDPG does.
  - (ii) Fit on a recency window or with recency-weighted loss, since old (g, m) pairs encode a stale speaker code.
  - (iii) Condition on a fingerprint (training step), as in Foerster et al. (Q5).
  - (iv) Use the fit residual on recent samples as a confidence gate: fall back to plain HER or no relabeling when f_φ is uncertain or the residual is large.
- [EXTRAPOLATION] Risks of the learned speaker model:
  - f_φ lags the speaker, which reintroduces some staleness, though less than raw replay.
  - Early in training the speaker's messages are uninformative about g. f_φ then predicts an approximately constant message, so relabeled samples carry little information. This is benign (similar to ignoring the message), but it gives no early boost.
  - If the speaker is a deterministic function of the goal, the regression is well posed. If the speaker is stochastic and multimodal (e.g., several codes per goal), MSE averages modes, and a mixture-density or discrete head is needed.
  - Relabeled goals g′ that are achieved outcomes may lie outside the support of stored goals, especially early, so f_φ extrapolates. One mitigation is to replace m only when g′ is near the stored-goal distribution, for example via nearest-neighbour distance.
  - A nonparametric variant (kNN or kernel average of received messages for stored goals near g′) avoids training a network but costs a buffer search.
- The empirical MADDPG result (approximate policies with large KL still sufficed) is mild evidence that an imperfect speaker model can be good enough for replay correction. That is an inference, not a tested claim for messages.

### Gaps
- I did not find DPIQN details (Hong et al. 2018) or any teammate-modelling paper that uses its model to *regenerate* teammates' actions or messages in replay. I found no source showing this has been done.
- I did not check whether LIAM handles continuous actions.

## Q4. Multi-agent HER variants (MAHER, cooperative HER for MARL) and how they treat other agents' goal-dependent behaviour

### Takeaway
I found no published method named "MAHER" (Multi-Agent HER). The multi-agent HER-like methods I found (Competitive Experience Replay, SHER) do not address the fact that relabeling one agent's goal leaves teammates' goal-dependent actions or messages inconsistent. This gap is exactly what CHR addresses.

### Cited Findings
- [PUBLISHED] Competitive Experience Replay (CER) is a two-agent competitive exploration bonus that complements HER. It relabels rewards based on the other agent's visited states, not teammates' messages — [arXiv 1902.00528](https://arxiv.org/abs/1902.00528)
- [PUBLISHED] MHER, "Model-based HER", is single-agent and relabels with virtual goals from a learned dynamics model. It is unrelated to multi-agent settings despite the similar acronym — [arXiv 2107.00306](https://arxiv.org/abs/2107.00306)
- Searches for "multi-agent hindsight experience replay", "MAHER" and "cooperative HER teammates relabeling" returned no matching method; a search-engine summary also mentioned SHER (synchronised HER for multi-agent in-hand manipulation), which I could not verify from a primary source — [search: CER/MHER results above]; a 2025 goal-conditioned MARL paper ([arXiv 2509.10656](https://arxiv.org/abs/2509.10656)) appeared but is not a HER-relabeling method per the search summary.

### Inferences
- Within what I could find, "HER in MARL with goal-dependent teammate behaviour" is unaddressed in published work, apart from the user's own repo.

### Gaps
- I could not verify SHER's primary source or details.
- There may be workshop papers on multi-agent HER that searches missed.

## Q5. Importance-sampling and fingerprint methods for non-stationary MARL replay (Foerster et al. 2017)

### Takeaway
Multi-agent importance sampling reweights replayed samples by π_others^current / π_others^collection. It needs others' current action probabilities, has high variance, and is derived for discrete actions. Fingerprints (training iteration, ε) appended to the input need no other-agent access and work with any action type. Neither changes the content of the replayed message, so neither fixes the HER goal–message mismatch on its own.

### Cited Findings
- [PUBLISHED] XP+IS stores π_{−a}(u_{−a} | s) at collection time and weights the loss by π_{−a}^{t_r}/π_{−a}^{t_i} at replay. It assumes "we know the policies of the agents at each stage of training"; the ratio is "only an approximation" under partial observability; the variance is "large and unbounded", so weights are clipped to [0.01, 2] and normalised — [ar5iv 1702.08887](https://ar5iv.labs.arxiv.org/html/1702.08887)
- [PUBLISHED] XP+FP augments the observation with {e (iteration), ε}, so Q can condition on the training stage. Iteration-only fingerprints are problematic after convergence. Experiments are only in StarCraft micromanagement, and adding IS on top of FP gave no extra benefit — [ar5iv 1702.08887](https://ar5iv.labs.arxiv.org/html/1702.08887)
- [PUBLISHED] Decentralised off-policy MARL with per-agent buffers likewise needs the gap between current and historical policies for reweighting, and in continuous spaces it requires agents to communicate local messages to compute the weights — [arXiv 2111.00438](https://arxiv.org/abs/2111.00438)
- [PUBLISHED] Offline decentralised MARL notes that fingerprints, lenient learning, and concurrent replay need extra information (iteration number, ε) that may be unavailable — [arXiv 2108.01832](https://arxiv.org/abs/2108.01832)

### Inferences
- [EXTRAPOLATION] IS for HER messages: the "correct" message distribution for g′ is p_speaker(m | g′), so a weight p̂(m_stored | g′) / p̂(m_stored | g_stored) computed with the learned speaker model from Q3 would down-weight relabeled samples whose stored message is implausible for g′. This is speaker-free but discards most relabeled data when messages are informative. For continuous messages with low noise the weights are near-degenerate, i.e. almost always ~0. Replacing the message with f_φ(g′) dominates this.
- [EXTRAPOLATION] Fingerprints are a cheap add-on for the *learned speaker model's* drift (condition f_φ on training step). Fingerprinting the listener itself does not fix relabeling-induced message ignoring.

### Gaps
- I did not find IS-based message correction combined with HER in any paper.

## Q6. Summary assessment table (speaker-free candidates)

### Takeaway
Ranked by fit: (1) a learned speaker model f_φ(g) from the listener's own (stored goal, message) pairs, used to replace m with f_φ(g′) (MADDPG §4.2 combined with HIGhER-style generation; extrapolation); (2) a nonparametric lookup of messages received for stored goals near g′ (HAC-style "use what actually happened"; extrapolation); (3) the HIRO-style listener-likelihood argmax (published in HRL, extrapolated here; fails in the message-ignoring regime); (4) IS or fingerprints (published; reweight rather than replace, which is weak for this failure mode). No published method does the CHR operation itself.

### Cited Findings

| Method (source) | Needs other agent's policy? | Continuous msgs? | Drift handling | Cost | Main risk |
|---|---|---|---|---|---|
| A&D CC/OCC ([2010.01192](https://arxiv.org/abs/2010.01192)) [PUBLISHED] | Yes (sender policy + sender obs) | Not tested (discrete Gumbel) | Exact: queries current sender | 1 sender fwd pass/sample | Not speaker-free; uses stored goal, so no HER fix; channel noise re-sampled |
| HIRO max-likelihood relabel ([1805.08296](https://arxiv.org/abs/1805.08296)) [PUBLISHED in HRL] | Needs the *lower* (here: listener's own) policy only | Yes (designed for continuous goals) | Uses current lower policy | ~10 candidates × c steps fwd passes | As message fix [EXTRAPOLATION]: listener-centric meaning; flat when listener ignores messages |
| HAC hindsight action ([1712.00948](https://arxiv.org/abs/1712.00948)) [PUBLISHED in HRL] | No | Yes | Uses achieved outcome | Negligible | Message analogue needs a goal→message lookup [EXTRAPOLATION] |
| MADDPG approx. policies ([1706.02275](https://arxiv.org/abs/1706.02275)) [PUBLISHED, critic only] | No (learned from data) | Yes (Gaussian/deterministic heads) | Online updates | Small extra net | Lag; mode averaging; extrapolation off stored-goal support [EXTRAPOLATION when used as f_φ] |
| HIGhER generator ([1910.09451](https://arxiv.org/abs/1910.09451)) [PUBLISHED, single-agent] | No | Language (discrete) | Retrained online | Small net | Generator errors relabel wrongly |
| Foerster IS ([1702.08887](https://arxiv.org/abs/1702.08887)) [PUBLISHED] | Yes (others' action probs) | Derived discrete | Ratio current/old | Cheap | High variance; reweights, doesn't replace |
| Foerster fingerprints ([1702.08887](https://arxiv.org/abs/1702.08887)) [PUBLISHED] | No | Yes | Conditions on training stage | Negligible | Doesn't fix goal–message mismatch |

### Inferences
- [EXTRAPOLATION] A clean experimental design: report CHR (speaker query) as the upper reference and "learned-speaker CHR" (f_φ fit on the listener buffer) as the realistic method. Ablate recency windows to show drift tracking. Per the user's memory notes, privileged references should not be framed as competitors.
- [EXTRAPOLATION] A diagnostic: track ‖f_φ(g) − speaker(g)‖ over training to quantify lag against the drifting speaker.

### Gaps
- No source found for DPIQN or Off-Belief Learning in this context. I did not search either in depth.
- Results for any learned-speaker-model variant in this setting are untested.
