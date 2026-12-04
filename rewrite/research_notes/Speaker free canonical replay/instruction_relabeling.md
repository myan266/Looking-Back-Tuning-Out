# Hindsight relabeling of instructions, language and messages: candidates for a speaker-free CHR

Scope: methods that relabel the goal/instruction/message of replayed experience in hindsight, especially those that learn the relabeler, assessed as ways to get CHR's effect (replace a relabeled sample's message with the speaker's noiseless message for the new reward goal) without querying the speaker.

Labels used below: **[PUBLISHED]** = what a paper actually does; **[EXTRAPOLATION]** = my proposal or reading, not in any paper I found.

## 1. Hindsight instruction relabeling methods: how the relabeler is obtained and how they handle its errors and staleness

### Takeaway
Single-agent language-goal HER work splits into two groups. Oracle or scripted relabelers: ACTRCE (environment teacher), HIR (scripted correct/incorrect instruction swap) and Röder's HEIR (environment expert). Learned relabelers: HIGhER and Röder's HIPSS learn state(-sequence) to instruction from successful episodes only. DIAL fine-tunes CLIP on a small human-labeled set and ranks candidate instructions. ETHER uses an emergent-communication speaker as the relabeler. The learned ones handle error in three ways: (a) switch the generator on only after a validation-accuracy criterion, (b) rely on HER being robust to noisy goals, and (c) in DIAL, filter by confidence, trading label quantity against precision. None addresses generator staleness explicitly. ETHER only notes that relabeled data become non-stationary while the speaker trains.

### Cited Findings
**HIGhER (Cideron et al. 2020)** — [arXiv 1910.09451](https://arxiv.org/abs/1910.09451)
- Learns a mapping m_w: final state s_T -> instruction g, "by using past successful trajectories." If f(s_T, g)=1, the pair <s_T, g> is added to dataset D. "We only keep positive pairs in order to train a discriminative mapping model." Failed episodes get a substitute goal m_w(s_T) and are added to replay with recomputed rewards. m_w is retrained "at regular intervals" from minibatches of D. — [HIGhER PDF](https://arxiv.org/pdf/1910.09451)
- Error handling: a footnote says the mapper "can be utilized with an accuracy criterion over a validation set." In experiments they start using it after 1000 positive trajectories, at about 18% validation accuracy. Accuracy climbs to 78% after 5M steps. — [HIGhER PDF](https://arxiv.org/pdf/1910.09451)
- Noise robustness (with a synthetic relabeler plus injected attribute-swap noise): the agent "performs 80% as well as an agent with perfect expert feedback even when the mapping function has a 50% noise-ratio per attribute." Even 80% noise still beats vanilla DQN. Turning the generator on at 0, 1000 or 2000 positives (about 0/20/50% accuracy) did not change final success, but "under-trained goal generators might hurt the training in some environments." — [HIGhER PDF](https://arxiv.org/pdf/1910.09451)
- Staleness/drift: the only remark is that the mapper "is trained on a moving dataset, it could overfit to the first positive samples, but in practice it escapes from local minima." There is no recency weighting. The goal space is fixed natural language, so the target mapping itself does not drift. — [HIGhER PDF](https://arxiv.org/pdf/1910.09451)
- Dynamics: relabeled transitions are about 40% of replay when the generator switches on and about 15% after 5M steps, as real successes grow to about 60%. — [HIGhER PDF](https://arxiv.org/pdf/1910.09451)

**ACTRCE (Chan et al. 2019)** — [arXiv 1902.04546](https://arxiv.org/abs/1902.04546)
- The teacher is rule-based and environment-provided ("use the underlying emulator states to generate the teacher instruction"), not learned. The authors note that a learned teacher would need a goal generator, which they leave open. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1902.04546)
- It uses positive advice (an achieved goal, reward 1) and negative "discouraging" advice (an unachieved desired goal, reward 0). Advice given only during the first 1% of frames still works well (GRU: 0.73 MT vs 0.80 with full advice). — [ar5iv](https://ar5iv.labs.arxiv.org/html/1902.04546)

**HIR, Hindsight Instruction Relabeling (Zhang et al. 2023)** — [arXiv 2302.05206](https://arxiv.org/abs/2302.05206)
- Relabeling is a scripted rule: keep the instruction if the output is correct, otherwise swap in the opposite instruction. There is no learned generator. Training alternates online sampling with offline relabeling and supervised loss, plus a contrastive term across the batch's instructions and an entropy term. Removing entropy regularization dropped Geometric Shapes from 90.3 to 47.2. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2302.05206)

**Röder et al. 2022, HEIR / HIPSS** — [arXiv 2204.04308](https://arxiv.org/abs/2204.04308)
- HEIR relabels with instructions from an environment "expert." HIPSS replaces the expert with a seq2seq model that predicts instructions from state sequences. It is trained self-supervised on positive samples: trajectories that earned the sparse reward, with their instruction. This explicitly follows HIGhER. — [Röder PDF](https://arxiv.org/pdf/2204.04308v2)
- The abstract reports that hindsight instructions help more as task complexity grows, and that the self-supervised language generation ("self-talk") variant improves performance by about one third. — [arXiv abstract](https://arxiv.org/abs/2204.04308); code at [github.com/frankroeder/hipss](https://www.github.com/frankroeder/hipss)

**DIAL (Xiao et al. 2022)** — [arXiv 2211.11736](https://arxiv.org/abs/2211.11736)
- CLIP (ViT-B/32) is fine-tuned contrastively on 5,600 crowd-labeled episodes (first and last frame paired with the instruction). It then scores a pool of 18,719 candidate instructions (human plus GPT-3) for about 80k unlabeled episodes. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2211.11736)
- Precision vs quantity: top-k accuracy falls from 68.0% (k=1) to 57.0% (k=10), while min-p accuracy rises from 61.9% (p=0.1) to 76.0% (p=0.3). The best downstream setting was the middle one, min-p p=0.2 (38.5k episodes, 68.8% accurate). Non-visual augmentation (Gaussian noise, synonyms, GPT-3 paraphrase) was generally worse than none. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2211.11736)

**ETHER (Denamganaï et al., 2023, v4 2026)** — [arXiv 2307.15494](https://arxiv.org/abs/2307.15494)
- A referential-game speaker (state -> emergent utterance) serves as HER's relabeling function m(s_T), and the RG listener serves as the predicate function. The emergent language is partly aligned to instruction language through co-occurrence statistics between instructions and observations. — [ETHER PDF](https://arxiv.org/pdf/2307.15494)
- Degenerate solutions they name: "collapsed relabelling functions" (e.g., the same instruction for every state) and trivial predicates. They prove their RG-derived pair avoids both. — [ETHER PDF](https://arxiv.org/pdf/2307.15494)
- Staleness: "While the instruction generator/speaker agent is being trained, the resulting goal re-labelled experiences that enters the replay buffer are presumably non-stationary." They attribute weaker variants' performance to this and use R2D2 burn-in to stabilise. There is no explicit refresh of stored relabels. Relabeling is also gated on "RG validation accuracy ... high enough." — [ETHER PDF](https://arxiv.org/pdf/2307.15494)

### Inferences
- In every learned-relabeler paper, the generator writes the **goal/instruction the policy conditions on**, in a single-agent setting. None writes a **message from another learning agent**. In those papers the target mapping (state -> natural-language instruction) is fixed. In our setting the target (goal -> speaker's current message) drifts. That drift is the main way our problem differs and the main thing these papers leave unsolved.
- HIGhER/HIPSS must filter to successful episodes because their input is the achieved state, so only successful pairs are correctly labeled. **[EXTRAPOLATION]** In our setting every logged (stored goal, message) pair is a correct sample of the speaker's policy at log time, whether or not the episode succeeded, because the stored goal is the speaker's input. A listener-side speaker model therefore needs no success filtering and has far more data than HIGhER's generator. The cost is that the labels come from many past speaker versions.
- HIGhER's noise experiment and DIAL's precision/quantity curve both suggest an imperfect replacement message can still help. Both also motivate gating: use the model only where it is confident or validated.

### Gaps
- I did not verify ELLM (Du et al. 2023) or any method called "LEGO" in this context. ELLM proposes LLM goals for exploration and is not, as far as I know, a replay relabeler. I could not identify which "LEGO" paper was meant.
- I did not check Semantic Scholar citation lists of HIGhER/ACTRCE exhaustively. Only ETHER and HIPSS surfaced as direct learned-relabeler descendants.

## 2. The key analogy: a listener-side learned speaker model (goal -> message) used to regenerate replayed messages. Has anyone done exactly this?

### Takeaway
I found no published method that replaces a replayed message with a **learned, listener-side model's** message (its mean or mode) for the relabeled goal. The nearest neighbours each miss one ingredient:
- **HIGhER/HIPSS** learn the right kind of map (outcome -> instruction) from logged data, but it is single-agent and replaces the goal itself, not a teammate's message.
- **Ahilan & Dayan (2021)** regenerate replayed messages for the listener, but by querying the speaker's current policy (speaker access), and only for staleness, not under HER.
- **ETHER** uses a speaker as the relabeler, but the speaker is a separately trained RG agent that generates goals, not a model of a teammate.

The proposed "learned speaker model" is therefore, as far as I can tell, a novel combination: HIGhER's learned relabeler, applied to A&D's message correction, to remove A&D's (and CHR's) need for speaker access.

### Cited Findings
- **Ahilan & Dayan, "Correcting Experience Replay for Multi-Agent Communication" (ICLR 2021)** — [arXiv 2010.01192](https://arxiv.org/abs/2010.01192). They note that past messages "may not accurately reflect the current communication policy." Their correction "relabels the Listener's experience by generating a new message using the Speaker's current policy" plus a learned communication model mapping sent to received messages. It is applied only to the listener's samples. An ordered variant propagates corrections along chains of agents. — [arXiv PDF](https://arxiv.org/pdf/2010.01192); [OpenReview](https://openreview.net/forum?id=xvxPuCkCNPO). The ordered-variant detail comes from a secondary summary ([liner.com](https://liner.com/review/correcting-experience-replay-for-multiagent-communication)) and was not verified against the paper.
- **HIGhER**: learned outcome -> instruction map trained online on logged successful pairs, used to relabel replay; see section 1. — [arXiv 1910.09451](https://arxiv.org/abs/1910.09451)
- **ETHER**: an RG speaker is used as HER's relabeler, with acknowledged non-stationarity. — [arXiv 2307.15494](https://arxiv.org/abs/2307.15494)
- **Lin et al. 2021**, "Learning to Ground Multi-Agent Communication with Autoencoders" (NeurIPS 2021). Speakers learn messages by autoencoding observations, decoupling message grounding from RL. This is a way to make messages informative without listener-side relabeling, but it changes the speaker's objective, so it is not a replay rule. — [arXiv 2110.15349](https://www.arxiv.org/pdf/2110.15349)
- A web search for this exact combination (replay, relabel, message, learned speaker model) surfaced only A&D, ETHER and the user's own repository (Looking-Back-Tuning-Out, which describes the TCHR/CHR method). — [GitHub](https://github.com/myan266/Looking-Back-Tuning-Out)

### Inferences — [EXTRAPOLATION] candidate speaker-free strategies, each assessed
All of these use only the listener's buffer (obs, received message, stored goal, achieved outcome), are architecture-blind (they change only the replayed message), and work for continuous messages unless noted.

1. **Learned speaker model, mean ("HIGhER for messages").** Fit ĝ -> m̂(ĝ) by regression (MSE) on logged (stored goal, received message) pairs. On relabel to goal g', replace the message with m̂(g').
   - Speaker access: none.
   - Continuous-ready: yes. Under zero-mean Gaussian speaker or channel noise, the MSE fit estimates the noiseless mean, which is exactly CHR's target.
   - Drift: train on a recent window, or recency-weight the regression (e.g., exponential weights on insertion step). Refit every K updates. A&D's motivation shows drift matters.
   - Cost: one small network, or for discrete goals, a per-goal running mean (an EMA of messages per goal is the closed-form version).
   - Risks:
     - A multimodal per-goal message distribution makes the mean meaningless (e.g., a stochastic discrete speaker, or two codes for one goal).
     - Early in training the model collapses to a near-constant message, analogous to ETHER's "collapsed relabelling function". This is no worse than HER's message-goal mismatch, but no better.
     - It is biased toward old codes when the window is long.
     - Unseen goals require generalization (HIGhER/HIPSS report some compositional generalization for instructions).
2. **Mode / density version.** Use a categorical classifier for discrete messages (argmax) or a mixture density network for continuous ones (pick the highest-weight component's mean). This handles multimodality, at the cost of a model choice and possibly flipping between modes across refits.
3. **Gated use (from HIGhER footnote, ETHER, DIAL min-p).** Replace the message only for goals where the model is validated: low held-out error, or the message is predictive of the goal (e.g., a goal-classifier from message has accuracy above a threshold). Otherwise fall back to standard HER or to no relabeling for that sample. This limits damage from an under-trained or stale model.
4. **Recent-donor retrieval (non-parametric).** On relabel to g', copy the message from a recent buffer sample whose stored goal is g' (or nearest in goal space for continuous goals). It needs no model and works with continuous messages. It tracks drift if donors come from the newest window. It keeps one sample's speaker noise, so it is noisier than CHR's noiseless message, and it is a stochastic, continuous-ready cousin of the rejected count-based rule.
5. **Restrict relabeling to message-consistent samples (HIR/ACTRCE-style filtering, not generation).** Only relabel when g' equals the stored goal, or when the model rates the stored message as likely under g'. This reduces HER's benefit, but never pairs a message with the wrong goal. It is a baseline, not a full replacement.

### Gaps
- I found no empirical evidence on how much listener-side speaker-model error CHR's benefit can tolerate. HIGhER's noise curve (single-agent, instruction goals) is the only proxy.
- I found no paper studying recency-weighted relabelers against a drifting target.

## 3. Emergent-communication work that relabels/regenerates messages in replay or uses message noise/augmentation

### Takeaway
Regenerating messages in replay exists only in speaker-access form (Ahilan & Dayan). Message noise or augmentation in emergent communication is studied for **robust protocols** (channel noise during training), not as a replay correction. It would not fix HER's message-goal mismatch, though it hints that a listener trained on noisy or regenerated messages can stay robust.

### Cited Findings
- Training a referential game with channel noise yields protocols "highly robust to noise ... even without noise, at test time." — [Vital, Sardinha, Melo, AAMAS 2025](https://aamas.csc.liv.ac.uk/Proceedings/aamas2025/pdfs/p2115.pdf)
- Certain noise levels push senders toward more compositional (rather than more redundant) messages, under erasure/deletion channels. — [IJCNLP-AACL 2025](https://preview.aclanthology.org/ingest-ijcnlp-aacl/2025.ijcnlp-long.168.pdf)
- Continuous, lossy acoustic channels for emergent communication (Eloff et al.) — [arXiv 2111.02827](https://arxiv.org/abs/2111.02827v1)
- Emergent discrete communication in semantic (continuous embedding) spaces — [arXiv 2108.01828](https://arxiv.org/pdf/2108.01828)
- DIAL found plain Gaussian-noise and synonym augmentation of instructions generally **worse** than no augmentation. Only grounded (CLIP-selected) relabels helped. — [ar5iv 2211.11736](https://ar5iv.labs.arxiv.org/html/2211.11736)

### Inferences
- **[EXTRAPOLATION]** Noise augmentation of replayed messages, without changing which goal they are paired with, does not touch the core failure (a message paired with the wrong reward goal). It is a robustness add-on, not a CHR substitute. DIAL's result that ungrounded augmentation hurts supports this.
- **[EXTRAPOLATION]** A&D's correction plus a listener-side speaker model in place of the speaker query is the cleanest framing of the speaker-free variant. It lets the paper position the method directly against A&D: the same correction, with the speaker replaced by a learned model and applied at the relabeled goal.

### Gaps
- I did not find papers using message dropout or noise specifically inside off-policy MARL replay (e.g., Message-Dropout, Kim et al. 2019) in this search budget. I am not including them without verification.
- I did not verify whether any work after 2023 (e.g., papers citing A&D) already learns the speaker model listener-side. A targeted citation check of arXiv 2010.01192 is the highest-value next step to confirm novelty.
