# Speaker-free canonical replay: estimators of a "canonical message per goal" and alignment alternatives

Scope: listener-side estimation of the speaker's noiseless message c_t(g) for a goal g, using only the listener's own buffer (observations, logged messages m, achieved outcomes, stored episode goals g), architecture-blind, continuous-ready, tracking a drifting speaker. Labels used below: **[PUBLISHED]** = an existing published method, described as published; **[EXTRAPOLATION]** = my proposal or derivation applying published tools to this setting (not tested in any paper I found).

Notation: speaker emits m = c_t(g) + noise (continuous) or m ~ pi_t(.|g) with c_t(g) = argmax pi_t(.|g) (discrete). CHR replaces a replayed message with c_t(g_reward). The listener sees pairs (g_stored, m_logged, episode time tau) in its buffer.

## 1. Learned conditional models of the speaker's output (mean, median, mode, quantized)

### Takeaway
Pick the estimator to match the statistic that equals the noiseless message under the speaker's noise. For zero-mean additive Gaussian action noise (DDPG/TD3-style), mean regression (MSE) of m on g is consistent. A coordinate-wise **median** regression (L1 loss) is the safer default for continuous messages: it is also consistent under Gaussian noise, and it stays correct when the noisy action is clipped or squashed (tanh), where the mean is biased. For argmax-word speakers with softmax/Gumbel/epsilon exploration, the argmax word is the **mode** of p(m|g), so a classifier p_hat(m|g) followed by argmax (equivalently a recency-weighted count) is the right estimator. MDN or mean-shift mode estimates are only needed if a continuous speaker's message distribution per goal is genuinely multimodal, which is not the case for a deterministic actor plus unimodal noise.

### Cited findings
- A&D's correction (the reference point for CHR) relabels a received message "to make it likely under the communicator's current policy", and is applied "using the framework of centralised training with decentralised control ... in which extra information – in this case the policies and observations of other agents – is used during training". It therefore needs speaker access. Discrete messages are produced with the Straight-Through Gumbel estimator, and the Speaker's message is regenerated "using the Speaker's current policy" [PUBLISHED] — [Ahilan & Dayan, ICLR 2021, arXiv 2010.01192](https://arxiv.org/abs/2010.01192)
- TD3 explores with additive noise drawn from a normal distribution N(0, sigma) on the deterministic actor output, i.e. zero-mean. I could not confirm the exact sigma = 0.1 from the fetched text — [Fujimoto et al., arXiv 1802.09477](https://arxiv.org/abs/1802.09477)
- Mixture density networks (Bishop 1994) pair a neural network with a mixture model to represent arbitrary conditional densities and are trained by minimizing negative log-likelihood. For a conditional GMM, the component means are a "relatively effective approximation" of the conditional modes. MDNs are reported to suffer from training inefficiency and mode collapse into a single Gaussian — [modal regression paper, arXiv 2002.06195](https://arxiv.org/abs/2002.06195); [CEC-MMR, arXiv 2504.07301](https://arxiv.org/abs/2504.07301)
- Modal regression (estimating the conditional mode(s) rather than the conditional mean) is an established problem with parametric approaches, e.g. an implicit-function method — [Implicit function learning approach for parametric modal regression, arXiv 2002.06195](https://arxiv.org/abs/2002.06195)
- Precedent for decentralized, listener-side models of another agent's output: in Jaques et al., each agent "carries an internal neural network Model of Other Agents (MOA) ... trained to predict the actions of every other agent". It is trained from observed behaviour, with no centralised access, so the influence reward can be computed by independent agents [PUBLISHED] — [Jaques et al., ICML 2019, arXiv 1810.08647](https://arxiv.org/abs/1810.08647)
- DRON pairs a Q-network with an opponent module that infers the opponent's strategy from observations, optionally with explicit supervision through multitasking. It is reported to adapt to non-stationary opponent strategies [PUBLISHED] — [He et al., ICML 2016, arXiv 1609.05559](https://arxiv.org/abs/1609.05559)

### Inferences
- **Mean regression m_hat(g) = argmin E||m - f(g)||^2 [EXTRAPOLATION]**. It is consistent for c_t(g) only if the noise is zero-mean in message space after any post-processing. Failure modes:
  - The action is clipped to bounds. With c near a bound, E[clip(c + eps)] is pulled toward the interior, so the estimate is biased.
  - The message is tanh-squashed after the noise, as in SAC-style or tanh-Gaussian policies. E[tanh(u)] != tanh(mu).
  - Parameter-space noise: zero-mean in weights does not mean zero-mean in output.
  - Ornstein-Uhlenbeck noise (original DDPG) is zero-mean at stationarity but temporally correlated within an episode. If m is per-step, the samples within an episode are not independent, so the effective sample size is smaller than the count.
- **Coordinate-wise median regression (L1 / quantile-0.5 loss) [EXTRAPOLATION, recommended default for continuous]**. Suppose per-dimension noise is symmetric and unimodal around c. Then the median equals c. Because the median commutes with monotone maps (clip, tanh) applied per coordinate, median(clip(c + eps)) = clip(c) = c whenever c is inside the bounds, and median(tanh(u)) = tanh(median u). The median is also more robust to a few stale or outlier messages from older speaker versions. The cost is the same as MSE regression, with a different loss.
- **Discrete argmax-word speaker [EXTRAPOLATION]**. Under softmax sampling, Gumbel-max, or epsilon-greedy, the most probable word is the argmax word, so c_t(g) = mode of p_t(m|g). Training a small classifier p_hat(m|g) with cross-entropy on recent (g_stored, m_logged) pairs and taking argmax is a consistent mode estimator. With a tabular goal, it reduces to (smoothed, recency-weighted) counting. A learned model adds value only when goals are structured or continuous and the model can share strength across goals, or when it is combined with recency weighting (Section 2). The "counting is too weak" judgement most likely reflects drift and small per-goal samples rather than a wrong statistic, so improving the drift handling matters more than replacing counting with a fancier model.
  - Failure mode: when the speaker's softmax is near-uniform early in training, the mode is poorly identified. The estimated argmax then flips between words, injecting label noise.
  - Mitigation: only relabel with c_hat when the estimated top-word margin p_hat(1st) - p_hat(2nd) exceeds a threshold; otherwise keep the logged message. This is a confidence gate, similar in spirit to A&D only using the policy when it is meaningful. **[EXTRAPOLATION]**
- **Multi-token or sequence messages [EXTRAPOLATION]**. The per-position argmax of a classifier is not the sequence argmax. If the speaker decodes greedily token by token, a token-wise autoregressive classifier with greedy decoding matches it.
- **MDN / mean-shift mode [EXTRAPOLATION]**. Use these only when p(m|g) is multimodal, e.g. a speaker that uses synonyms, or a stochastic latent per episode. Take the highest-weight component mean, or run mean-shift over recent messages for goal g. The risks are known MDN training instability and mode collapse (cited above), and the extra hyperparameter (number of components). For a deterministic actor plus Gaussian noise it is overkill, and the median is enough.
- **Quantization for discrete messages sent as one-hot or relaxed vectors [EXTRAPOLATION]**. If the logged message is a relaxed vector (Gumbel-softmax sample), then argmax of the mean of the logged relaxed vectors for g estimates the mode only approximately. Use a classifier on the argmax tokens instead.

### Gaps
- No paper found that estimates another agent's *noiseless* (exploration-free) message or action from logged data in order to relabel replay. MOA and DRON predict the *behaviour* (noisy action distribution). Extracting its mode or median is my step.
- Exact TD3 sigma not confirmed from source text.

## 2. Tracking a drifting speaker (recency weighting, windows, change detection)

### Takeaway
Any estimator of c_t(g) from logged data lags the current speaker. The design choice is the effective window: short windows cut staleness bias but raise noise variance, long windows do the reverse. The non-stationary bandit literature (discounted and sliding-window estimators) and the concept-drift literature (adaptive windows such as ADWIN) give principled versions. MARL replay papers show the same staleness problem and offer fingerprints and recency-limited buffers. An SGD-trained regressor with a constant learning rate, trained on a recency-limited slice of the buffer, already implements implicit exponential forgetting.

### Cited findings
- Discounted UCB (Kocsis & Szepesvari) and sliding-window UCB (introduced by Garivier & Moulines) handle piecewise-stationary rewards with unknown breakpoints and are almost rate-optimal. Any policy with logarithmic regret in the stationary case cannot get regret below order T/log T when there are breakpoints. In other words, estimators tuned for stationarity fail under drift [PUBLISHED] — [Garivier & Moulines, arXiv 0805.3415](https://arxiv.org/abs/0805.3415)
- Concept drift is defined as a change over time in the relation between input data and target. The survey categorizes adaptation strategies, including windowing and forgetting [PUBLISHED] — [Gama et al., ACM CSUR 2014](https://eprints.bournemouth.ac.uk/22491/). ADWIN (adaptive windowing) is from Bifet & Gavalda, SDM 2007 (reference confirmed via the survey's bibliography, not fetched directly).
- In multi-agent replay, independent Q-learning makes the replay memory non-stationary. Foerster et al. propose two fixes: (a) importance sampling with stored joint-action probabilities, whose ratios become high-variance as epsilon decays and give only slight gains; (b) a **fingerprint**, conditioning on information about the age of the sampled data, which "provides sufficient disambiguation for the model to track the quality of the other agents' policies over the course of training". Combining the two gives no extra benefit [PUBLISHED] — [Foerster et al., ICML 2017, arXiv 1702.08887](https://arxiv.org/abs/1702.08887)
- A&D explicitly motivate relabeling over reweighting: importance ratios "can have large or even unbounded variance". Their correction is presented as "a window into a general strategy for learning in non-stationary environments, in which acquired information in the present is used to alter past experience" — [Ahilan & Dayan, arXiv 2010.01192](https://arxiv.org/abs/2010.01192)
- Fedus et al. separate replay capacity from the "age of the oldest policy" in the buffer, and report that Rainbow improves with more on-policy data, i.e. a smaller oldest-policy age [PUBLISHED] — [Fedus et al., ICML 2020, arXiv 2007.06700](https://arxiv.org/abs/2007.06700); [ICML slides](https://ICML.cc/media/icml-2020/Slides/6751.pdf)
- DRON reports adapting to non-stationary opponent strategies — [He et al., arXiv 1609.05559](https://arxiv.org/abs/1609.05559)

### Inferences
- **Exponentially recency-weighted estimator [EXTRAPOLATION of discounted estimators]**. Per goal, c_hat <- (1 - alpha) c_hat + alpha m for continuous messages (or an EW median via a stochastic median update c_hat += alpha * sign(m - c_hat)), and EW counts for discrete messages.
  - Bias/variance under a drifting target: if c drifts at speed v per sample of that goal, the lag bias is about v (1 - alpha)/alpha and the noise variance is about alpha sigma^2/(2 - alpha). The optimum alpha grows with v/sigma.
  - If c follows a random walk, the steady-state Kalman filter for the local-level model is exactly an EWMA, so alpha can be set from estimated drift and noise variances. (Standard result, no source fetched this session.)
  - Counting per goal makes the effective time constant depend on how often goal g is visited. Rare goals get stale. Weighting by wall-clock episode index instead of per-goal sample count makes that explicit, and the estimate's age per goal can drive a confidence gate.
- **Train the conditional model only on the most recent N episodes [EXTRAPOLATION, the sliding-window analogue]**. Mirrors sliding-window UCB and Fedus's "oldest policy" factor. A cheap implementation: a small MLP f(g) trained each update on a minibatch drawn from the last N episodes (the listener buffer already stores them), with a constant learning rate. Cost: one extra small forward/backward per update. The risk is N too small for rare goals.
- **Fingerprint-conditioned estimator [EXTRAPOLATION of Foerster et al.]**. Fit f(g, tau) with tau = episode index (normalized), and query at tau = now. This lets the model use all data while modelling drift. The risk is extrapolation beyond the newest training tau, which is fragile when drift is fast or nonlinear. Querying at tau = newest observed tau (not "now") is safer.
- **Change detection [EXTRAPOLATION of ADWIN / drift detection]**. Per goal, monitor the running residual ||m - c_hat(g)|| (continuous) or the agreement rate of logged word with c_hat(g) (discrete). When ADWIN or a CUSUM test flags a change, reset or shrink the window for that goal. Most useful when the speaker changes in jumps, e.g. a discrete speaker whose argmax word for a goal flips. A gradual continuous drift is better served by EWMA.
- **Coupling to the speaker's learning rate**. Drift is largest early, when both agents learn fast. A schedule that starts with a short window and lengthens it as the speaker's message stability (measured by the residual above) improves is a natural heuristic. **[EXTRAPOLATION]**
- **Residual staleness is inherent**. Even a perfect estimator lags by about the window length, while CHR with speaker access has zero lag. Expect a speaker-free method to sit between the sampled-message baseline and CHR, and to approach CHR as the speaker converges.

### Gaps
- No source found that quantifies how much staleness lag hurts message-conditioned listeners specifically.
- ADWIN original paper not fetched. Its guarantees are cited second-hand via the survey's reference list.

## 3. Message-space denoising without a goal-conditioned model (snapping, clustering, VQ, denoised borrowing)

### Takeaway
Snapping or clustering logged messages only **denoises**. By itself it does not fix the HER mismatch, which comes from relabeling the goal while keeping the old goal's message. To relabel you still need a goal-to-message map, but it can be read off cluster labels (the majority stored goal per cluster) instead of a regressor. The "borrowing" variant that matched the sampled-message baseline carries one noise draw per borrowed message. Aggregating k borrowed messages removes the noise: mean or coordinate-wise median for unimodal continuous, medoid for multimodal or on-support needs, majority vote for discrete.

### Cited findings
- VQ-VAE learns discrete codes by vector quantization: an encoder output is snapped to the nearest codebook vector. Its discrete latents help avoid posterior collapse [PUBLISHED as a representation method; its use as a message denoiser is my extrapolation] — [van den Oord et al., NeurIPS 2017, arXiv 1711.00937](https://arxiv.org/abs/1711.00937)
- The modal-regression and CEC-MMR literature uses clustering (cross-entropy clustering, which identifies the number of Gaussian components automatically) as an alternative to density estimation for multimodal targets — [CEC-MMR, arXiv 2504.07301](https://arxiv.org/abs/2504.07301)

### Inferences
- **Nearest-centroid snapping with goal-labelled centroids [EXTRAPOLATION]**. Run (EW / mini-batch) k-means on recent logged messages, and label each centroid by the majority (or recency-weighted majority) stored goal among its members. For relabeled goal z, use the centroid whose label is z. This equals a mode estimate when clusters are well separated, i.e. noise is small compared with the distance between goals' messages. It fails when the speaker has not yet separated goals (early training): clusters then mix goals, and the labels are unreliable. Use label purity as a confidence gate.
- **Snapping the sample's own message (no relabel) [EXTRAPOLATION]**. Replacing m_logged by its nearest centroid denoises but keeps the old goal's message. It corresponds to the "denoising-only" component (CHR at rho = 0), not the relabeling component. It should not fix the HER-induced message-ignoring.
- **Denoised borrowing [EXTRAPOLATION]**. For relabeled goal z, draw k logged messages from the most recent episodes with g_stored = z, and aggregate them:
  - Continuous, zero-mean Gaussian noise: mean of k gives noise variance sigma^2/k, plus staleness from the window. With clipping or squashing, use the coordinate-wise median.
  - Multimodal or "must lie on support": take the **medoid**, the logged message minimizing the summed distance to the others. It is always a message the speaker actually sent and is robust to outliers. For k samples from a unimodal distribution it concentrates near the mode or median as k grows, but its variance falls more slowly than the mean's.
  - Discrete: majority vote among k borrowed words, which is a sample mode. Ties or low margins mean the speaker is undecided, so keep the logged message or skip.
  - Effective noise reduction needs k large enough while the window stays recent. Rare goals force a trade-off, and EW weights across older episodes for that goal help.
  - Cost: one buffer index per goal (goal -> recent episode ids) and k gathers per relabeled sample. This is cheaper than a network, and the aggregation can be cached per goal per update.
- Plain borrowing matched the sampled-message baseline, which is consistent with this view. A single borrowed message has the same noise as the speaker's live message, so it reproduces "sampled-message relabeling" in distribution, and it is staler. The gain over it has to come from aggregation.
- **VQ as a listener-side bottleneck on incoming messages [EXTRAPOLATION]**. A codebook layer in front of the listener's message input would change the listener architecture, which conflicts with the architecture-blind constraint. Prefer offline snapping in the replay pipeline.

### Gaps
- No published use found of medoid or median aggregation of logged messages to denoise another agent's communication in replay.

## 4. Alignment alternatives that avoid an explicit canonical message

### Takeaway
Contrastive goal–message objectives (InfoNCE on (g_stored, m_logged) pairs) learn a compatibility score without speaker access. The score can be used (a) to *retrieve* a replacement message for a relabeled goal from logged messages, or (b) as an auxiliary loss that keeps the listener's message pathway goal-informative, alongside listener-only "positive listening" losses (Eccles et al.). Caveat: the contrastive argmax picks the most *goal-distinctive* message (it maximizes p(m|g)/p(m)), not the noiseless one. These are biases toward using messages, not corrections of the relabel mismatch, and none of them is a drop-in replacement for CHR's relabel.

### Cited findings
- Contrastive RL: representations are trained so that their inner product corresponds to a goal-conditioned value function. Contrastive representation learning can be a full goal-conditioned RL method, reported to beat prior non-contrastive methods including offline, and on image tasks without augmentation or auxiliary objectives [PUBLISHED] — [Eysenbach et al., NeurIPS 2022, arXiv 2206.07568](https://arxiv.org/abs/2206.07568)
- InfoNCE (CPC) maximizes mutual information between encoded representations via a noise-contrastive loss. Minimizing it maximizes a lower bound on MI, per secondary sources: Hénaff et al. state the loss "has been shown to maximize the mutual information" [PUBLISHED] — [van den Oord et al., arXiv 1807.03748](https://arxiv.org/abs/1807.03748); [Hénaff et al., arXiv 1905.09272](https://arxiv.org/abs/1905.09272)
- Positive listening loss (Eccles et al.): L_pl = -sum_a |pi(a|x_t) - pi_bar(a|x'_t)|. Here x'_t is the trajectory with messages removed, and pi_bar is a learned no-message policy, trained by cross-entropy toward the message-conditioned policy with zeroed message inputs. It uses only the listener's own network and observed messages, with **no speaker access**. The positive signalling loss is speaker-side (marginal message entropy high, conditional entropy near a target). Both are appended to RIAL [PUBLISHED] — [Eccles et al., NeurIPS 2019, arXiv 1912.05676](https://arxiv.org/abs/1912.05676) (definitions taken from the [ar5iv HTML](https://ar5iv.labs.arxiv.org/html/1912.05676))
- Their motivation: if the no-communication task has a single deterministic optimal policy, messages from near-uniform message policies should be ignored by the listener. The listener bias is meant to break this — [Eccles et al., arXiv 1912.05676](https://arxiv.org/abs/1912.05676)
- Causal influence of communication (CIC) measures positive listening directly. Many common metrics measure only positive signalling and can be misleading (agents appear to communicate while messages have no effect) — [Lowe et al., AAMAS 2019, arXiv 1903.05168](https://arxiv.org/abs/1903.05168)

### Inferences
- **Contrastive retrieval relabel [EXTRAPOLATION]**. Train phi(g)^T psi(m) with InfoNCE on recent (g_stored, m_logged) pairs, using other goals in the batch as negatives. For relabeled goal z, pick argmax_m over a pool of recent logged messages. The optimal critic is proportional to log p(m|z)/p(m), so the argmax favours messages that are typical for z *and* atypical for other goals. With Gaussian noise and nearby goals, this pushes the selection away from neighbouring clusters, so it is biased relative to c(z). For relabeling, the bias may be benign or even helpful, since it gives more discriminable messages.
  - Cost: two small encoders plus a retrieval over the pool.
  - It is continuous-ready. Drift is handled by training on recent data only.
  - Its advantage over regression appears only when messages are high-dimensional or multimodal.
- **Contrastive auxiliary on the listener [EXTRAPOLATION]**. Add an InfoNCE head predicting g_stored from the listener's message embedding. This keeps the message features goal-informative even if HER teaches the policy head to ignore them. It adds a head, not a special decoder, so it is borderline on "architecture-blind". It does not stop the policy head from ignoring the message, because the RL loss still sees mismatched (z, m_old) pairs.
- **Positive-listening loss as a speaker-free complement [PUBLISHED method, new pairing]**. Eccles's L_pl directly penalizes message-ignoring and needs only the listener's network. It could be paired with any speaker-free relabel estimator above, but it is a regularizer and does not remove the wrong relabel targets.
- **Mask or zero the message on relabeled samples [EXTRAPOLATION]**. A cheap alternative that avoids a wrong (z, m_old) pair altogether: train on relabeled transitions with a null message. This removes the "ignore messages" pressure, but also gives no message-learning signal from relabeled data. It is a useful ablation baseline, not a competitor to CHR.

### Gaps
- No published method found that uses contrastive goal–message scores to relabel messages in replay.

## 5. What prior emergent-communication and opponent-modelling work already does

### Takeaway
The closest published relabeling method (Ahilan & Dayan's communication correction) requires the speaker's current policy and observations (CTDE). Listener-side models of other agents exist (MOA, DRON), but they predict noisy behaviour for influence rewards or Q-conditioning, not to relabel replay. Obverter and autoencoder grounding change how messages are *generated*, not how replay is corrected. ETHER uses emergent communication *as* the HER relabeler of goals, a different problem. I found no published speaker-free, continuous-ready estimator of a canonical message for replay relabeling.

### Cited findings
- A&D (communication correction): relabels with the speaker's current policy under CTDE. It includes an ordered relabelling for agents that both send and receive. Its stated future work covers recurrent policies and loopy communication graphs, not decentralized or speaker-free variants. It contrasts itself with HER/HRL goal relabeling as more general (any message) — [arXiv 2010.01192](https://arxiv.org/abs/2010.01192)
- Foerster et al. 2017: fingerprints and importance sampling for stale multi-agent replay — [arXiv 1702.08887](https://arxiv.org/abs/1702.08887)
- Eccles et al. 2019: listener-only positive-listening loss, no speaker access — [arXiv 1912.05676](https://arxiv.org/abs/1912.05676)
- Jaques et al. 2019: decentralized Model of Other Agents trained to predict other agents' actions — [arXiv 1810.08647](https://arxiv.org/abs/1810.08647)
- He et al. 2016 (DRON): opponent module inferring opponent strategy, adapts to non-stationary opponents — [arXiv 1609.05559](https://arxiv.org/abs/1609.05559)
- Obverter (Choi et al., ICLR 2018): an agent generates messages by searching for those that best match its own understanding, i.e. it uses its own listener to choose what to say — [arXiv 1804.02341](https://arxiv.org/abs/1804.02341)
- Lin et al. (NeurIPS 2021): grounding messages via autoencoding of observations is enough to produce a common language that listeners learn to respond to — [arXiv 2110.15349](https://arxiv.org/abs/2110.15349)
- ETHER: a speaker/listener referential game supplies HER's goal-relabelling and predicate functions (BabyAI PickupDist) — [arXiv 2307.15494](https://arxiv.org/abs/2307.15494)
- Lowe et al.: CIC as a positive-listening metric — [arXiv 1903.05168](https://arxiv.org/abs/1903.05168)

### Inferences
- Obverter is the "mirror image" of what is needed: it assumes the speaker can query a model of the listener. A listener-side analogue (query a learned model of the speaker) is exactly the regression/classifier estimator of Section 1. Obverter's assumption of a shared or own model makes it unsuitable as-is.
- MOA is the best precedent for claiming that "the listener learns a model of the speaker from its own observations" is standard practice in decentralized MARL. The novelty would be in (i) using the model's mode or median, not samples, and (ii) using it to relabel HER-relabeled messages. Per the user's memory rule, check further before claiming novelty.
- Autoencoder-grounded messages (Lin et al.) would make c(g) a smooth function of observations. If the speaker were such an autoencoder, regression would be easy. It is not a replay fix.

### Gaps
- DIAL/RIAL (Foerster et al. 2016, [arXiv 1605.06676](https://arxiv.org/abs/1605.06676)) not fetched this session. I believe RIAL disabled experience replay because of non-stationarity, but this is not verified here and should be checked before citing.
- Machine Theory of Mind (Rabinowitz et al. 2018) not checked.

## 6. Candidate summary table (all rows EXTRAPOLATION unless marked)

| Candidate | Speaker access? | Continuous-ready? | Drift handling | Compute | Main risks |
|---|---|---|---|---|---|
| CHR (reference) | Yes (policy query) | Yes | Exact, zero lag | 1 speaker forward per sample | Not speaker-free |
| A&D comm. correction [PUBLISHED] | Yes (policy + speaker obs, CTDE) | Yes (Gumbel / continuous) | Exact | Same | Samples include noise; not speaker-free |
| Recency-weighted counts / classifier argmax (discrete) | No | No (discrete only) | EW or window | Negligible / tiny MLP | Lag; rare goals stale; unstable argmax early → confidence gate |
| Mean regression f(g), MSE | No | Yes | Recent window, constant LR | Tiny MLP update per step | Biased under clipping, tanh squashing, or parameter noise; lag |
| Median regression f(g), L1 | No | Yes | Same | Same | Lag; slower convergence than MSE under clean Gaussian noise |
| MDN / mean-shift mode | No | Yes | Window | Moderate | Mode collapse, instability; unnecessary for unimodal noise |
| Fingerprint-conditioned f(g, tau) [extends PUBLISHED fingerprints] | No | Yes | Models drift explicitly | Tiny MLP | Extrapolation to "now" is fragile |
| Change detection (ADWIN/CUSUM) + reset [extends PUBLISHED] | No | Yes | Detects jumps | Negligible | Thresholds; poor for slow drift |
| Goal-labelled k-means / VQ snapping | No | Yes | EW k-means | Low | Clusters mix goals early; label impurity |
| Denoised borrowing (mean / median / medoid / vote over k recent) | No | Yes | Window = recent episodes | k gathers per sample | Rare goals → small k or stale; mean leaves the support if multimodal |
| Contrastive retrieval (InfoNCE score argmax) | No | Yes | Train on recent | Two encoders + retrieval | Picks most distinctive message, not noiseless; pool coverage |
| Positive-listening loss [PUBLISHED] | No | Yes | n/a | One extra no-message forward | Regularizer only; does not fix relabel mismatch |
| Null message on relabeled samples | No | Yes | n/a | None | Loses message signal from relabeled data (ablation) |

### Inferences
- Shortlist for testing:
  1. Median regression on recent episodes (continuous) together with an EW classifier argmax (discrete), behind a confidence gate. This is the simplest well-founded estimator.
  2. Denoised borrowing with k-aggregation (median or medoid, or vote). This is the minimal change to the already-tested borrowing variant and isolates whether noise was the problem.
  3. Fingerprint-conditioned regression as the drift-aware variant.
- Expected ordering, unverified: sampled-message baseline ≈ plain borrowing < denoised borrowing ≈ regression < CHR, with the gap to CHR shrinking as the speaker stabilizes.

### Gaps
- None of these speaker-free estimators has published empirical results in this setting. All performance expectations are hypotheses.

## 7. (Added scope) Listener-side goal or intent prediction auxiliary losses and related aux-task tricks

### Takeaway
Predicting another agent's goal as an auxiliary task is published: Mordatch & Abbeel (2017) add an auxiliary goal-prediction reward in which agents predict other agents' goals, and report that it helps avoid local minima, with no ablation numbers. Predicting the instruction from observation is also published for language-grounded agents: Hermann et al. 2017 use "language prediction", and instruction-prediction auxiliaries are used in imitation learning. So a listener head that predicts the stored goal from the received message is an application of known aux-task practice, not a new idea in itself. What may be new is the specific diagnosis and use: it counteracts HER-induced message-ignoring without touching replayed messages. The teammate's 12.5% to 64% result needs that framing. Privileged-information status: the stored goal label is the same quantity HER already uses to compute the original (non-relabeled) reward. It is training-time-only information of the kind CTDE allows, and the listener does not need it at execution. It is "privileged" relative to a fully decentralized learner that never sees the speaker's goal. It is not privileged with respect to the speaker's *policy*, which CHR and A&D need.

### Cited findings
- **Mordatch & Abbeel, "Emergence of Grounded Compositional Language in Multi-Agent Populations" (AAAI 2018) [PUBLISHED, closest precedent]**: "we found it helpful to include auxiliary goal prediction tasks". Each agent's communication module predicts other agents' goals, and the prediction "is only used for the purposes of auxiliary prediction task". "At the end of the episode, we add a reward for predicting other agent's goals." It is motivated as helping policy training avoid local minima in more complex environments. No quantitative ablation is reported — [arXiv 1703.04908](https://arxiv.org/abs/1703.04908) (details from [ar5iv](https://ar5iv.arxiv.org/html/1703.04908))
- **Hermann et al., "Grounded Language Learning in a Simulated 3D World" [PUBLISHED]**: the auxiliary tasks are temporal autoencoding, language prediction, reward prediction, and value replay. Language prediction is "a word prediction objective" that estimates instruction words from the visual observation (NLL loss). The fastest learning came from tAE + LP (plus VR and RP). An RL-only agent showed no learning even after millions of episodes. LP's effect alone is not isolated — [arXiv 1706.06551](https://arxiv.org/abs/1706.06551)
- **Hill et al., "Understanding Early Word Learning in Situated Artificial Agents"** proposes an auxiliary objective to speed up word learning in a 3D world (from the abstract; not fetched in detail) — [arXiv 1710.09867](https://arxiv.org/abs/1710.09867)
- **Hejna et al., "Improving Long-Horizon Imitation through Instruction Prediction"**: an auxiliary instruction-prediction loss for transformer policies (from the search snippet) — [arXiv 2306.12554](https://arxiv.org/abs/2306.12554)
- **Goal or target-location prediction aux losses in instruction following** (from search snippets, not fetched): Blukis et al. train auxiliary grounding and goal-map objectives with BCE over positions — [arXiv 1806.00047](https://arxiv.org/abs/1806.00047). Blukis et al. 2018 factor the model into visual goal prediction plus action generation — [arXiv 1809.00786](https://arxiv.org/abs/1809.00786). An embodied instruction-following agent predicts its relative position to the target at each step — [arXiv 2101.03431](https://arxiv.org/abs/2101.03431).
- **Raileanu et al., Self Other-Modeling (SOM), ICML 2018 [PUBLISHED, related]**: the agent uses its own policy network to model the other agent and infers the other agent's hidden goal online, by optimizing the goal estimate to explain observed actions. It then acts on that estimate. This is goal inference from behaviour rather than from messages, and needs no goal labels for the other agent at inference — [arXiv 1802.09640](https://arxiv.org/abs/1802.09640)
- **UNREAL (Jaderberg et al.) [PUBLISHED]**: an A3C agent with auxiliary pseudo-reward tasks (pixel control, reward prediction, value-function replay) sharing a representation, with replay used for the aux tasks. It reports 87% vs 54% (A3C) human-normalised on Labyrinth and roughly 10x faster learning (numbers via alphaxiv summary) — [arXiv 1611.05397](https://arxiv.org/abs/1611.05397)
- **Mirowski et al., "Learning to Navigate in Complex Environments" [PUBLISHED]**: goal-driven RL jointly learned with auxiliary depth prediction and loop-closure classification, to "bootstrap the RL procedure" with denser signals — [arXiv 1611.03673](https://arxiv.org/abs/1611.03673)
- **SAC-X (Riedmiller et al.) [PUBLISHED, the "aux heads on other rewards from shared replay" pattern]**: a set of auxiliary policies or intentions, each with its own sparse auxiliary reward, learned simultaneously off-policy from shared experience, with a learned scheduler. Auxiliary rewards are defined at the raw-sensor level — [arXiv 1802.10567](https://arxiv.org/abs/1802.10567)
- **CoDA (Pitis, Creager, Garg; NeurIPS 2020) [PUBLISHED]**: counterfactual data augmentation that swaps factorized subspaces of two observed transitions when they share the same local factorization (local causal independence). It only modifies training data, so it is "compatible with any agent architecture". It improves batch-constrained and goal-conditioned RL. MoCoDA extends it with a learned locally factored model — [arXiv 2007.02863](https://arxiv.org/abs/2007.02863); [MoCoDA arXiv 2210.11287](https://arxiv.org/abs/2210.11287)
- **Cowen-Rivers & Naradowsky, "Emergent Communication with World Models"**: proposes model-based positive-signalling and positive-listening losses, where the listener's world model uses the message. Loss details not verified — [arXiv 2002.09604](https://arxiv.org/abs/2002.09604)
- Eccles et al. positive listening (Section 4) is the other listener-side aux loss in emergent communication — [arXiv 1912.05676](https://arxiv.org/abs/1912.05676)

### Inferences
- **Why a stored-goal prediction head would fix HER's message-ignoring without relabeling messages [EXTRAPOLATION, mechanism hypothesis]**. Every buffer sample (m_logged, g_stored) is a *correctly matched* pair, because the speaker produced m for g_stored. A head on the listener's shared trunk trained with CE or MSE to predict g_stored from m (plus observations) gets a clean supervised signal. That signal forces the trunk to keep goal-informative message features, while the RL head sees mismatched (z, m_old) pairs from HER. It is the supervised analogue of Mordatch & Abbeel's goal-prediction reward and of Hermann's language prediction.
  - Critical implementation detail: the label must be g_stored, never the relabeled z. Supervising with z would teach the trunk the same mismatch.
  - The aux head also does not stop the RL head from learning to down-weight the message on relabeled samples. The aux and RL gradients compete in the trunk, and the weighting of the aux loss is a key hyperparameter.
- **It is architecture-light, but not strictly "no special decoder"**. It adds a small output head on the shared trunk and is discarded at execution. This is the standard aux-task pattern (UNREAL, Mirowski), and the main policy architecture is unchanged.
  - Speaker access: none.
  - Continuous-ready: yes, for continuous messages and goals (use an MSE or NLL head).
  - Drift: partly self-correcting. The labels are always correct pairs, but old pairs reflect an old speaker code. Training the aux head on recent data (Section 2) aligns the trunk with the current code.
  - Cost: one small head plus one loss per update.
- **Relation to CHR**. CHR fixes the *targets* (makes (z, m) consistent). The aux loss regularizes the *representation*, so the two are complementary and can be stacked. An ablation of CHR + aux vs aux alone vs CHR alone would separate the effects. The teammate's result (HER 12.5% to 64% at K=8 with aux only) should be compared against CHR's number under the same seeds and K before claiming either dominates.
- **Privileged-information classification [EXTRAPOLATION / judgement]**.
  1. The listener uses the speaker's goal only at training time, through its own buffer. The standard (non-relabeled) reward r(outcome, g_stored), which any HER listener already computes, needs the same g. So the aux loss adds no information beyond what the listener's training pipeline already has in the user's setup.
  2. It is centralized-training information (the speaker's private observation). This is fine under CTDE, but not available to a fully decentralized learner that only receives a team reward.
  3. It is strictly less privileged than CHR or A&D, which need the speaker's *policy* or code.

  Per the user's "realistic methods only" rule, the aux loss qualifies as a realistic competitor. It is not a privileged reference, as long as the paper states that the goal label is assumed available at training time (as HER already requires).
- **"Aux navigation head trained with HER while the main head uses true reward" [EXTRAPOLATION of SAC-X / UNREAL pattern]**. A shared trunk with two heads: the main head is trained only on un-relabeled (g_stored, true reward) samples, where messages are matched, and an auxiliary goal-conditioned head is trained on HER-relabeled samples to get dense navigation features. The main head never sees mismatched (z, m_old) pairs, so it has no incentive to ignore messages. The aux head can ignore messages harmlessly. This directly separates "HER helps navigation" from "HER hurts listening". The risk is that the trunk still learns message-invariant features from the aux head's gradients. Stopping the aux-head gradient through the message pathway, or adding the stored-goal prediction head, would counter this. SAC-X is the closest published precedent for multiple heads on different rewards from shared off-policy replay.
- **CoDA-style counterfactual swaps [EXTRAPOLATION]**. CoDA swaps locally independent subspaces between transitions. The (goal, message) pair is *not* independent: the message is caused by the goal, so a valid CoDA-style swap must move goal and message *together*, never separately.
  - Swapping (g, m) together from another episode with g = z is exactly the "borrowing" variant (Section 3), which reintroduces speaker noise unless aggregated.
  - HER itself can be read as a CoDA-invalid swap: it changes the goal while keeping its causally dependent message. This is a crisp way to explain the failure in the paper.
  - Object-position swaps in the environment state (CoDA's original use) would augment navigation data without touching messages. They are orthogonal to the message problem.

### Gaps
- No published paper found that uses a stored-goal prediction head specifically to counteract HER relabeling in emergent communication. Mordatch & Abbeel used goal prediction for optimization (local minima), not for replay relabeling, and with no ablation. Search was limited (about 5 queries for this scope). A deeper search (e.g. "auxiliary intention prediction MARL communication", Kajic et al., Lazaridou surveys) is recommended before any novelty claim.
- Exact loss forms in Cowen-Rivers & Naradowsky, Hill et al., Hejna et al., and the instruction-following goal-prediction papers were not verified from full text.
- UNREAL's numeric results come from a secondary summary, not the PDF.
