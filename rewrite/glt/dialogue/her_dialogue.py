"""Multi-turn speaker-listener dialogue on JaxMARL's MPE physics: which turns must hindsight replay regenerate?

Task. JaxMARL's speaker-listener with K landmarks (as her_slk.py). Before the listener moves, the agents exchange R
rounds. In round r the goal-blind listener sends a word l_r in {0..K-1} (a landmark index: "is it landmark l_r?"),
then the speaker, who sees the goal and the dialogue so far, replies s_r in {0..VS-1}. VS < K, so the goal cannot be
named in one word; the dialogue is shown to the listener for the whole episode.

Listener word policies (--lwords):
  list         non-adaptive: l_r = the listener's (r+1)-th nearest landmark          (depends on its observation only)
  ask          adaptive: like list until the speaker replies 1, then repeat the landmark that got the 1
               (l_r depends on earlier speaker turns: the listener RESPONDS to the speaker)
  learned      a learned word Q-head over (observation, dialogue so far)               (may become responsive)
  learned_obs  a learned word Q-head over (observation, own earlier words) only        (non-responsive by construction)
For a truthful speaker list and ask carry the same information about the goal; only responsiveness differs.

Relabeling rules for the listener's movement samples (relabel to z with prob --ratio, on target):
  none         no relabeling
  naive        relabel the goal, keep every stored turn                                    (standard HER)
  tchr_s       relabel, regenerate the speaker's turns under z, keep the stored listener turns   (TCHR-speaker)
  tchr_full    relabel, regenerate the whole dialogue: current listener and current speaker (under z) alternate
  mask         relabeled samples carry no dialogue

Listener view (--lview): all (movement sees the whole dialogue) or own (only its own words).

Speaker: per-turn Q-learning over the dialogue with hindsight over all goals (valid because the listener is
goal-blind: given the dialogue so far, its next word and its movement do not depend on the goal), plus positive
signalling at the sampled history. Listener: Q-learner (MLP or the attention listener of her_slk.py with a query
computed from the dialogue).

Logged per window (plug-in MI, bits, from the minibatch samples): I(G;S) original goal vs stored speaker turns,
I(K;S) reward goal vs the speaker turns the listener trains on, I(G;L_R)/I(K;L_R) the same for the listener's last
word, and the fraction of relabeled samples whose listener turns are not what the (greedy) listener would say after
the speaker turns it is trained with (dialogue inconsistency).
"""
import argparse, json, time
import jax, jax.numpy as jnp
import optax, flax.linen as nn
from jaxmarl.environments.mpe.simple import SimpleMPE
from jaxmarl.environments.mpe.simple_speaker_listener import SimpleSpeakerListenerMPE, AGENT_NAMES
from jaxmarl.environments.mpe.default_params import ADVERSARY_COLOUR, AGENT_COLOUR
from jaxmarl.environments.spaces import Box, Discrete

p = argparse.ArgumentParser()
p.add_argument("--k", type=int, default=3)
p.add_argument("--rounds", type=int, default=3)
p.add_argument("--vs", type=int, default=2, help="speaker vocabulary")
p.add_argument("--lwords", default="ask", choices=["list", "ask", "learned", "learned_obs"])
p.add_argument("--seeds", type=int, default=8)
p.add_argument("--timesteps", type=float, default=1e7)
p.add_argument("--radius", type=float, default=0.1)
p.add_argument("--ratio", type=float, default=0.8)
p.add_argument("--ps", type=float, default=0.1)
p.add_argument("--layers", type=int, default=4)
p.add_argument("--hidden", type=int, default=64)
p.add_argument("--methods", default="none,naive,tchr_s,tchr_full,mask")
p.add_argument("--oracle", type=float, default=-1.0,
               help="if >= 0: fixed speaker that answers 1 iff the listener's word is the goal, with prob q "
                    "(uniform reply otherwise)")
p.add_argument("--listener", default="attn", choices=["mlp", "attn"])
p.add_argument("--lview", default="all", choices=["all", "own"],
               help="own: the listener's movement sees only its own words, so the goal reaches its moves only through "
                    "how its words respond to the speaker (a listener that commits out loud)")
p.add_argument("--gamma", type=float, default=0.9)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--ne", type=int, default=20)
p.add_argument("--out", default="results/dialogue/dlg.json")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--supervise", type=float, default=0.0,
               help="weight of two auxiliary listener heads trained from the logged observation and dialogue: "
                    "cross-entropy on the original goal and squared error on the displacement to its landmark")
p.add_argument("--navigator", type=float, default=0.0,
               help="share of training episodes in which a scripted navigator steers the listener to a uniformly "
                    "random landmark (exploration; the landmark is unrelated to the goal)")
p.add_argument("--huber", action="store_true",
               help="listener TD: Huber loss on targets clipped to [0, 10] instead of squared error")
p.add_argument("--all_goals", type=float, default=0.0,
               help="weight of the TD loss of the recorded move under the greedily regenerated dialogue of every goal")
p.add_argument("--shared_key", action="store_true",
               help="regenerate with the same random key under tchr_s and tchr_full (then the two rules give "
                    "bitwise-identical runs for a non-responsive listener; the saved results use separate keys)")
a = p.parse_args()
K, R, VS, VL = a.k, a.rounds, a.vs, a.k


class SpeakerListenerK(SimpleSpeakerListenerMPE):
    def __init__(self, k):
        n = 2 + k
        SimpleMPE.__init__(
            self, num_agents=2, agents=AGENT_NAMES, num_landmarks=k,
            landmarks=[f"landmark {i}" for i in range(k)], action_type="Discrete",
            action_spaces={"speaker_0": Discrete(k), "listener_0": Discrete(5)},
            observation_spaces={"speaker_0": Box(-jnp.inf, jnp.inf, (k,)),
                                "listener_0": Box(-jnp.inf, jnp.inf, (2 + 3 * k,))},
            dim_c=k, colour=[ADVERSARY_COLOUR, AGENT_COLOUR] + [(38, 38, 166)] * k,
            rad=jnp.concatenate([jnp.full(2, 0.075), jnp.full(k, 0.04)]),
            moveable=jnp.concatenate([jnp.array([False, True]), jnp.full(k, False)]),
            silent=jnp.array([0, 1]), collide=jnp.full(n, False))


env = SpeakerListenerK(K)
T = env.max_steps
NE, B, GAMMA, LR = a.ne, a.batch, a.gamma, 0.005
NU = int(a.timesteps // (NE * T))
BUF_EP = int(1e5 // T)
LEARN_START, TARGET_EVERY = 10000, 200
DE = R * (VL + VS)                      # dialogue encoding
NSI = VS ** R                           # number of speaker-turn sequences
CODE = {"none": 0, "naive": 1, "tchr_s": 2, "tchr_full": 3, "mask": 5}
NEVAL = 20
LEARNED = a.lwords.startswith("learned")


class MLP(nn.Module):
    out: int
    hidden: int
    layers: int

    @nn.compact
    def __call__(self, x):
        for _ in range(1, self.layers - 1):
            x = nn.relu(nn.Dense(self.hidden)(x))
        return nn.Dense(self.out)(x)


class AttnListener(nn.Module):
    """Query from the dialogue, keys from (relative position, landmark id), values from relative position."""
    hidden: int
    auxiliary: bool

    @nn.compact
    def __call__(self, x):
        h = self.hidden
        vel = x[..., :2]
        rel = x[..., 2:2 + 2 * K].reshape(x.shape[:-1] + (K, 2))
        dl = x[..., 2 + 2 * K:]
        ids = jnp.broadcast_to(jnp.eye(K), x.shape[:-1] + (K, K))
        q = nn.Dense(h)(nn.relu(nn.Dense(h)(dl)))
        kf = nn.Dense(h)(nn.relu(nn.Dense(h)(jnp.concatenate([rel, ids], -1))))
        vf = nn.Dense(h)(nn.relu(nn.Dense(h)(rel)))
        att = jax.nn.softmax(jnp.einsum("...h,...kh->...k", q, kf) / jnp.sqrt(h), -1)
        pooled = jnp.einsum("...k,...kh->...h", att, vf)
        prel = jnp.einsum("...k,...kd->...d", att, rel)
        z = jnp.concatenate([vel, prel, pooled], -1)
        features = nn.relu(nn.Dense(h)(nn.relu(nn.Dense(h)(z))))
        move_values = nn.Dense(5)(features)
        if not self.auxiliary:
            return move_values
        return jnp.concatenate([move_values, nn.Dense(K + 2, name="goal_prediction")(features)], -1)


net_s = MLP(VS, a.hidden, a.layers)                                   # speaker turns
net_w = MLP(VL, a.hidden, a.layers)                                   # listener words (learned modes)
assert a.supervise == 0 or a.listener == "attn"
net_l = AttnListener(a.hidden, a.supervise > 0) if a.listener == "attn" else MLP(5, a.hidden, a.layers)   # listener movement
SO, WO, LO = K + R + DE, 2 + 2 * K + R + DE, 2 + 2 * K + DE


def colour(goal):
    return jnp.full((K,), 0.15).at[goal].set(0.65)


def enc(l, s, nl, ns):
    """One-hot encoding of a dialogue with the first nl listener turns and ns speaker turns present."""
    lo = jax.nn.one_hot(l, VL) * (jnp.arange(R) < nl)[:, None]
    so = jax.nn.one_hot(s, VS) * (jnp.arange(R) < ns)[:, None]
    return jnp.concatenate([lo, so], -1).ravel()


def speaker_obs(goal, l, s, r):            # speaker replies in round r: it has heard l_0..l_r and said s_0..s_{r-1}
    return jnp.concatenate([colour(goal), jax.nn.one_hot(r, R), enc(l, s, r + 1, r)])


def rel_of(pos):
    return (pos[2:] - pos[1]).ravel()


def word_obs(pos0, vel0, l, s, r):          # listener's word in round r
    ns = r if a.lwords == "learned" else 0  # learned_obs: does not see the speaker's turns
    return jnp.concatenate([vel0, rel_of(pos0), jax.nn.one_hot(r, R), enc(l, s, r, ns)])


VIEW = jnp.concatenate([jnp.ones((R, VL)), jnp.full((R, VS), 1.0 if a.lview == "all" else 0.0)], -1).ravel()


def listener_obs(pos, vel, de):
    return jnp.concatenate([vel, rel_of(pos), de * VIEW])


def nearest_order(pos0):
    return jnp.argsort(jnp.sum((pos0[2:] - pos0[1]) ** 2, -1))


def mutual_info(counts):
    pj = counts / jnp.maximum(counts.sum(), 1.0)
    px, py = pj.sum(1, keepdims=True), pj.sum(0, keepdims=True)
    return jnp.sum(jnp.where(pj > 0, pj * (jnp.log2(pj + 1e-12) - jnp.log2(px * py + 1e-12)), 0.0))


def sidx(s):
    return jnp.sum(s * VS ** jnp.arange(R), -1)


def egreedy(rng, greedy, n_act, eps):
    r1, r2 = jax.random.split(rng)
    return jnp.where(jax.random.uniform(r1, greedy.shape) < eps, jax.random.randint(r2, greedy.shape, 0, n_act), greedy)


def listener_word(params, pos0, vel0, l, s, r, rng, eps):
    """Listener's word in round r (python int or traced) for a batch."""
    if LEARNED:
        q = net_w.apply(params["w"], jax.vmap(word_obs, (0, 0, 0, 0, None))(pos0, vel0, l, s, r))
        return egreedy(rng, jnp.argmax(q, -1), VL, eps)
    order = jax.vmap(nearest_order)(pos0)                              # n x K
    nxt = order[:, jnp.minimum(r, K - 1)]
    if a.lwords == "list":
        return nxt
    yes = (s == 1) & (jnp.arange(R) < r)[None]                         # ask: repeat the first confirmed landmark
    first = jnp.argmax(yes, -1)
    return jnp.where(yes.any(-1), l[jnp.arange(l.shape[0]), first], nxt)


def speaker_word(params, goal, l, s, r, rng, eps):
    if a.oracle >= 0:
        r1, r2 = jax.random.split(rng)
        truth = (l[:, r] == goal).astype(jnp.int32)
        return jnp.where(jax.random.uniform(r1, truth.shape) < a.oracle, truth, jax.random.randint(r2, truth.shape, 0, VS))
    q = net_s.apply(params["s"], jax.vmap(speaker_obs, (0, 0, 0, None))(goal, l, s, r))
    return egreedy(rng, jnp.argmax(q, -1), VS, eps)


def run_dialogue(params, goals, pos0, vel0, rng, eps, l_store=None):
    """goals: n x R, the goal the speaker answers for in each round. l_store: keep these listener turns."""
    n = pos0.shape[0]
    l = jnp.zeros((n, R), jnp.int32)
    s = jnp.zeros((n, R), jnp.int32)
    for r in range(R):
        rng, k1, k2 = jax.random.split(rng, 3)
        lw = listener_word(params, pos0, vel0, l, s, r, k1, eps) if l_store is None else l_store[:, r]
        l = l.at[:, r].set(lw)
        s = s.at[:, r].set(speaker_word(params, goals[:, r], l, s, r, k2, eps))
    return l, s


def inconsistent(params, pos0, vel0, l, s):
    """Whether some listener turn differs from what the greedy listener would say after these speaker turns."""
    bad = jnp.zeros(l.shape[0], bool)
    for r in range(R):
        bad = bad | (listener_word(params, pos0, vel0, l, s, r, jax.random.PRNGKey(0), 0.0) != l[:, r])
    return bad


def make_train(code):
    def train(rng):
        rng, r0, r1, r2 = jax.random.split(rng, 4)
        params = dict(s=net_s.init(r0, jnp.zeros((1, SO))), w=net_w.init(r1, jnp.zeros((1, WO))),
                      l=net_l.init(r2, jnp.zeros((1, LO))))
        tx = optax.chain(optax.clip_by_global_norm(25.0), optax.radam(optax.linear_schedule(LR, 1e-10, NU)))
        opt = tx.init(params)
        buf = dict(pos=jnp.zeros((BUF_EP, T + 1, 2 + K, 2)), vel=jnp.zeros((BUF_EP, T + 1, 2)),
                   mv=jnp.zeros((BUF_EP, T), jnp.int32), goal=jnp.zeros((BUF_EP,), jnp.int32),
                   dl=jnp.zeros((BUF_EP, R), jnp.int32), ds=jnp.zeros((BUF_EP, R), jnp.int32))
        eps_sched = optax.linear_schedule(1.0, 0.05, 0.1 * NU)

        def rollout(params, rng, eps, n, greedy=False, shuffle=False, alt=None, mode="cf"):
            """alt: counterfactual goal. mode cf: the speaker answers for alt in every round and the listener moves on
            that dialogue; mid: the speaker answers for g in round 0 and for alt afterwards; swap: true dialogue until
            T/2, then the cf dialogue."""
            rng, rr, rd = jax.random.split(rng, 3)
            _, st = jax.vmap(env.reset)(jax.random.split(rr, n))
            pos0, vel0 = st.p_pos, st.p_vel[:, 1]
            e = 0.0 if greedy else eps
            l, s = run_dialogue(params, jnp.repeat(st.goal[:, None], R, 1), pos0, vel0, rd, e)
            de = jax.vmap(enc, (0, 0, None, None))(l, s, R, R)
            if shuffle:
                de = jnp.roll(de, 1, 0)
            de_alt, swap_at = de, T
            if alt is not None:
                ga = jnp.repeat(alt[:, None], R, 1)
                if mode == "mid":
                    ga = ga.at[:, 0].set(st.goal)
                la, sa = run_dialogue(params, ga, pos0, vel0, rd, 0.0)
                de_alt = jax.vmap(enc, (0, 0, None, None))(la, sa, R, R)
                swap_at = T // 2 if mode == "swap" else 0

            steered = jax.random.bernoulli(jax.random.fold_in(rd, 651), a.navigator, (n,))
            steered_landmark = jax.random.randint(jax.random.fold_in(rd, 652), (n,), 0, K)

            def step(carry, tt):
                st, rng = carry
                rng, ra, rs = jax.random.split(rng, 3)
                d = jnp.where(tt >= swap_at, de_alt, de)
                o = jax.vmap(listener_obs)(st.p_pos, st.p_vel[:, 1], d)
                mv = jnp.argmax(net_l.apply(params["l"], o)[:, :5], -1)
                if not greedy:
                    mv = egreedy(ra, mv, 5, eps)
                    if a.navigator > 0:
                        delta = st.p_pos[jnp.arange(n), 2 + steered_landmark] - st.p_pos[:, 1] - 0.3 * st.p_vel[:, 1]
                        axis = jnp.argmax(jnp.abs(delta), axis=1)
                        scripted = 1 + 2 * axis + (delta[jnp.arange(n), axis] >= 0).astype(jnp.int32)
                        mv = jnp.where(steered, scripted, mv)
                _, st2, _, _, _ = jax.vmap(env.step_env)(jax.random.split(rs, n), st,
                                                         {"speaker_0": jnp.zeros(n, jnp.int32), "listener_0": mv})
                return (st2, rng), ((st.p_pos, st.p_vel[:, 1], mv), (st2.p_pos, st2.p_vel[:, 1]))

            (_, rng), (rec, nxt) = jax.lax.scan(step, (st, rng), jnp.arange(T))
            cat = lambda x, y: jnp.concatenate([x, y[-1:]], 0).swapaxes(0, 1)
            return dict(pos=cat(rec[0], nxt[0]), vel=cat(rec[1], nxt[1]), mv=rec[2].swapaxes(0, 1),
                        goal=st.goal, dl=l, ds=s), rng

        def evaluate1(params, rng, shuffle):
            ep, _ = rollout(params, rng, 0.0, 512, True, shuffle)
            r = jax.vmap(lambda P, g: jax.vmap(lambda x: -jnp.sum((x[1] - x[2 + g]) ** 2))(P[1:]))(ep["pos"], ep["goal"])
            d = jnp.linalg.norm(ep["pos"][:, -1, 1] - ep["pos"][jnp.arange(512), -1, 2 + ep["goal"]], axis=-1)
            return jnp.stack([2 * r.sum(1).mean(), (d < a.radius).mean()])

        def evaluate(params, rng):
            return jnp.concatenate([evaluate1(params, rng, False), evaluate1(params, rng, True)])

        def intervene(params, rng, mode):
            n = 512
            r1, r2 = jax.random.split(rng)
            _, st = jax.vmap(env.reset)(jax.random.split(jax.random.split(r1, 3)[1], n))   # same reset as rollout
            alt = (st.goal + jax.random.randint(r2, (n,), 1, K)) % K
            ep, _ = rollout(params, r1, 0.0, n, True, False, alt, mode)
            fin = ep["pos"][:, -1]
            near = lambda g: (jnp.linalg.norm(fin[:, 1] - fin[jnp.arange(n), 2 + g], axis=-1) < a.radius).mean()
            return jnp.stack([near(alt), near(ep["goal"])])

        def responsiveness(params, rng):
            """Fraction of greedy dialogues whose second listener word changes when the first speaker turn changes."""
            if R < 2:
                return jnp.zeros(1)
            n = 512
            r1, r2, r3 = jax.random.split(rng, 3)
            _, st = jax.vmap(env.reset)(jax.random.split(r1, n))
            pos0, vel0 = st.p_pos, st.p_vel[:, 1]
            l, s = run_dialogue(params, jnp.repeat(st.goal[:, None], R, 1), pos0, vel0, r2, 0.0)
            s2 = s.at[:, 0].set((s[:, 0] + jax.random.randint(r3, (n,), 1, VS)) % VS)
            l1 = listener_word(params, pos0, vel0, l, s, 1, r3, 0.0)
            l1b = listener_word(params, pos0, vel0, l, s2, 1, r3, 0.0)
            return (l1 != l1b).mean()[None]

        def endings(params, rng):
            """Fractions of greedy episodes ending at the goal, at another landmark and at no landmark, and the bits
            the speaker's turns carry about the goal in those episodes."""
            ep, _ = rollout(params, rng, 0.0, 2048, True)
            final = ep["pos"][:, -1]
            distances = jnp.linalg.norm(final[:, 2:] - final[:, 1:2], axis=-1)
            arrived = distances.min(-1) < a.radius
            at_goal = arrived & (distances.argmin(-1) == ep["goal"])
            counts = jnp.zeros((K, NSI)).at[ep["goal"], sidx(ep["ds"])].add(1.0)
            return jnp.stack([at_goal.mean(), (arrived & ~at_goal).mean(), (~arrived).mean(), mutual_info(counts)])

        def evaluate_final(params, rng):
            r1, r2, r3, r4, r5 = jax.random.split(rng, 5)
            return jnp.concatenate([evaluate(params, r1), intervene(params, r2, "cf"), intervene(params, r3, "mid"),
                                    intervene(params, r4, "swap"), responsiveness(params, r5),
                                    endings(params, jax.random.fold_in(rng, 7))])

        def update(carry, it):
            params, tparams, opt, buf, rng, cnt = carry
            eps = eps_sched(it)
            ep, rng = rollout(params, rng, eps, NE)
            idx = (it * NE + jnp.arange(NE)) % BUF_EP
            buf = jax.tree.map(lambda b_, e: b_.at[idx].set(e), buf, ep)
            filled = jnp.minimum((it + 1) * NE, BUF_EP)
            rng, r1, r2, r4, r5, r6, r7, r8, r9 = jax.random.split(rng, 9)
            ei = jax.random.randint(r1, (B,), 0, filled)
            t = jax.random.randint(r2, (B,), 0, T)
            ar = jnp.arange(B)
            pos, vel = buf["pos"][ei], buf["vel"][ei]
            g0, l0, s0, mv = buf["goal"][ei], buf["dl"][ei], buf["ds"][ei], buf["mv"][ei, t]
            pos0, vel0 = pos[:, 0], vel[:, 0]
            # on-target hindsight goal: first landmark reached after t
            dd = jnp.sum((pos[:, :, 2:] - pos[:, :, 1:2]) ** 2, -1)
            near = (dd < a.radius ** 2) & (jnp.arange(T + 1)[None, :, None] > t[:, None, None])
            anyk = near.any(-1)
            ach = jnp.argmax(near[ar, jnp.argmax(anyk, 1)], -1)
            avail = anyk.any(1)
            rel = (jax.random.uniform(r4, (B,)) < a.ratio) & avail & (code != 0)
            goal = jnp.where(rel, ach, g0)
            gr = jnp.repeat(goal[:, None], R, 1)
            l2, s2 = run_dialogue(params, gr, pos0, vel0, r5, eps, l_store=l0)     # TCHR-speaker
            l3, s3 = run_dialogue(params, gr, pos0, vel0, r5 if a.shared_key else r6, eps)   # full consistent replay
            L = jnp.where((rel & (code == 2))[:, None], l2, jnp.where((rel & (code == 3))[:, None], l3, l0))
            S = jnp.where((rel & (code == 2))[:, None], s2, jnp.where((rel & (code == 3))[:, None], s3, s0))
            de = jax.vmap(enc, (0, 0, None, None))(L, S, R, R)
            de = jnp.where((rel & (code == 5))[:, None], 0.0, de)
            o0 = jax.vmap(listener_obs)(pos[ar, t], vel[ar, t], de)
            o1 = jax.vmap(listener_obs)(pos[ar, t + 1], vel[ar, t + 1], de)
            rwd = (jnp.sum((pos[ar, t + 1, 1] - pos[ar, t + 1, 2 + goal]) ** 2, -1) < a.radius ** 2).astype(jnp.float32)
            done = (t + 1 == T).astype(jnp.float32)
            y = rwd + (1 - done) * GAMMA * net_l.apply(tparams["l"], o1)[:, :5].max(-1)
            if a.huber:
                y = jnp.clip(y, 0.0, 10.0)

            def td_error(value, target):
                gap = jnp.abs(value - target)
                small = jnp.minimum(gap, 1.0)
                return 2 * small * (gap - small / 2) if a.huber else gap ** 2

            def goal_view(index):
                """Observations and TD target of the sampled transition under the greedy dialogue of goal index."""
                listener_turns, speaker_turns = run_dialogue(params, jnp.full((B, R), index), pos0, vel0, r6, 0.0)
                dialogue = jax.vmap(enc, (0, 0, None, None))(listener_turns, speaker_turns, R, R)
                reached = (jnp.sum((pos[ar, t + 1, 1] - pos[ar, t + 1, 2 + index]) ** 2, -1) < a.radius ** 2)
                after = jax.vmap(listener_obs)(pos[ar, t + 1], vel[ar, t + 1], dialogue)
                target = reached + (1 - done) * GAMMA * net_l.apply(tparams["l"], after)[:, :5].max(-1)
                return jax.vmap(listener_obs)(pos[ar, t], vel[ar, t], dialogue), jnp.clip(target, 0.0, 10.0) if a.huber else target

            if a.all_goals > 0:
                goal_observations, goal_targets = jax.vmap(goal_view)(jnp.arange(K))      # K x B x LO, K x B
            logged_obs = jax.vmap(listener_obs)(pos[ar, t], vel[ar, t], jax.vmap(enc, (0, 0, None, None))(l0, s0, R, R))
            goal_displacement = pos[ar, t, 2 + g0] - pos[ar, t, 1]
            # speaker: per-turn Q-learning over the stored dialogue, hindsight over all goals kk
            kk = jax.random.randint(r7, (B,), 0, K)
            rs = jax.random.randint(r8, (B,), 0, R)
            so = jax.vmap(speaker_obs)(kk, l0, s0, rs)
            so_n = jax.vmap(speaker_obs)(kk, l0, s0, jnp.minimum(rs + 1, R - 1))
            reach = (jnp.sum((pos[:, 1:, 1] - pos[ar, 1:, 2 + kk]) ** 2, -1) < a.radius ** 2).any(-1).astype(jnp.float32)
            ys = jnp.where(rs == R - 1, reach, net_s.apply(tparams["s"], so_n).max(-1))
            sall = jax.vmap(lambda k_: jax.vmap(speaker_obs)(jnp.full(B, k_), l0, s0, rs))(jnp.arange(K))  # K x B x SO
            # listener words (learned modes): Q-learning over rounds, bootstrapping into the movement Q at t=0
            rw = jax.random.randint(r9, (B,), 0, R)
            wo = jax.vmap(word_obs)(pos0, vel0, l0, s0, rw)
            wo_n = jax.vmap(word_obs)(pos0, vel0, l0, s0, jnp.minimum(rw + 1, R - 1))
            de0 = jax.vmap(enc, (0, 0, None, None))(l0, s0, R, R)
            v_end = net_l.apply(tparams["l"], jax.vmap(listener_obs)(pos0, vel0, de0))[:, :5].max(-1)
            yw = jnp.where(rw == R - 1, v_end, net_w.apply(tparams["w"], wo_n).max(-1))

            def loss_fn(pp):
                ql = jnp.take_along_axis(net_l.apply(pp["l"], o0), mv[:, None], -1)[:, 0]
                qs = jnp.take_along_axis(net_s.apply(pp["s"], so), s0[ar, rs][:, None], -1)[:, 0]
                pi = jax.nn.softmax(net_s.apply(pp["s"], sall) / 0.1, -1)                 # K x B x VS
                H = lambda x: -jnp.sum(x * jnp.log(x + 1e-8), -1)
                psig = -(H(pi.mean(0)) - H(pi).mean(0)).mean()
                loss = jnp.mean(td_error(ql, y)) + jnp.mean((qs - ys) ** 2) + a.ps * psig
                if a.all_goals > 0:
                    goal_values = jnp.take_along_axis(net_l.apply(pp["l"], goal_observations), mv[None, :, None], -1)[..., 0]
                    loss = loss + a.all_goals * jnp.mean(td_error(goal_values, goal_targets))
                if a.supervise > 0:
                    predictions = net_l.apply(pp["l"], logged_obs)[:, 5:]
                    goal_error = optax.softmax_cross_entropy_with_integer_labels(predictions[:, :K], g0)
                    displacement_error = jnp.mean((predictions[:, K:] - goal_displacement) ** 2, -1)
                    loss = loss + a.supervise * jnp.mean(goal_error + displacement_error)
                if LEARNED:
                    qw = jnp.take_along_axis(net_w.apply(pp["w"], wo), l0[ar, rw][:, None], -1)[:, 0]
                    loss = loss + jnp.mean((qw - yw) ** 2)
                return loss

            learn = (it + 1) * NE * T > LEARN_START
            g = jax.grad(loss_fn)(params)
            upd, opt2 = tx.update(g, opt, params)
            params = jax.tree.map(lambda x, y_: jnp.where(learn, x, y_), optax.apply_updates(params, upd), params)
            opt = jax.tree.map(lambda x, y_: jnp.where(learn, x, y_), opt2, opt)
            tparams = jax.tree.map(lambda x, y_: jnp.where(it % TARGET_EVERY == 0, x, y_), params, tparams)
            # window statistics
            bad = inconsistent(params, pos0, vel0, L, S) & rel
            cnt = dict(GS=cnt["GS"].at[g0, sidx(s0)].add(1.0), KS=cnt["KS"].at[goal, sidx(S)].add(1.0),
                       GL=cnt["GL"].at[g0, l0[:, R - 1]].add(1.0), KL=cnt["KL"].at[goal, L[:, R - 1]].add(1.0),
                       inc=cnt["inc"] + jnp.stack([bad.sum(), rel.sum()]).astype(jnp.float32))
            is_eval = it % (NU // NEVAL) == (NU // NEVAL) - 1
            ev = jax.lax.cond(is_eval, lambda: evaluate(params, r9), lambda: jnp.zeros(4))
            mi = jnp.stack([mutual_info(cnt["GS"]), mutual_info(cnt["KS"]), mutual_info(cnt["GL"]),
                            mutual_info(cnt["KL"]), cnt["inc"][0] / jnp.maximum(cnt["inc"][1], 1.0)])
            mi = jnp.where(is_eval, mi, 0.0)
            cnt = jax.tree.map(lambda c: jnp.where(is_eval, 0.0, c), cnt)
            return (params, tparams, opt, buf, rng, cnt), (ev, mi)

        cnt = dict(GS=jnp.zeros((K, NSI)), KS=jnp.zeros((K, NSI)), GL=jnp.zeros((K, VL)), KL=jnp.zeros((K, VL)),
                   inc=jnp.zeros(2))
        (params, *_), (evs, mis) = jax.lax.scan(update, (params, params, opt, buf, rng, cnt), jnp.arange(NU))
        sel = jnp.arange(NU // NEVAL - 1, NU, NU // NEVAL)[:NEVAL]
        rng, re = jax.random.split(rng)
        return evs[sel], mis[sel], evaluate_final(params, re)

    return train


if __name__ == "__main__":
    t0 = time.time()
    res = {"args": vars(a), "methods": {}}
    for m in a.methods.split(","):
        rngs = jax.random.split(jax.random.PRNGKey(a.seed), a.seeds)
        curve, mi, final = jax.block_until_ready(jax.jit(jax.vmap(make_train(CODE[m])))(rngs))
        res["methods"][m] = dict(curve=curve.tolist(), mi=mi.tolist(), final=final.tolist(),
                                 cols=["return", "success", "return_shuffled", "success_shuffled"],
                                 final_cols=["return", "success", "return_shuffled", "success_shuffled",
                                             "cf_follow", "cf_stay", "mid_follow", "mid_stay", "swap_follow",
                                             "swap_stay", "responsiveness", "ends_at_goal",
                                             "ends_at_other_landmark", "ends_nowhere", "speaker_bits"],
                                 mi_cols=["I(G;S)", "I(K;S)", "I(G;L_R)", "I(K;L_R)", "inconsistent"])
        se = lambda x: x.std() / a.seeds ** .5
        fr, fs = final[:, 0], final[:, 1]
        print(f"K={K} R={R} {a.lwords:6s} {a.lview} {m:10s} success {fs.mean():.3f} ± {se(fs):.3f} | msg-use "
              f"{(fs - final[:, 3]).mean():.3f} | I(G;S) {mi[:, -1, 0].mean():.2f} I(K;S) {mi[:, -1, 1].mean():.2f} "
              f"I(G;L) {mi[:, -1, 2].mean():.2f} I(K;L) {mi[:, -1, 3].mean():.2f} incons {mi[:, -1, 4].mean():.2f} "
              f"| AUC {curve[..., 1].mean():.3f} | cf {final[:, 4].mean():.3f}/{final[:, 5].mean():.3f} "
              f"mid {final[:, 6].mean():.3f}/{final[:, 7].mean():.3f} swap {final[:, 8].mean():.3f}/"
              f"{final[:, 9].mean():.3f} | resp {final[:, 10].mean():.2f} | ends goal/other/nowhere "
              f"{final[:, 11].mean():.3f}/{final[:, 12].mean():.3f}/{final[:, 13].mean():.3f} | greedy speaker bits "
              f"{final[:, 14].mean():.2f} ({time.time() - t0:.0f}s)", flush=True)
        json.dump(res, open(a.out, "w"))
