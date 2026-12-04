"""Speaker-listener with K landmarks on JaxMARL's MPE physics; relabeling baselines; mutual-information tracking.

Environment: JaxMARL's SimpleSpeakerListenerMPE with its 3-landmark check removed (K landmarks, K-dimensional
message channel); physics, message channel and reward are JaxMARL's. For K=3 this is MPE_simple_speaker_listener_v4.

Learners (as her_sl.py with --mixer iql --speaker bandit --ps .1): shared Q network with agent one-hot and JaxMARL's
Q-learning hyperparameters; the speaker sends one message per episode, learned by grounded hindsight regression and
positive signalling; the listener is an independent Q-learner.

Relabeling rules for the listener's samples:
  none          no relabeling
  naive         relabel the goal (on-target for sparse), keep the logged message      (standard HER)
  consistent    relabel the goal and regenerate the message under the NEW goal        (TCHR)
  regen         no relabeling; regenerate every message under the ORIGINAL goal with the current speaker
                (staleness correction of Ahilan & Dayan, 2021)
  naive_regen   relabel the goal and regenerate every message under the ORIGINAL goal (HER + staleness correction)

Logged over training (per evaluation window, plug-in estimates in bits from all minibatch samples in the window):
  I(G;M)  original goal vs logged message (the speaker's channel as stored in replay)
  I(K;M)  reward goal vs the message the listener is trained on (what replay teaches)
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
p.add_argument("--seeds", type=int, default=8)
p.add_argument("--timesteps", type=float, default=1e7)
p.add_argument("--reward", default="sparse", choices=["sparse", "dense"])
p.add_argument("--radius", type=float, default=0.1)
p.add_argument("--ratio", type=float, default=0.8)
p.add_argument("--ps", type=float, default=0.1)
p.add_argument("--pl", type=float, default=0.0,
               help="positive-listening weight: maximise I(message; listener action) at replayed observations")
p.add_argument("--layers", type=int, default=4)
p.add_argument("--hidden", type=int, default=64)
p.add_argument("--methods", default="none,naive,consistent,regen,naive_regen")
p.add_argument("--fixed_speaker", type=float, default=-1.0,
               help="if >= 0: replace the learned speaker by a fixed channel that names the goal with this probability "
                    "and sends a uniformly random message otherwise (controls I(G;M) directly)")
p.add_argument("--switch_at", type=float, default=-1.0, help="fraction of training after which the method switches")
p.add_argument("--after", default="", help="method used after --switch_at")
p.add_argument("--out", default="results/slk.json")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--listener", default="mlp", choices=["mlp", "attn"],
               help="attn: listener attends over landmarks with a message-derived query (speaker keeps the MLP)")
p.add_argument("--gamma", type=float, default=0.9, help="discount")
p.add_argument("--batch", type=int, default=32, help="listener minibatch size")
p.add_argument("--sm_decay", type=float, default=0.99, help="smodel: per-update decay of the listener-side speaker model (logged goal-message counts)")
p.add_argument("--sm_conf", type=float, default=0.2, help="smodel: use the model for a goal only if (top1 - top2) / total >= this")
p.add_argument("--si", type=float, default=0.0, help="social influence (Jaques et al. 2019): speaker reward bonus = si x KL between the listener's action distribution under the sent message and its mean over counterfactual messages")
p.add_argument("--moa", type=float, default=0.0, help="model of other agents (Jaques et al. 2019): weight of a supervised head predicting the listener's logged move; with --si the influence reward uses this head instead of the listener's Q-values")
p.add_argument("--ne", type=int, default=20, help="episodes collected per update (fewer = more updates per env step)")
a = p.parse_args()
K = a.k


class SpeakerListenerK(SimpleSpeakerListenerMPE):
    """JaxMARL speaker-listener with K landmarks and a K-dimensional message channel."""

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
DL = 2 + 3 * K                                   # listener observation length
OBS, ACT = max(K, DL) + 2, max(K, 5)
ACT_OUT = ACT + (5 if a.moa > 0 else 0)                # MOA head: outputs ACT..ACT+4
CODE = {"none": 0, "naive": 1, "consistent": 2, "regen": 3, "naive_regen": 4, "mask": 5, "masknull": 6, "maskdiff": 7, "reweight": 8,
        "tchr_emp": 9, "tchr_any": 10, "dropmsg": 11, "borrow": 14, "borrow_gate": 16, "canon": 20, "canon_rel": 21, "smodel": 24, "smodel_rel": 25, "csr": 26, "csr_canon": 27}
# canon = CHR (canonical hindsight replay); canon_rel = CHR on relabeled samples only; consistent = TCHR (sampled);
# borrow_gate = TCHR-log. Codes are kept stable so stored results remain readable.
NEVAL = 20


class QNetwork(nn.Module):
    action_dim: int
    hidden_size: int
    num_layers: int

    @nn.compact
    def __call__(self, x):
        for _ in range(1, self.num_layers - 1):
            x = nn.relu(nn.Dense(self.hidden_size)(x))
        return nn.Dense(self.action_dim)(x)


class AttnNet(nn.Module):
    """Speaker: the usual MLP. Listener: query from the message, keys from (relative position, landmark id),
    attention-pooled landmark features feed a Q head shared across landmarks."""
    hidden_size: int

    @nn.compact
    def __call__(self, x):
        h = self.hidden_size
        spk = QNetwork(ACT_OUT, h, a.layers, name="speaker")(x)
        vel = x[..., :2]
        rel = x[..., 2:2 + 2 * K].reshape(x.shape[:-1] + (K, 2))
        comm = x[..., 2 + 2 * K:2 + 3 * K]
        ids = jnp.broadcast_to(jnp.eye(K), x.shape[:-1] + (K, K))
        ent = jnp.concatenate([rel, ids], -1)
        q = nn.Dense(h)(nn.relu(nn.Dense(h)(comm)))
        kf = nn.Dense(h)(nn.relu(nn.Dense(h)(ent)))
        vf = nn.Dense(h)(nn.relu(nn.Dense(h)(jnp.concatenate([rel], -1))))
        att = jax.nn.softmax(jnp.einsum("...h,...kh->...k", q, kf) / jnp.sqrt(h), -1)
        pooled = jnp.einsum("...k,...kh->...h", att, vf)
        prel = jnp.einsum("...k,...kd->...d", att, rel)
        z = jnp.concatenate([vel, prel, pooled], -1)
        lis = nn.Dense(5)(nn.relu(nn.Dense(h)(nn.relu(nn.Dense(h)(z)))))
        lis = jnp.concatenate([lis, jnp.zeros(lis.shape[:-1] + (ACT - 5,))], -1)
        if a.moa > 0:
            lis = jnp.concatenate([lis, nn.Dense(5, name="moa")(nn.relu(nn.Dense(h)(z)))], -1)
        return jnp.where(x[..., -1:] > 0.5, lis, spk)


net = AttnNet(a.hidden) if a.listener == "attn" else QNetwork(ACT_OUT, a.hidden, a.layers)
PADL = OBS - 2 - DL


def colour(goal):
    return jnp.full((K,), 0.15).at[goal].set(0.65)


def speaker_obs(goal):
    return jnp.concatenate([colour(goal), jnp.zeros(OBS - 2 - K), jnp.array([1.0, 0.0])])


def listener_obs(pos, vel, comm):
    return jnp.concatenate([vel, (pos[2:] - pos[1]).ravel(), comm, jnp.zeros(PADL), jnp.array([0.0, 1.0])])


def reward(pos, goal):
    d2 = jnp.sum((pos[1] - pos[2 + goal]) ** 2)
    return -d2 if a.reward == "dense" else (d2 < a.radius ** 2).astype(jnp.float32)


def mutual_info(counts):
    pj = counts / jnp.maximum(counts.sum(), 1.0)
    px, py = pj.sum(1, keepdims=True), pj.sum(0, keepdims=True)
    return jnp.sum(jnp.where(pj > 0, pj * (jnp.log2(pj + 1e-12) - jnp.log2(px * py + 1e-12)), 0.0))


def make_train(code0, code1=None):
    def train(rng):
        rng, r0 = jax.random.split(rng)
        params = net.init(r0, jnp.zeros((1, OBS)))
        tx = optax.chain(optax.clip_by_global_norm(25.0), optax.radam(optax.linear_schedule(LR, 1e-10, NU)))
        opt = tx.init(params)
        buf = dict(pos=jnp.zeros((BUF_EP, T + 1, 2 + K, 2)), vel=jnp.zeros((BUF_EP, T + 1, 2)),
                   comm=jnp.zeros((BUF_EP, T + 1, K)), mv=jnp.zeros((BUF_EP, T), jnp.int32),
                   msg=jnp.zeros((BUF_EP,), jnp.int32), goal=jnp.zeros((BUF_EP,), jnp.int32))
        eps_sched = optax.linear_schedule(1.0, 0.05, 0.1 * NU)

        def speak(params, goal, rng, eps):
            r1, r2 = jax.random.split(rng)
            if a.fixed_speaker >= 0:   # fixed noisy channel: correct name with prob q, else uniform
                return jnp.where(jax.random.uniform(r1, goal.shape) < a.fixed_speaker, goal,
                                 jax.random.randint(r2, goal.shape, 0, K))
            m = jnp.argmax(net.apply(params, jax.vmap(speaker_obs)(goal))[:, :K], -1)
            return jnp.where(jax.random.uniform(r1, m.shape) < eps, jax.random.randint(r2, m.shape, 0, K), m)

        def rollout(params, rng, eps, n, greedy_only=False, shuffle=False, alt=None, swap_at=0, chan=None):
            """alt: if given, from step swap_at on the speaker sends its message for goal alt instead of the true goal."""
            rng, rr, rm = jax.random.split(rng, 3)
            _, st = jax.vmap(env.reset)(jax.random.split(rr, n))
            msg = speak(params, st.goal, rm, 0.0 if greedy_only else eps)
            msg_alt = msg if alt is None else speak(params, alt, rm, 0.0)

            def step(carry, tt):
                st, rng = carry
                sent = jnp.where(tt >= swap_at, msg_alt, msg)
                rng, ra, re, rs = jax.random.split(rng, 4)
                cm = jnp.roll(st.c[:, 0], 1, 0) if shuffle else st.c[:, 0]
                o = jax.vmap(listener_obs)(st.p_pos, st.p_vel[:, 1], cm)
                mv = jnp.argmax(net.apply(params, o)[:, :5], -1)
                if not greedy_only:
                    mv = jnp.where(jax.random.uniform(re, mv.shape) < eps, jax.random.randint(ra, mv.shape, 0, 5), mv)
                _, st2, _, _, _ = jax.vmap(env.step_env)(jax.random.split(rs, n), st,
                                                         {"speaker_0": sent, "listener_0": mv})
                return (st2, rng), ((st.p_pos, st.p_vel[:, 1], st.c[:, 0], mv), (st2.p_pos, st2.p_vel[:, 1], st2.c[:, 0]))

            (_, rng), (rec, nxt) = jax.lax.scan(step, (st, rng), jnp.arange(T))
            cat = lambda x, y: jnp.concatenate([x, y[-1:]], 0).swapaxes(0, 1)
            return dict(pos=cat(rec[0], nxt[0]), vel=cat(rec[1], nxt[1]), comm=cat(rec[2], nxt[2]),
                        mv=rec[3].swapaxes(0, 1), msg=msg, goal=st.goal), rng

        def evaluate1(params, rng, shuffle, chan=None):
            ep, _ = rollout(params, rng, 0.0, 512, True, shuffle, chan=chan)
            r = jax.vmap(lambda P, g: jax.vmap(lambda x: -jnp.sum((x[1] - x[2 + g]) ** 2))(P[1:]))(ep["pos"], ep["goal"])
            d = jnp.linalg.norm(ep["pos"][:, -1, 1] - ep["pos"][jnp.arange(512), -1, 2 + ep["goal"]], axis=-1)
            return jnp.stack([2 * r.sum(1).mean(), (d < a.radius).mean()])

        def evaluate(params, rng, chan=None):
            ms = jnp.argmax(net.apply(params, jax.vmap(speaker_obs)(jnp.arange(K)))[:, :K], -1)
            distinct = (jax.nn.one_hot(ms, K).sum(0) > 0).sum().astype(jnp.float32)
            return jnp.concatenate([evaluate1(params, rng, False, chan), evaluate1(params, rng, True, chan), distinct[None]])

        def intervene(params, rng, swap_at, chan=None):
            """Send the speaker's message for a different goal j != g from step swap_at on (0: whole episode).
            Returns the fraction of episodes ending within radius of j (follows) and of g (stays)."""
            n = 512
            r1, r2 = jax.random.split(rng)
            _, st = jax.vmap(env.reset)(jax.random.split(jax.random.split(r1, 3)[1], n))   # same reset key as rollout
            alt = (st.goal + jax.random.randint(r2, (n,), 1, K)) % K
            ep, _ = rollout(params, r1, 0.0, n, True, False, alt, swap_at, chan)
            fin = ep["pos"][:, -1]
            near = lambda g: (jnp.linalg.norm(fin[:, 1] - fin[jnp.arange(n), 2 + g], axis=-1) < a.radius).mean()
            return jnp.stack([near(alt), near(ep["goal"])])

        def evaluate_final(params, rng, chan=None):
            r1, r2, r3 = jax.random.split(rng, 3)
            return jnp.concatenate([evaluate(params, r1, chan), intervene(params, r2, 0, chan), intervene(params, r3, T // 2, chan)])

        def update(carry, it):
            params, tparams, opt, buf, rng, cKM, cGM, cZM, chan, dZM, ema = carry
            eps = eps_sched(it)
            code = code0 if code1 is None else jnp.where(it >= int(a.switch_at * NU), code1, code0)
            ep, rng = rollout(params, rng, eps, NE, chan=chan)
            chan = 0.999 * chan + jax.nn.one_hot(ep["goal"], K).T @ jax.nn.one_hot(ep["msg"], K)   # logged channel counts
            # smodel: listener-side speaker model from logged (stored goal, message) pairs, recency-weighted; no speaker access
            ema = a.sm_decay * ema + jax.nn.one_hot(ep["goal"], K).T @ jax.nn.one_hot(ep["msg"], K)
            idx = (it * NE + jnp.arange(NE)) % BUF_EP
            buf = jax.tree.map(lambda b_, e: b_.at[idx].set(e), buf, ep)
            filled = jnp.minimum((it + 1) * NE, BUF_EP)
            rng, r1, r2, r3, r4, r5, r6, r7 = jax.random.split(rng, 8)
            ei = jax.random.randint(r1, (B,), 0, filled)
            t = jax.random.randint(r2, (B,), 0, T)
            ar = jnp.arange(B)
            pos, vel = buf["pos"][ei], buf["vel"][ei]
            g0, m0, mv = buf["goal"][ei], buf["msg"][ei], buf["mv"][ei, t]
            if a.reward == "sparse":   # on-target: first landmark reached after t
                dd = jnp.sum((pos[:, :, 2:] - pos[:, :, 1:2]) ** 2, -1)
                near = (dd < a.radius ** 2) & (jnp.arange(T + 1)[None, :, None] > t[:, None, None])
                anyk = near.any(-1)
                ach = jnp.argmax(near[ar, jnp.argmax(anyk, 1)], -1)
                avail = anyk.any(1)
            else:                      # nearest landmark at a uniformly drawn later step
                fut = t + 1 + (jax.random.uniform(r3, (B,)) * (T - t)).astype(jnp.int32).clip(max=T - 1 - t)
                fp = pos[ar, fut]
                ach = jnp.argmin(jnp.sum((fp[:, 2:] - fp[:, 1:2]) ** 2, -1), -1)
                avail = jnp.ones(B, bool)
            rel = (jax.random.uniform(r4, (B,)) < a.ratio) & avail & ((code == 1) | (code == 2) | (code == 4) | (code == 5) | (code == 6) | (code == 7) | (code == 8) | (code == 9) | (code == 14) | (code == 20) | (code == 21) | (code == 24) | (code == 25))
            # borrow_gate (TCHR-log): borrowed messages with ratio rho * (1 - I(Z;M) / I(G;M)) from decayed counts: relabel
            # heavily while the listener ignores words, back off to original data once it listens
            gate = jnp.clip(mutual_info(dZM) / jnp.maximum(mutual_info(chan), 1e-3), 0.0, 1.0)
            rel_m = (jax.random.uniform(jax.random.fold_in(r4, 5), (B,)) < a.ratio * (1.0 - gate)) & avail & (code == 16)
            rel = rel | rel_m
            goal = jnp.where(rel, ach, g0)
            rel_any = (jax.random.uniform(jax.random.fold_in(r4, 1), (B,)) < a.ratio) & (code == 10)
            goal = jnp.where(rel_any, jax.random.randint(jax.random.fold_in(r4, 2), (B,), 0, K), goal)
            rel = rel | rel_any
            # smodel(_rel): relabel only to goals the speaker model is confident about (otherwise keep the original sample)
            sm_ok = (ema.max(-1) - jnp.sort(ema, -1)[:, -2]) >= a.sm_conf * jnp.maximum(ema.sum(-1), 1e-6)
            smc = (code == 24) | (code == 25)
            rel = jnp.where(smc, rel & sm_ok[ach], rel)
            goal = jnp.where(smc, jnp.where(rel, ach, g0), goal)
            m_goal = speak(params, goal, r5, eps)          # under the (possibly relabeled) reward goal
            m_orig = speak(params, g0, r6, eps)            # under the original goal
            msg = jnp.where(rel & ((code == 2) | (code == 10)), m_goal, m0)
            m_emp = jax.random.categorical(jax.random.fold_in(r5, 1), jnp.log(chan[goal] + 1.0))   # draw from logged channel
            msg = jnp.where(rel & (code == 9), m_emp, msg)
            # borrow: the message of a fresh episode (this iteration, current speaker) whose original goal is z
            cand = (ep["goal"][None, :] == goal[:, None]) * (1.0 + jax.random.uniform(jax.random.fold_in(r5, 2), (B, NE)))
            m_bor = jnp.where(cand.max(-1) > 0, ep["msg"][jnp.argmax(cand, -1)], m_emp)
            msg = jnp.where(rel & ((code == 14) | (code == 16)), m_bor, msg)
            msg = jnp.where((code == 3) | (code == 4), m_orig, msg)
            # canon: every sample's message is the speaker's most likely message for its reward goal (clean channel);
            # canon_rel: only relabeled samples. For the fixed channel (correct w.p. q, else uniform) the mode is the goal.
            m_mode = goal if a.fixed_speaker >= 0 else speak(params, goal, r5, 0.0)
            msg = jnp.where((code == 20) | (rel & (code == 21)), m_mode, msg)
            # smodel: every confident sample gets the model's most likely word for its reward goal; smodel_rel: relabeled only
            m_sm = jnp.argmax(ema[goal], -1)
            msg = jnp.where(((code == 24) & sm_ok[goal]) | (rel & (code == 25)), m_sm, msg)
            # csr: counterfactual state replay (teammates' variant): keep goal and message, swap the positions of the
            # original goal's landmark and the landmark reached over the whole episode, so the trajectory reaches the goal;
            # csr_canon: the same with every message replaced by the speaker's noiseless message for the goal (CHR's words)
            swp = (jax.random.uniform(jax.random.fold_in(r4, 6), (B,)) < a.ratio) & avail & (ach != g0) & ((code == 26) | (code == 27))
            perm = jnp.arange(pos.shape[2])[None, :].repeat(B, 0)
            perm = jnp.where(swp[:, None] & (perm == 2 + g0[:, None]), 2 + ach[:, None],
                             jnp.where(swp[:, None] & (perm == 2 + ach[:, None]), 2 + g0[:, None], perm))
            pos_l = jnp.take_along_axis(pos, perm[:, None, :, None], axis=2)      # listener's copy only
            msg = jnp.where(code == 27, m_mode, msg)
            moh = jax.nn.one_hot(msg, K)
            moh = jnp.where((rel & (code == 5))[:, None], 0.0, moh)   # mask: relabeled samples carry no message
            moh = jnp.where((rel & (code == 6))[:, None], -1.0, moh)  # mask with a null token distinct from "no message yet"
            moh = jnp.where((rel & (goal != g0) & (code == 7))[:, None], 0.0, moh)  # mask only when the goal changed
            drop = (jax.random.uniform(jax.random.fold_in(r4, 3), (B,)) < a.ratio) & (code == 11)
            moh = jnp.where(drop[:, None], 0.0, moh)          # dropmsg: zero the message without relabeling
            masked = (rel & ((code == 5) | (code == 6))) | (rel & (goal != g0) & (code == 7)) | drop
            # reweight: keep the stored message and weight the sample by pi_s(m | reward goal) / pi_s(m | original goal)
            if a.fixed_speaker >= 0:
                pim = lambda m, k: a.fixed_speaker * (m == k) + (1 - a.fixed_speaker) / K
            else:
                gm = jnp.argmax(net.apply(params, jax.vmap(speaker_obs)(jnp.arange(K)))[:, :K], -1)
                pim = lambda m, k: (1 - eps) * (m == gm[k]) + eps / K
            wis = jnp.where(rel & (code == 8), jnp.clip(pim(m0, goal) / pim(m0, g0), 0.0, 10.0), 1.0)
            o0 = jax.vmap(listener_obs)(pos_l[ar, t], vel[ar, t], jnp.where(t[:, None] > 0, moh, 0.0))
            o1 = jax.vmap(listener_obs)(pos_l[ar, t + 1], vel[ar, t + 1], moh)
            r = jax.vmap(reward)(pos_l[ar, t + 1], goal)
            done = (t + 1 == T).astype(jnp.float32)
            y = r + (1 - done) * GAMMA * net.apply(tparams, o1)[:, :5].max(-1)
            # grounded speaker hindsight on the goal-blind listener: any landmark kk, logged message m0
            kk = jax.random.randint(r7, (B,), 0, K)
            dk = jnp.sum((pos[:, 1:, 1] - pos[ar, 1:, 2 + kk]) ** 2, -1)
            ys = (dk < a.radius ** 2).any(-1).astype(jnp.float32) if a.reward == "sparse" else -dk.mean(-1)
            if a.si > 0:   # social influence: how much the sent message shifts the listener's policy (counterfactual over words)
                t1 = jnp.maximum(t, 1)
                oall = jax.vmap(lambda m: jax.vmap(listener_obs)(pos[ar, t1], vel[ar, t1],
                                                                jnp.broadcast_to(m, (B, K))))(jnp.eye(K))
                out = net.apply(params, oall)
                pa = jax.nn.softmax(out[..., ACT:ACT + 5], -1) if a.moa > 0 else jax.nn.softmax(out[..., :5] / 0.1, -1)  # K x B x 5
                ps_m = pa[m0, ar]                                                               # B x 5, under the sent word
                marg = pa.mean(0)
                infl = jnp.sum(ps_m * (jnp.log(ps_m + 1e-8) - jnp.log(marg + 1e-8)), -1)
                ys = ys + a.si * jax.lax.stop_gradient(infl)

            def loss_fn(pp):
                ql = jnp.take_along_axis(net.apply(pp, o0)[:, :5], mv[:, None], -1)[:, 0]
                qs = jnp.take_along_axis(net.apply(pp, jax.vmap(speaker_obs)(kk))[:, :K], m0[:, None], -1)[:, 0]
                pi = jax.nn.softmax(net.apply(pp, jax.vmap(speaker_obs)(jnp.arange(K)))[:, :K] / 0.1, -1)
                H = lambda x: -jnp.sum(x * jnp.log(x + 1e-8), -1)
                ps = -(H(pi.mean(0)) - H(pi).mean())
                td = jnp.where(code == 8, jnp.sum(wis * (ql - y) ** 2) / jnp.maximum(wis.sum(), 1e-6), jnp.mean((ql - y) ** 2))
                loss = td + jnp.mean((qs - ys) ** 2) + a.ps * ps
                if a.moa > 0:   # MOA: predict the listener's logged move from its observation
                    lg = net.apply(pp, o0)[:, ACT:ACT + 5]
                    loss = loss - a.moa * jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(lg), mv[:, None], -1))
                if a.pl > 0:   # positive listening: actions should depend on which word is heard
                    oall = jax.vmap(lambda m: jax.vmap(listener_obs)(pos[ar, t], vel[ar, t],
                                                                    jnp.broadcast_to(m, (B, K))))(jnp.eye(K))
                    pa = jax.nn.softmax(net.apply(pp, oall)[..., :5] / 0.1, -1)          # K x B x 5
                    loss = loss - a.pl * (H(pa.mean(0)) - H(pa).mean(0)).mean()
                return loss

            learn = (it + 1) * NE * T > LEARN_START
            g = jax.grad(loss_fn)(params)
            upd, opt2 = tx.update(g, opt, params)
            params = jax.tree.map(lambda x, y_: jnp.where(learn, x, y_), optax.apply_updates(params, upd), params)
            opt = jax.tree.map(lambda x, y_: jnp.where(learn, x, y_), opt2, opt)
            tparams = jax.tree.map(lambda x, y_: jnp.where(it % TARGET_EVERY == 0, x, y_), params, tparams)
            # mutual-information counts for this window
            cKM = cKM.at[goal, jnp.where(masked, K, msg)].add(1.0)   # masked messages are a separate symbol
            cGM = cGM.at[g0, m0].add(1.0)
            cZM = cZM.at[ach, m0].add(avail.astype(jnp.float32))
            dZM = 0.999 * dZM + jnp.zeros((K, K)).at[ach, m0].add(avail.astype(jnp.float32))
            is_eval = it % (NU // NEVAL) == (NU // NEVAL) - 1
            ev = jax.lax.cond(is_eval, lambda: evaluate(params, r7, chan), lambda: jnp.zeros(5))
            mi = jnp.where(is_eval, jnp.stack([mutual_info(cGM), mutual_info(cKM), mutual_info(cZM)]), 0.0)
            snap = jnp.where(is_eval, jnp.stack([cGM, cKM[:, :K]]), 0.0)          # co-occurrence matrices of the window
            cKM = jnp.where(is_eval, 0.0, cKM)
            cGM = jnp.where(is_eval, 0.0, cGM)
            cZM = jnp.where(is_eval, 0.0, cZM)
            return (params, tparams, opt, buf, rng, cKM, cGM, cZM, chan, dZM, ema), (ev, mi, snap)

        z = jnp.zeros((K, K))
        (params, *_, chan, _, _), (evs, mis, snaps) = jax.lax.scan(
            update, (params, params, opt, buf, rng, jnp.zeros((K, K + 1)), z, z, z, z, z), jnp.arange(NU))
        sel = jnp.arange(NU // NEVAL - 1, NU, NU // NEVAL)[:NEVAL]
        rng, re = jax.random.split(rng)
        return evs[sel], mis[sel], snaps[sel], evaluate_final(params, re, chan), params

    return train


def crossplay(sp, lp, rng, n=512):
    """Greedy success when the speaker uses parameters sp (another seed) and the listener lp."""
    rr, rs = jax.random.split(rng)
    _, st = jax.vmap(env.reset)(jax.random.split(rr, n))
    msg = jnp.argmax(net.apply(sp, jax.vmap(speaker_obs)(st.goal))[:, :K], -1)

    def step(carry, _):
        st, rng = carry
        rng, r1 = jax.random.split(rng)
        o = jax.vmap(listener_obs)(st.p_pos, st.p_vel[:, 1], st.c[:, 0])
        mv = jnp.argmax(net.apply(lp, o)[:, :5], -1)
        _, st2, _, _, _ = jax.vmap(env.step_env)(jax.random.split(r1, n), st, {"speaker_0": msg, "listener_0": mv})
        return (st2, rng), None

    (st, _), _ = jax.lax.scan(step, (st, rs), None, T)
    d = jnp.linalg.norm(st.p_pos[:, 1] - st.p_pos[jnp.arange(n), 2 + st.goal], axis=-1)
    return (d < a.radius).mean()


if __name__ == "__main__":
    t0 = time.time()
    res = {"args": vars(a), "methods": {}}
    for m in a.methods.split(","):
        rngs = jax.random.split(jax.random.PRNGKey(a.seed), a.seeds)
        code1 = CODE[a.after] if a.switch_at >= 0 and a.after else None
        curve, mi, snaps, final, params = jax.block_until_ready(jax.jit(jax.vmap(make_train(CODE[m], code1)))(rngs))
        xp = None
        if a.fixed_speaker < 0:   # cross-play: speaker of seed i+1 with listener of seed i
            other = jax.tree.map(lambda x: jnp.roll(x, 1, 0), params)
            xp = jax.jit(jax.vmap(crossplay))(other, params, jax.random.split(jax.random.PRNGKey(a.seed + 1), a.seeds))
        # co-occurrence matrices per seed at every evaluation point (seeds x 20 x 2 x K x K)
        res["methods"][m] = dict(curve=curve.tolist(), mi=mi.tolist(), final=final.tolist(),
                                 crossplay=None if xp is None else xp.tolist(),
                                 cooc=snaps.tolist(), cooc_cols=["(G,M) logged", "(K,M) trained"],
                                 cols=["return", "success", "return_shuffled", "success_shuffled", "distinct_msgs"],
                                 final_cols=["return", "success", "return_shuffled", "success_shuffled", "distinct_msgs",
                                             "cf_follow", "cf_stay", "swap_follow", "swap_stay"],
                                 mi_cols=["I(G;M)", "I(K;M)", "I(Z;M)"])
        se = lambda x: x.std() / a.seeds ** .5
        fr, fs = final[:, 0], final[:, 1]
        print(f"K={K} {m:12s} return {fr.mean():7.2f} ± {se(fr):.2f} | success {fs.mean():.3f} ± {se(fs):.3f} | "
              f"msg-use {(fs - final[:, 3]).mean():.3f} / {(fr - final[:, 2]).mean():.2f} | distinct "
              f"{final[:, 4].mean():.1f}/{K} | I(G;M) {mi[:, -1, 0].mean():.2f} I(K;M) {mi[:, -1, 1].mean():.2f} I(Z;M) {mi[:, -1, 2].mean():.2f} bits "
              f"| AUC {curve[..., 1].mean():.3f} | counterfactual follow {final[:, 5].mean():.3f} stay {final[:, 6].mean():.3f} "
              f"| mid-swap follow {final[:, 7].mean():.3f} stay {final[:, 8].mean():.3f} "
              f"| cross-play {'-' if xp is None else f'{float(xp.mean()):.3f}'} ({time.time() - t0:.0f}s)", flush=True)
    json.dump(res, open(a.out, "w"))
