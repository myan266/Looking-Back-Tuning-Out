"""Joint act on top of JaxMARL MPE_simple_speaker_listener_v4: "hold the door".

The speaker keeps its message channel (one message per episode, grounded hindsight + positive signalling, as in
her_sl.py) and gains a physical per-step action: hold door 0/1/2 or none. It now also observes where the listener
is relative to the landmarks, so it can time the door. Team reward at a step = 1 iff the listener is within RADIUS
of goal landmark k AND the speaker is holding door k at that step (sparse), optionally plus the original MPE
shaping -||listener - landmark_k||^2 (dense). Neither agent can earn the bonus alone.

Learners: shared Q network with agent one-hot (IQL, JaxMARL hyperparameters); outputs 0:5 listener moves,
5:8 speaker message (bandit), 8:12 speaker door (TD).
Relabeling of the team goal (ratio), hindsight key = a key whose joint act actually happened later (on-target):
  none / naive (keep logged message) / consistent (regenerate message under the new key).
The door actions are physical and are never regenerated: the on-target rule only picks keys whose door was held.
"""
import argparse, json, time
import jax, jax.numpy as jnp
import optax, flax.linen as nn
import jaxmarl

p = argparse.ArgumentParser()
p.add_argument("--seeds", type=int, default=8)
p.add_argument("--timesteps", type=float, default=1e7)
p.add_argument("--reward", default="sparse", choices=["sparse", "dense"])
p.add_argument("--radius", type=float, default=0.1)
p.add_argument("--ratio", type=float, default=0.8)
p.add_argument("--ps", type=float, default=0.1)
p.add_argument("--layers", type=int, default=4)
p.add_argument("--hidden", type=int, default=64)
p.add_argument("--net", default="shared", choices=["shared", "separate"],
               help="separate: speaker and listener heads come from separate networks of the same architecture")
p.add_argument("--methods", default="none,naive,consistent")
p.add_argument("--out", default="results/door.json")
p.add_argument("--post_chan", default="deploy", choices=["deploy", "train"],
               help="post: posterior and door policy as deployed (greedy) or as in training (eps-greedy)")
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

env = jaxmarl.make("MPE_simple_speaker_listener_v4")
T, K, V, ND = env.max_steps, 3, 3, 4
NE, B, GAMMA, LR = 20, 32, 0.9, 0.005
NU = int(a.timesteps // (NE * T))
BUF_EP = int(1e5 // T)
LEARN_START, TARGET_EVERY = 10000, 200
OBS, NOUT = 11 + 2, 5 + V + ND
CODE = {"none": 0, "naive": 1, "consistent": 2, "canon": 3, "post": 4, "post_is": 5, "post_all": 6, "chr": 7}
# canon: noiseless message for the reward goal, every sample. post / post_is: posterior-reward replay with a physical
# teammate. Relabeled samples carry a message sampled for the hindsight goal; the listener's reward is the expectation,
# under the posterior over goals given the replayed message p(k|m) ~ pi_s(m|k), of the reward the team would get if the
# speaker had held its door for goal k: post takes the exact expectation over the door action (it enters only the reward),
# post_is reweights the logged door by pi_door(d|s,k) / pi_door(d|s,g) per goal (general one-step likelihood ratio,
# self-normalised: target averaged over goals with these weights, sample weighted by their sum). post_all: all-message
# replay: every transition updates the listener under every word with post's target (no ratio, goal or proposal).


class QNetwork(nn.Module):
    action_dim: int
    hidden_size: int
    num_layers: int

    @nn.compact
    def __call__(self, x):
        for _ in range(1, self.num_layers - 1):
            x = nn.relu(nn.Dense(self.hidden_size)(x))
        return nn.Dense(self.action_dim)(x)


class SplitNet(nn.Module):
    """--net separate: speaker and listener are separate networks of the same architecture. The listener net supplies
    the movement values [:5], the speaker net every other output."""
    @nn.compact
    def __call__(self, x):
        lis = QNetwork(NOUT, a.hidden, a.layers, name="listener")(x)
        spk = QNetwork(NOUT, a.hidden, a.layers, name="speaker")(x)
        return jnp.concatenate([lis[..., :5], spk[..., 5:]], -1)


net = SplitNet() if a.net == "separate" else QNetwork(NOUT, a.hidden, a.layers)


def colour(g):
    return jnp.full((3,), 0.15).at[g].set(0.65)


def obs_from(pos, vel, comm, goal):
    rel = (pos[2:] - pos[1]).ravel()                       # landmarks relative to the listener
    so = jnp.concatenate([colour(goal), rel, jnp.zeros(2), jnp.array([1.0, 0.0])])
    lo = jnp.concatenate([vel, rel, comm, jnp.array([0.0, 1.0])])
    return jnp.stack([so, lo])


def msg_obs(goal):
    return jnp.concatenate([colour(goal), jnp.zeros(8), jnp.array([1.0, 0.0])])


def on_landmarks(pos):
    return jnp.sum((pos[2:] - pos[1]) ** 2, -1) < a.radius ** 2        # [K]


def make_train(code):
    def train(rng):
        rng, r0 = jax.random.split(rng)
        params = net.init(r0, jnp.zeros((1, OBS)))
        tx = optax.chain(optax.clip_by_global_norm(25.0), optax.radam(optax.linear_schedule(LR, 1e-10, NU)))
        opt = tx.init(params)
        buf = dict(pos=jnp.zeros((BUF_EP, T + 1, 5, 2)), vel=jnp.zeros((BUF_EP, T + 1, 2)),
                   comm=jnp.zeros((BUF_EP, T + 1, 3)), mv=jnp.zeros((BUF_EP, T), jnp.int32),
                   door=jnp.zeros((BUF_EP, T), jnp.int32), msg=jnp.zeros((BUF_EP,), jnp.int32),
                   goal=jnp.zeros((BUF_EP,), jnp.int32))
        eps_sched = optax.linear_schedule(1.0, 0.05, 0.1 * NU)

        def speak(params, goal, rng, eps):
            m = jnp.argmax(net.apply(params, jax.vmap(msg_obs)(goal))[:, 5:5 + V], -1)
            r1, r2 = jax.random.split(rng)
            return jnp.where(jax.random.uniform(r1, m.shape) < eps, jax.random.randint(r2, m.shape, 0, V), m)

        def rollout(params, rng, eps, n, shuffle=False):
            rng, rr, rs = jax.random.split(rng, 3)
            _, st = jax.vmap(env.reset)(jax.random.split(rr, n))
            msg = speak(params, st.goal, rs, eps)

            def body(carry, _):
                st, rng = carry
                rng, ra, re, rd, rf, rs2 = jax.random.split(rng, 6)
                cm = jnp.roll(st.c[:, 0], 1, 0) if shuffle else st.c[:, 0]
                o = jax.vmap(obs_from)(st.p_pos, st.p_vel[:, 1], cm, st.goal)
                q = net.apply(params, o)
                mv = jnp.argmax(q[:, 1, :5], -1)
                mv = jnp.where(jax.random.uniform(re, mv.shape) < eps, jax.random.randint(ra, mv.shape, 0, 5), mv)
                door = jnp.argmax(q[:, 0, 8:], -1)
                door = jnp.where(jax.random.uniform(rd, door.shape) < eps, jax.random.randint(rf, door.shape, 0, ND), door)
                _, st2, _, _, _ = jax.vmap(env.step_env)(jax.random.split(rs2, n), st,
                                                         {"speaker_0": msg, "listener_0": mv})
                return (st2, rng), ((st.p_pos, st.p_vel[:, 1], st.c[:, 0], mv, door), (st2.p_pos, st2.p_vel[:, 1], st2.c[:, 0]))

            (_, rng), (rec, nxt) = jax.lax.scan(body, (st, rng), None, T)
            cat = lambda x, y: jnp.concatenate([x, y[-1:]], 0).swapaxes(0, 1)
            return dict(pos=cat(rec[0], nxt[0]), vel=cat(rec[1], nxt[1]), comm=cat(rec[2], nxt[2]),
                        mv=rec[3].swapaxes(0, 1), door=rec[4].swapaxes(0, 1), msg=msg, goal=st.goal), rng

        def joint(ep_pos, door):
            """[n,T,K]: listener on landmark k after step t while the speaker held door k at step t."""
            onl = jax.vmap(jax.vmap(on_landmarks))(ep_pos[:, 1:])
            return onl & (jax.nn.one_hot(door - 1, K) > 0)

        def evaluate1(params, rng, shuffle):
            ep, _ = rollout(params, rng, 0.0, 512, shuffle)
            ja = joint(ep["pos"], ep["door"])
            hit = jnp.take_along_axis(ja, ep["goal"][:, None, None], -1)[..., 0]
            onl = jax.vmap(jax.vmap(on_landmarks))(ep["pos"][:, 1:])
            reach = jnp.take_along_axis(onl, ep["goal"][:, None, None], -1)[..., 0]
            return jnp.stack([hit.any(-1).mean(), hit.sum(-1).mean(), reach.any(-1).mean()])

        def evaluate(params, rng):
            return jnp.concatenate([evaluate1(params, rng, False), evaluate1(params, rng, True)])

        def update(carry, it):
            params, tparams, opt, buf, rng = carry
            eps = eps_sched(it)
            ep, rng = rollout(params, rng, eps, NE)
            ja_tr = joint(ep["pos"], ep["door"])
            jstat = jnp.stack([ja_tr.any(-1).any(-1).mean(),
                               jnp.take_along_axis(ja_tr, ep["goal"][:, None, None], -1)[..., 0].any(-1).mean()])
            idx = (it * NE + jnp.arange(NE)) % BUF_EP
            buf = jax.tree.map(lambda b_, e: b_.at[idx].set(e), buf, ep)
            filled = jnp.minimum((it + 1) * NE, BUF_EP)
            rng, r1, r2, r4, r5, r6, r7 = jax.random.split(rng, 7)
            ei = jax.random.randint(r1, (B,), 0, filled)
            t = jax.random.randint(r2, (B,), 0, T)
            ar = jnp.arange(B)
            pos, vel, comm = buf["pos"][ei], buf["vel"][ei], buf["comm"][ei]
            g0, msg0, mv, door = buf["goal"][ei], buf["msg"][ei], buf["mv"][ei, t], buf["door"][ei, t]
            ja = joint(pos, buf["door"][ei])                                         # [B,T,K]
            later = (jnp.arange(T)[None, :, None] >= t[:, None, None]) & ja
            anyk = later.any(-1)
            ach = jnp.argmax(later[ar, jnp.argmax(anyk, 1)], -1)
            rel = (jax.random.uniform(r4, (B,)) < a.ratio) & anyk.any(1) & (code > 0)
            goal = jnp.where(rel, ach, g0)
            msg = jnp.where(rel & ((code == 2) | (((code == 4) | (code == 5)) & (t > 0))), speak(params, goal, r5, eps), msg0)
            msg = jnp.where(code == 3, speak(params, goal, r5, 0.0), msg)
            msg = jnp.where(rel & (code == 7), speak(params, goal, r5, 0.0), msg)   # chr: relabeled samples only, noiseless
            moh = jax.nn.one_hot(msg, V)
            regen = (rel & ((code == 2) | (code == 7) | (((code == 4) | (code == 5)) & (t > 0)))) | (code == 3)
            c_t = jnp.where(regen[:, None], jnp.where(t[:, None] > 0, moh, 0.0), comm[ar, t])
            c_t1 = jnp.where(regen[:, None], moh, comm[ar, t + 1])
            o0 = jax.vmap(obs_from)(pos[ar, t], vel[ar, t], c_t, goal)
            o1 = jax.vmap(obs_from)(pos[ar, t + 1], vel[ar, t + 1], c_t1, goal)
            r = jnp.take_along_axis(ja[ar, t], goal[:, None], -1)[:, 0].astype(jnp.float32)
            if a.reward == "dense":
                r = r - jnp.sum((pos[ar, t + 1, 1] - pos[ar, t + 1, 2 + goal]) ** 2, -1)
            done = (t + 1 == T).astype(jnp.float32)
            qn = net.apply(tparams, o1)
            # posterior-reward replay for the listener (codes 4, 5)
            gm = jnp.argmax(net.apply(params, jax.vmap(msg_obs)(jnp.arange(K)))[:, 5:5 + V], -1)
            ed = 0.0 if a.post_chan == "deploy" else eps                           # deployed speaker is greedy
            pm = (1 - ed) * jax.nn.one_hot(gm, V) + ed / V + 1e-6                  # pi_s(m | k), goals x words
            post = pm[:, msg].T
            post = post / post.sum(-1, keepdims=True)                              # [B,K] p(k | replayed message)
            post = jnp.where(t[:, None] > 0, post, 1.0 / K)                         # before receipt: the goal prior
            so_all = jax.vmap(lambda k: jax.vmap(obs_from)(pos[ar, t], vel[ar, t], c_t, jnp.full((B,), k))[:, 0])(jnp.arange(K))
            dq = net.apply(params, so_all)[..., 8:]                                # [K,B,ND] speaker's door values per goal
            pdb = ((1 - eps) * jax.nn.one_hot(jnp.argmax(dq, -1), ND) + eps / ND).swapaxes(0, 1)   # behaviour door policy
            pd = ((1 - ed) * jax.nn.one_hot(jnp.argmax(dq, -1), ND) + ed / ND).swapaxes(0, 1)     # deployed, [B,K,ND]
            onl1 = jax.vmap(on_landmarks)(pos[ar, t + 1]).astype(jnp.float32)       # [B,K] listener on k after step t
            hold_k = jnp.take_along_axis(pd, (jnp.arange(K) + 1)[None, :, None], -1)[..., 0]   # pi_door(hold k | s, k)
            r_exact = jnp.sum(post * onl1 * hold_k, -1)
            wk = pd[ar, :, door] / pdb[ar, g0, door][:, None]                      # [B,K] deployed pi(d|s,k) / behaviour pi(d|s,g)
            rk = onl1 * (jax.nn.one_hot(door - 1, K))                               # reward for goal k with the logged door
            W = jnp.sum(post * wk, -1)                                              # self-normalised weight
            r_is = jnp.sum(post * wk * rk, -1) / jnp.maximum(W, 1e-8)
            if a.reward == "dense":
                dk = -jnp.sum((pos[ar, t + 1, 1][:, None] - pos[ar, t + 1, 2:]) ** 2, -1)
                r_exact, r_is = r_exact + jnp.sum(post * dk, -1), r_is + jnp.sum(post * wk * dk, -1) / jnp.maximum(W, 1e-8)
            r_l = jnp.where(code == 4, r_exact, jnp.where(code == 5, r_is, r))
            lw = jnp.where(code == 5, W, 1.0)                                       # weighted regression (post_is)
            y_l = r_l + (1 - done) * GAMMA * qn[:, 1, :5].max(-1)
            if code == 6:   # all-message replay with the exact expectation over the speaker's deployed door action
                PJ = pm / K                                                         # joint p(k, m), goals x words
                pmarg = PJ.sum(0) / PJ.sum()
                postm = (PJ / PJ.sum(0, keepdims=True)).T                           # words x goals: p(k | m)
                eyeV = jnp.eye(V)
                lo = lambda P_, V_, cm: jax.vmap(obs_from)(P_, V_, cm, g0)[:, 1]
                o0_all = jax.vmap(lambda w: lo(pos[ar, t], vel[ar, t], jnp.where(t[:, None] > 0, jnp.broadcast_to(w, (B, V)), 0.0)))(eyeV)
                o1_all = jax.vmap(lambda w: lo(pos[ar, t + 1], vel[ar, t + 1], jnp.broadcast_to(w, (B, V))))(eyeV)
                v1_all = net.apply(tparams, o1_all)[..., :5].max(-1)                # V x B
                rk_exp = onl1 * hold_k                                              # B x K: expected reward for goal k
                y_all = postm @ rk_exp.T + (1 - done)[None] * GAMMA * v1_all
                y0 = rk_exp.mean(-1) + (1 - done) * GAMMA * (pmarg[:, None] * v1_all).sum(0)
                y_all = jnp.where((t == 0)[None], y0[None], y_all)
                w_all = jnp.where((t == 0)[None], 1.0 / V, pmarg[:, None])
            y_d = r + (1 - done) * GAMMA * qn[:, 0, 8:].max(-1)
            # grounded message learning on the goal-blind listener (any key, logged message)
            kk = jax.random.randint(r6, (B,), 0, K)
            onl = jax.vmap(jax.vmap(on_landmarks))(pos[:, 1:])
            ys = jnp.take_along_axis(onl, kk[:, None, None], -1)[..., 0].any(-1).astype(jnp.float32)

            def loss_fn(pp):
                q = net.apply(pp, o0)
                ql = jnp.take_along_axis(q[:, 1, :5], mv[:, None], -1)[:, 0]
                qd = jnp.take_along_axis(q[:, 0, 8:], door[:, None], -1)[:, 0]
                qs = jnp.take_along_axis(net.apply(pp, jax.vmap(msg_obs)(kk))[:, 5:5 + V], msg0[:, None], -1)[:, 0]
                pi = jax.nn.softmax(net.apply(pp, jax.vmap(msg_obs)(jnp.arange(K)))[:, 5:5 + V] / 0.1, -1)
                H = lambda x: -jnp.sum(x * jnp.log(x + 1e-8), -1)
                ps = -(H(pi.mean(0)) - H(pi).mean())
                tdl = jnp.sum(lw * (ql - y_l) ** 2) / jnp.maximum(lw.sum(), 1e-6)
                if code == 6:
                    qa = jnp.take_along_axis(net.apply(pp, o0_all)[..., :5], jnp.broadcast_to(mv[None, :, None], (V, B, 1)), -1)[..., 0]
                    tdl = jnp.sum(w_all * (qa - y_all) ** 2) / B
                return (tdl + jnp.mean((qd - y_d) ** 2) + jnp.mean((qs - ys) ** 2)
                        + a.ps * ps)

            learn = (it + 1) * NE * T > LEARN_START
            g = jax.grad(loss_fn)(params)
            upd, opt2 = tx.update(g, opt, params)
            params = jax.tree.map(lambda x, y_: jnp.where(learn, x, y_), optax.apply_updates(params, upd), params)
            opt = jax.tree.map(lambda x, y_: jnp.where(learn, x, y_), opt2, opt)
            tparams = jax.tree.map(lambda x, y_: jnp.where(it % TARGET_EVERY == 0, x, y_), params, tparams)
            ev = jax.lax.cond(it % (NU // 20) == 0, lambda: evaluate(params, r7), lambda: jnp.zeros(6))
            return (params, tparams, opt, buf, rng), (ev, jstat)

        (params, *_), (evs, js) = jax.lax.scan(update, (params, params, opt, buf, rng), jnp.arange(NU))
        rng, re = jax.random.split(rng)
        return evs[:: NU // 20], js.reshape(20, -1, 2).mean(1), evaluate(params, re)

    return train


if __name__ == "__main__":
    t0 = time.time()
    res = {"args": vars(a), "methods": {}}
    for m in a.methods.split(","):
        rngs = jax.random.split(jax.random.PRNGKey(a.seed), a.seeds)
        curve, jc, final = jax.block_until_ready(jax.jit(jax.vmap(make_train(CODE[m])))(rngs))
        res["methods"][m] = dict(curve=curve.tolist(), joint_act_train=jc.tolist(), final=final.tolist(),
                                 cols=["success", "joint_steps", "listener_reached", "success_shuf", "steps_shuf", "reached_shuf"])
        se = lambda x: x.std() / a.seeds ** .5
        fs = final[:, 0]
        print(f"{m:11s} success(joint act) {fs.mean():.3f} ± {se(fs):.3f} | joint steps {final[:, 1].mean():.2f} | "
              f"listener reached goal {final[:, 2].mean():.3f} | msg-use {(fs - final[:, 3]).mean():.3f} ± "
              f"{se(fs - final[:, 3]):.3f} | train joint-act any/true {jc[..., 0].mean():.3f}/{jc[..., 1].mean():.3f} | "
              f"AUC {curve[..., 0].mean():.3f} ({time.time() - t0:.0f}s)", flush=True)
    json.dump(res, open(a.out, "w"))
