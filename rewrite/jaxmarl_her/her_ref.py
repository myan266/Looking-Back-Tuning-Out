"""Two-way communication: JaxMARL MPE_simple_reference_v3 with hindsight relabeling.

Each agent i sees the colour of the OTHER agent's goal and the other's message, never its own goal.
It must (a) tell the other where to go and (b) go where the other tells it. Env action = move + 5 * say.

Per agent (shared network with agent one-hot, as in JaxMARL): 5 move-Q outputs trained by IQL TD on the
env's own per-agent reward (local_ratio .5), and 10 say-Q outputs, one message per episode, trained by
grounded hindsight regression on what the goal-blind partner did (valid for any landmark).

Relabeling (each agent's goal independently, prob ratio):
  none        no relabeling
  naive       relabel goals (and therefore the goal colours that appear in the partner's observation),
              keep the logged messages
  consistent  relabel goals and regenerate BOTH agents' messages under the relabeled goals
  post_all    all-message replay: every movement update is taken for every pair of goals and every pair of messages,
              weighted by their probability under the deployed (greedy) speakers; no relabeling, no hindsight goal
"""
import argparse, json, time
import jax, jax.numpy as jnp
import optax, flax.linen as nn
import jaxmarl

p = argparse.ArgumentParser()
p.add_argument("--seeds", type=int, default=8)
p.add_argument("--timesteps", type=float, default=1e7)
p.add_argument("--reward", default="dense", choices=["dense", "sparse"])
p.add_argument("--radius", type=float, default=0.1)
p.add_argument("--ratio", type=float, default=0.8)
p.add_argument("--layers", type=int, default=4)
p.add_argument("--hidden", type=int, default=64)
p.add_argument("--net", default="shared", choices=["shared", "separate"],
               help="separate: speaker and listener heads come from separate networks of the same architecture")
p.add_argument("--ps", type=float, default=0.1)
p.add_argument("--ontarget", action="store_true")
p.add_argument("--oracle_msg", action="store_true")
p.add_argument("--own_reward", action="store_true")
p.add_argument("--mixer", default="vdn", choices=["vdn", "iql"])
p.add_argument("--methods", default="none,naive,consistent")
p.add_argument("--out", default="results/ref.json")
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

env = jaxmarl.make("MPE_simple_reference_v3")
T = env.max_steps
NE, B, GAMMA, LR = 20, 32, 0.9, 0.005
NU = int(a.timesteps // (NE * T))
BUF_EP = int(1e5 // T)
LEARN_START, TARGET_EVERY = 10000, 200
OBS, NOUT, NA, V = 21 + 2, 15, 2, 10
LR_LOCAL = env.local_ratio
CODE = {"none": 0, "naive": 1, "consistent": 2, "canon": 3, "post_all": 4, "chr": 5}   # canon: noiseless messages for the reward goals, every sample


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
IDS = jnp.eye(2)


def colour(g):
    return jnp.full((3,), 0.25).at[g].set(0.75)


def obs_from(pos, vel, comm, goals):
    """Observations [2, 23] for one step. pos [5,2], vel [2,2], comm [2,10] (row = sender), goals [2]."""
    def one(i):
        o = 1 - i
        return jnp.concatenate([vel[i], (pos[2:] - pos[i]).ravel(), colour(goals[o]), comm[o], IDS[i]])
    return jnp.stack([one(0), one(1)])


def obs_i(pos, vel, i, gp, cp):
    """Agent i's observation with partner goal gp and partner message (one-hot or zero) cp."""
    return jnp.concatenate([vel[i], (pos[2:] - pos[i]).ravel(), colour(gp), cp, IDS[i]])


def speaker_obs(partner_goal, i):
    return jnp.concatenate([jnp.zeros(8), colour(partner_goal), jnp.zeros(10), IDS[i]])


def dists(pos, goals):
    return jnp.sqrt(jnp.sum((pos[:2] - pos[2 + goals]) ** 2, -1))          # [2] agent i to its own goal


def rewards(pos, goals):
    d = dists(pos, goals)
    v = -d if a.reward == "dense" else (d < a.radius).astype(jnp.float32)
    glob = v.mean()
    own = v[::-1]                       # agent i is rewarded for its partner reaching the partner's goal
    if a.own_reward:
        return v
    return glob * (1 - LR_LOCAL) + own * LR_LOCAL


def make_train(code):
    def train(rng):
        rng, r0 = jax.random.split(rng)
        params = net.init(r0, jnp.zeros((1, OBS)))
        tx = optax.chain(optax.clip_by_global_norm(25.0), optax.radam(optax.linear_schedule(LR, 1e-10, NU)))
        opt = tx.init(params)
        buf = dict(pos=jnp.zeros((BUF_EP, T + 1, 5, 2)), vel=jnp.zeros((BUF_EP, T + 1, 2, 2)),
                   comm=jnp.zeros((BUF_EP, T + 1, 2, V)), move=jnp.zeros((BUF_EP, T, 2), jnp.int32),
                   msg=jnp.zeros((BUF_EP, 2), jnp.int32), goal=jnp.zeros((BUF_EP, 2), jnp.int32))
        eps_sched = optax.linear_schedule(1.0, 0.05, 0.1 * NU)

        def speak(params, goals, rng, eps, n):
            so = jnp.stack([jax.vmap(speaker_obs, in_axes=(0, None))(goals[:, 1], 0),
                            jax.vmap(speaker_obs, in_axes=(0, None))(goals[:, 0], 1)], 1)   # [n,2,23]
            m = jnp.argmax(net.apply(params, so)[..., 5:], -1)
            if a.oracle_msg:
                return goals[:, ::-1]
            r1, r2 = jax.random.split(rng)
            return jnp.where(jax.random.uniform(r1, (n, 2)) < eps, jax.random.randint(r2, (n, 2), 0, V), m)

        def rollout(params, rng, eps, n, shuffle=False):
            rng, rr, rs_ = jax.random.split(rng, 3)
            _, st = jax.vmap(env.reset)(jax.random.split(rr, n))
            msg = speak(params, st.goal, rs_, eps, n)

            def step(carry, _):
                st, rng = carry
                rng, ra, re, rs = jax.random.split(rng, 4)
                cm = st.c
                if shuffle:
                    cm = jnp.roll(cm, 1, 0)
                o = jax.vmap(obs_from)(st.p_pos, st.p_vel[:, :2], cm, st.goal)
                mv = jnp.argmax(net.apply(params, o)[..., :5], -1)
                mv = jnp.where(jax.random.uniform(re, mv.shape) < eps, jax.random.randint(ra, mv.shape, 0, 5), mv)
                act = mv + 5 * msg
                _, st2, _, _, _ = jax.vmap(env.step_env)(jax.random.split(rs, n), st,
                                                         {"agent_0": act[:, 0], "agent_1": act[:, 1]})
                return (st2, rng), ((st.p_pos, st.p_vel[:, :2], st.c, mv), (st2.p_pos, st2.p_vel[:, :2], st2.c))

            (_, rng), (rec, nxt) = jax.lax.scan(step, (st, rng), None, T)
            cat = lambda x, y: jnp.concatenate([x, y[-1:]], 0).swapaxes(0, 1)
            return dict(pos=cat(rec[0], nxt[0]), vel=cat(rec[1], nxt[1]), comm=cat(rec[2], nxt[2]),
                        move=rec[3].swapaxes(0, 1), msg=msg, goal=st.goal), rng

        def evaluate1(params, rng, shuffle):
            ep, _ = rollout(params, rng, 0.0, 512, shuffle)
            d_env = jax.vmap(lambda P, g: jax.vmap(lambda x: -dists(x, g).mean())(P[1:]))(ep["pos"], ep["goal"])
            dT = jax.vmap(lambda P, g: dists(P[-1], g))(ep["pos"], ep["goal"])
            # JaxMARL return convention for the original (dense) reward: per-agent return x num_agents
            return jnp.stack([NA * d_env.sum(1).mean(), (dT < a.radius).all(-1).mean()])

        def evaluate(params, rng):
            so = jnp.stack([jax.vmap(speaker_obs, in_axes=(0, None))(jnp.arange(3), i) for i in range(2)])
            ms = jnp.argmax(net.apply(params, so)[..., 5:], -1)                              # [2,3]
            distinct = jax.vmap(lambda m: 1.0 + (m[1] != m[0]) + ((m[2] != m[0]) & (m[2] != m[1])))(ms).mean()
            return jnp.concatenate([evaluate1(params, rng, False), evaluate1(params, rng, True), distinct[None]])

        def update(carry, it):
            params, tparams, opt, buf, rng = carry
            eps = eps_sched(it)
            ep, rng = rollout(params, rng, eps, NE)
            idx = (it * NE + jnp.arange(NE)) % BUF_EP
            buf = jax.tree.map(lambda b_, e: b_.at[idx].set(e), buf, ep)
            filled = jnp.minimum((it + 1) * NE, BUF_EP)
            rng, r1, r2, r3, r4, r5, r6, r7 = jax.random.split(rng, 8)
            ei = jax.random.randint(r1, (B,), 0, filled)
            t = jax.random.randint(r2, (B,), 0, T)
            ar = jnp.arange(B)
            pos, vel, comm = buf["pos"][ei], buf["vel"][ei], buf["comm"][ei]
            g0, msg0, mv = buf["goal"][ei], buf["msg"][ei], buf["move"][ei, t]
            fut = t + 1 + (jax.random.uniform(r3, (B,)) * (T - t)).astype(jnp.int32).clip(max=T - 1 - t)
            # achieved goal of each agent: nearest landmark at the future step, or first landmark reached
            fp = pos[ar, fut]
            ach = jnp.argmin(jnp.sum((fp[:, None, 2:] - fp[:, :2, None]) ** 2, -1), -1)               # [B,2]
            rel = (jax.random.uniform(r4, (B, 2)) < a.ratio) & (code > 0)
            if a.ontarget:
                dd = jnp.sum((pos[:, :, None, 2:] - pos[:, :, :2, None]) ** 2, -1)                   # [B,T+1,2,3]
                near = (dd < a.radius ** 2) & (jnp.arange(T + 1)[None, :, None, None] > t[:, None, None, None])
                anyk = near.any(-1)                                                                  # [B,T+1,2]
                tf = jnp.argmax(anyk, 1)                                                             # [B,2]
                ach = jnp.argmax(near[ar[:, None], tf, jnp.arange(2)[None]], -1)
                rel = rel & anyk.any(1)
            goals = jnp.where(rel, ach, g0)
            # consistent: regenerate both messages under the relabeled goals (behaviour policy)
            m_new = speak(params, goals, r5, jnp.where((code == 3) | (code == 5), 0.0, eps), B)
            # chr: only a relabeled goal's message changes, to the speaker's noiseless word for it. Column i is the word
            # agent i sends about its partner's goal, so it changes when the partner's goal was relabeled.
            regen = (rel.any(-1, keepdims=True) & (code == 2)) | jnp.full((B, 1), code == 3) | (rel[:, ::-1] & (code == 5))
            msg = jnp.where(regen, m_new, msg0)
            msg_oh = jax.nn.one_hot(msg, V)
            c_t = jnp.where(regen[..., None], jnp.where(t[:, None, None] > 0, msg_oh, 0.0), comm[ar, t])
            c_t1 = jnp.where(regen[..., None], msg_oh, comm[ar, t + 1])
            o0 = jax.vmap(obs_from)(pos[ar, t], vel[ar, t], c_t, goals)
            o1 = jax.vmap(obs_from)(pos[ar, t + 1], vel[ar, t + 1], c_t1, goals)
            r = jax.vmap(rewards)(pos[ar, t + 1], goals)                                             # [B,2]
            done = (t + 1 == T).astype(jnp.float32)[:, None]
            y = r + (1 - done) * GAMMA * net.apply(tparams, o1)[..., :5].max(-1)
            # grounded speaker hindsight: agent i's message informs partner o; any landmark k; partner is goal-blind
            kk = jax.random.randint(r6, (B, 2), 0, 3)                       # kk[:, i] = landmark for i's partner
            part = jnp.array([1, 0])
            dk = jnp.sqrt(jnp.sum((pos[:, 1:, part][:, :, :, None] - pos[:, 1:, 2:][:, :, None]) ** 2, -1))  # [B,T,2,3]
            dk = jnp.take_along_axis(dk, kk[:, None, :, None], -1)[..., 0]                            # [B,T,2]
            ys = -dk.mean(1) if a.reward == "dense" else (dk < a.radius).any(1).astype(jnp.float32)
            sok = jnp.stack([jax.vmap(speaker_obs, in_axes=(0, None))(kk[:, i], i) for i in range(2)], 1)

            if code == 4:
                # all-message replay. Agent 0 sees (g1, m1), agent 1 sees (g0, m0); m_i is agent i's deployed message
                # about its partner's goal. Joint weight of (g0, g1, m0, m1) under the deployed channel.
                so3 = jnp.stack([jax.vmap(speaker_obs, in_axes=(0, None))(jnp.arange(3), i) for i in range(2)])
                ms = jnp.argmax(net.apply(params, so3)[..., 5:], -1)                                  # [2,3]
                if a.oracle_msg:
                    ms = jnp.tile(jnp.arange(3), (2, 1))
                J = jax.nn.one_hot(ms, V) / 3 + 1e-6
                J = J / J.sum((1, 2), keepdims=True)                                                   # J[i, g, m]
                W = J[1][:, None, None, :] * J[0][None, :, :, None]   # [g0, g1, m0, m1]: J1[g0, m1] J0[g1, m0]
                eyeV, ks = jnp.eye(V), jnp.arange(3)
                live = (t > 0)[:, None].astype(jnp.float32)

                def tbl(P_, V_, i, cmask):   # [3 (partner goal), V (partner message), B, OBS]
                    return jax.vmap(lambda g: jax.vmap(lambda m: jax.vmap(
                        lambda p_, v_, c_: obs_i(p_, v_, i, g, m * c_))(P_, V_, cmask))(eyeV))(ks)
                ot = [tbl(pos[ar, t], vel[ar, t], i, live) for i in range(2)]
                on = [tbl(pos[ar, t + 1], vel[ar, t + 1], i, jnp.ones((B, 1))) for i in range(2)]
                Vn = [net.apply(tparams, on[i])[..., :5].max(-1) for i in range(2)]                    # [3,V,B]
                GG = jnp.stack(jnp.meshgrid(ks, ks, indexing="ij"), -1).reshape(9, 2)                  # (g0, g1)
                RA = jax.vmap(lambda P_: jax.vmap(lambda gg: rewards(P_, gg))(GG))(pos[ar, t + 1])     # [B,9,2]
                RA = RA.reshape(B, 3, 3, 2).transpose(1, 2, 0, 3)                                      # [g0,g1,B,2]
                nd = (1 - done[:, 0])
                # broadcast to [g0, g1, m0, m1, B]
                V0 = Vn[0][None, :, None, :, :]
                V1 = Vn[1][:, None, :, None, :]
                Y0 = RA[:, :, None, None, :, 0] + nd * GAMMA * V0
                Y1 = RA[:, :, None, None, :, 1] + nd * GAMMA * V1
                Wb = W[..., None]

            def loss_fn(pp):
                q = net.apply(pp, o0)[..., :5]
                qa = jnp.take_along_axis(q, mv[..., None], -1)[..., 0]
                qs = jnp.take_along_axis(net.apply(pp, sok)[..., 5:], msg0[..., None], -1)[..., 0]
                so3 = jnp.stack([jax.vmap(speaker_obs, in_axes=(0, None))(jnp.arange(3), i) for i in range(2)])
                pi = jax.nn.softmax(net.apply(pp, so3)[..., 5:] / 0.1, -1)                        # [2,3,V]
                H = lambda x: -jnp.sum(x * jnp.log(x + 1e-8), -1)
                ps = -(H(pi.mean(1)) - H(pi).mean(1)).sum()
                if a.mixer == "vdn":   # JaxMARL VDN: team reward = sum of agent rewards, Q_tot = sum of agent Qs
                    yv = r.sum(-1) + (1 - done[:, 0]) * GAMMA * net.apply(tparams, o1)[..., :5].max(-1).sum(-1)
                    move_loss = jnp.mean((qa.sum(-1) - yv) ** 2)
                else:
                    move_loss = jnp.mean(jnp.sum((qa - y) ** 2, -1))
                if code == 4:
                    qt = [jnp.take_along_axis(net.apply(pp, ot[i])[..., :5],
                                              jnp.broadcast_to(mv[None, None, :, i, None], (3, V, B, 1)), -1)[..., 0]
                          for i in range(2)]                                                         # [3,V,B]
                    Q0 = qt[0][None, :, None, :, :]
                    Q1 = qt[1][:, None, :, None, :]
                    if a.mixer == "vdn":
                        move_loss = jnp.sum(Wb * (Q0 + Q1 - Y0 - Y1) ** 2) / B
                    else:
                        move_loss = jnp.sum(Wb * ((Q0 - Y0) ** 2 + (Q1 - Y1) ** 2)) / B
                return move_loss + jnp.mean(jnp.sum((qs - ys) ** 2, -1)) + a.ps * ps

            learn = (it + 1) * NE * T > LEARN_START
            g = jax.grad(loss_fn)(params)
            upd, opt2 = tx.update(g, opt, params)
            params = jax.tree.map(lambda x, y_: jnp.where(learn, x, y_), optax.apply_updates(params, upd), params)
            opt = jax.tree.map(lambda x, y_: jnp.where(learn, x, y_), opt2, opt)
            tparams = jax.tree.map(lambda x, y_: jnp.where(it % TARGET_EVERY == 0, x, y_), params, tparams)
            ev = jax.lax.cond(it % (NU // 20) == 0, lambda: evaluate(params, r7), lambda: jnp.zeros(5))
            return (params, tparams, opt, buf, rng), ev

        (params, *_), evs = jax.lax.scan(update, (params, params, opt, buf, rng), jnp.arange(NU))
        rng, re = jax.random.split(rng)
        return evs[:: NU // 20], evaluate(params, re)

    return train


if __name__ == "__main__":
    t0 = time.time()
    res = {"args": vars(a), "methods": {}}
    for m in a.methods.split(","):
        rngs = jax.random.split(jax.random.PRNGKey(a.seed), a.seeds)
        curve, final = jax.block_until_ready(jax.jit(jax.vmap(make_train(CODE[m])))(rngs))
        res["methods"][m] = dict(curve=curve.tolist(), final=final.tolist(),
                                 cols=["return", "success", "return_shuffled", "success_shuffled", "distinct_msgs"])
        se = lambda x: x.std() / a.seeds ** .5
        fr, fs, frs, fss = final[:, 0], final[:, 1], final[:, 2], final[:, 3]
        print(f"{m:11s} return {fr.mean():7.2f} ± {se(fr):.2f} | success(both) {fs.mean():.3f} ± {se(fs):.3f} | "
              f"msg-use: return gap {(fr - frs).mean():6.2f} ± {se(fr - frs):.2f}, success gap {(fs - fss).mean():.3f} | "
              f"distinct {final[:, 4].mean():.2f} | AUC {curve[..., 0].mean():.2f} ({time.time() - t0:.0f}s)", flush=True)
    json.dump(res, open(a.out, "w"))
