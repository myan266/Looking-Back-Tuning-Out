"""Continuous speaker-listener: JaxMARL MPE_simple_speaker_listener_v4 with action_type="Continuous".

The speaker emits a continuous message m in [0,1]^3 (the env writes it directly into the communication channel),
held for the episode; the listener emits a continuous action in [0,1]^5 (env force = [a2-a1, a4-a3] * accel).
The protocol is learned from scratch: nothing assigns meanings to message vectors.

Listener: TD3 (twin critics, target policy smoothing, delayed actor updates, soft targets).
Speaker: deterministic message actor pi_s(goal) trained through a message critic Q_s(goal, m) that regresses the
outcome of the goal-blind listener after hearing m, for a random landmark k (valid hindsight for the speaker),
plus a positive-signalling term that keeps the three goal messages apart.
Relabeling (ratio): none / naive (keep logged message) / consistent (regenerate m' = pi_s(k') + exploration noise).
post_all: all-message replay. The deployed speaker is deterministic, so the messages it sends are the K vectors
mu_k = pi_s(k) and the posterior given mu_k is the set of goals that share it; every critic and actor update is taken
for all K deployed messages with their posterior-weighted rewards (no relabeling, no hindsight goal).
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
p.add_argument("--grad_steps", type=int, default=8, help="gradient steps per 500 env steps")
p.add_argument("--hidden", type=int, default=128)
p.add_argument("--spk_hidden", type=int, default=64, help="speaker actor/critic width (match --hidden for the same architecture)")
p.add_argument("--match_noise", type=int, default=0, help="1: the listener explores with the speaker's annealed Gaussian noise")
p.add_argument("--oracle_msg", action="store_true", help="sanity check: speaker sends one-hot(goal)")
p.add_argument("--methods", default="none,naive,consistent")
p.add_argument("--sm_lr", type=float, default=0.01, help="smodel: step size of the per-goal running median/mean of logged messages")
p.add_argument("--out", default="results/sl_cont.json")
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

env = jaxmarl.make("MPE_simple_speaker_listener_v4", action_type="Continuous")
T, K, V = env.max_steps, 3, 3
NE, B, GAMMA = 20, 128, 0.9
NU = int(a.timesteps // (NE * T))
BUF_EP = int(1e5 // T)
LEARN_START = 10000
TAU, POL_NOISE, NOISE_CLIP, ACT_NOISE = 0.005, 0.1, 0.25, 0.1
CODE = {"none": 0, "naive": 1, "consistent": 2, "canon_rel": 3, "canon": 4, "smodel": 5, "smodel_rel": 6, "smean": 7, "post_all": 8}


class MLP(nn.Module):
    out: int
    hidden: int
    sigmoid: bool = False

    @nn.compact
    def __call__(self, x):
        x = nn.relu(nn.Dense(self.hidden)(x))
        x = nn.relu(nn.Dense(self.hidden)(x))
        x = nn.Dense(self.out)(x)
        return nn.sigmoid(x) if self.sigmoid else x


actor = MLP(5, a.hidden, True)
critic = MLP(1, a.hidden)
s_actor = MLP(V, a.spk_hidden, True)
s_critic = MLP(1, a.spk_hidden)


def colour(g):
    return jnp.full((3,), 0.15).at[g].set(0.65)


def lobs(pos, vel, comm):
    return jnp.concatenate([vel, (pos[2:] - pos[1]).ravel(), comm])          # 11


def reward(pos, goal):
    d2 = jnp.sum((pos[1] - pos[2 + goal]) ** 2)
    return -d2 if a.reward == "dense" else (d2 < a.radius ** 2).astype(jnp.float32)


def make_train(code):
    def train(rng):
        ks = jax.random.split(rng, 6)
        rng = ks[0]
        pa = actor.init(ks[1], jnp.zeros((1, 11)))
        pc = jax.vmap(lambda k: critic.init(k, jnp.zeros((1, 16))))(jax.random.split(ks[2], 2))   # twin critics
        psa = s_actor.init(ks[3], jnp.zeros((1, 3)))
        psc = s_critic.init(ks[4], jnp.zeros((1, 6)))
        opt_a, opt_c, opt_s = optax.adam(1e-3), optax.adam(1e-3), optax.adam(1e-3)
        oa, oc, os_ = opt_a.init(pa), opt_c.init(pc), opt_s.init((psa, psc))
        P = dict(a=pa, c=pc, ta=pa, tc=pc, sa=psa, sc=psc)
        O = dict(a=oa, c=oc, s=os_)
        buf = dict(pos=jnp.zeros((BUF_EP, T + 1, 5, 2)), vel=jnp.zeros((BUF_EP, T + 1, 2)),
                   comm=jnp.zeros((BUF_EP, T + 1, 3)), act=jnp.zeros((BUF_EP, T, 5)),
                   msg=jnp.zeros((BUF_EP, V)), goal=jnp.zeros((BUF_EP,), jnp.int32))
        snoise = optax.linear_schedule(0.3, 0.05, 0.1 * NU)

        def message(psa, goal, rng, sig):
            if a.oracle_msg:
                return jax.nn.one_hot(goal, V)
            m = s_actor.apply(psa, jax.vmap(colour)(goal))
            return jnp.clip(m + sig * jax.random.normal(rng, m.shape), 0, 1)

        def rollout(P, rng, sig, n, explore=True, shuffle=False):
            rng, rr, rm = jax.random.split(rng, 3)
            _, st = jax.vmap(env.reset)(jax.random.split(rr, n))
            msg = message(P["sa"], st.goal, rm, sig if explore else 0.0)

            def body(carry, _):
                st, rng = carry
                rng, rn, rs = jax.random.split(rng, 3)
                cm = jnp.roll(st.c[:, 0], 1, 0) if shuffle else st.c[:, 0]
                o = jax.vmap(lobs)(st.p_pos, st.p_vel[:, 1], cm)
                act = actor.apply(P["a"], o)
                if explore:
                    act = jnp.clip(act + (sig if a.match_noise else ACT_NOISE) * jax.random.normal(rn, act.shape), 0, 1)
                _, st2, _, _, _ = jax.vmap(env.step_env)(jax.random.split(rs, n), st,
                                                         {"speaker_0": msg, "listener_0": act})
                return (st2, rng), ((st.p_pos, st.p_vel[:, 1], st.c[:, 0], act), (st2.p_pos, st2.p_vel[:, 1], st2.c[:, 0]))

            (_, rng), (rec, nxt) = jax.lax.scan(body, (st, rng), None, T)
            cat = lambda x, y: jnp.concatenate([x, y[-1:]], 0).swapaxes(0, 1)
            return dict(pos=cat(rec[0], nxt[0]), vel=cat(rec[1], nxt[1]), comm=cat(rec[2], nxt[2]),
                        act=rec[3].swapaxes(0, 1), msg=msg, goal=st.goal), rng

        def evaluate1(P, rng, shuffle):
            ep, _ = rollout(P, rng, 0.0, 512, False, shuffle)
            r = jax.vmap(lambda Ps, g: jax.vmap(lambda x: -jnp.sum((x[1] - x[2 + g]) ** 2))(Ps[1:]))(ep["pos"], ep["goal"])
            d = jnp.linalg.norm(ep["pos"][:, -1, 1] - ep["pos"][jnp.arange(512), -1, 2 + ep["goal"]], axis=-1)
            return jnp.stack([2 * r.sum(1).mean(), (d < a.radius).mean()])     # JaxMARL return convention

        def evaluate(P, rng):
            m = s_actor.apply(P["sa"], jax.vmap(colour)(jnp.arange(K)))
            spread = jnp.mean(jnp.array([jnp.linalg.norm(m[i] - m[j]) for i in range(K) for j in range(i + 1, K)]))
            return jnp.concatenate([evaluate1(P, rng, False), evaluate1(P, rng, True), spread[None]])

        def grad_step(carry, k):
            P, O, rng, it, sig, filled, buf, med, avg = carry
            rng, r1, r2, r3, r4, r5, r6, r7 = jax.random.split(rng, 8)
            ei = jax.random.randint(r1, (B,), 0, filled)
            t = jax.random.randint(r2, (B,), 0, T)
            ar = jnp.arange(B)
            pos, vel, comm = buf["pos"][ei], buf["vel"][ei], buf["comm"][ei]
            g0, m0, act = buf["goal"][ei], buf["msg"][ei], buf["act"][ei, t]
            if a.reward == "sparse":   # on-target: first landmark reached after t
                dd = jnp.sum((pos[:, :, 2:] - pos[:, :, 1:2]) ** 2, -1)
                near = (dd < a.radius ** 2) & (jnp.arange(T + 1)[None, :, None] > t[:, None, None])
                anyk = near.any(-1)
                ach = jnp.argmax(near[ar, jnp.argmax(anyk, 1)], -1)
                avail = anyk.any(1)
            else:                      # nearest landmark at a future step
                fut = t + 1 + (jax.random.uniform(r3, (B,)) * (T - t)).astype(jnp.int32).clip(max=T - 1 - t)
                fp = pos[ar, fut]
                ach = jnp.argmin(jnp.sum((fp[:, 2:] - fp[:, 1:2]) ** 2, -1), -1)
                avail = jnp.ones(B, bool)
            rel = (jax.random.uniform(r4, (B,)) < a.ratio) & avail & (code > 0)
            goal = jnp.where(rel, ach, g0)
            # consistent: sampled message for the reward goal (with exploration noise); canon_rel: the speaker's noiseless
            # (most likely) message for the relabeled goal; canon: noiseless message for the reward goal on every sample
            regen = (rel & ((code == 2) | (code == 3) | (code == 6))) | (code == 4) | (code == 5) | (code == 7)
            m_new = message(P["sa"], goal, r5, jnp.where(code >= 3, 0.0, sig))
            # smodel(_rel): listener-side speaker model, the running per-goal median of logged messages (no speaker
            # access; robust to the clipped exploration noise); smean: running per-goal mean (biased by clipping)
            if code in (5, 6):
                m_new = med[goal]
            elif code == 7:
                m_new = avg[goal]
            c_t = jnp.where(regen[:, None], jnp.where(t[:, None] > 0, m_new, 0.0), comm[ar, t])
            c_t1 = jnp.where(regen[:, None], m_new, comm[ar, t + 1])
            o0 = jax.vmap(lobs)(pos[ar, t], vel[ar, t], c_t)
            o1 = jax.vmap(lobs)(pos[ar, t + 1], vel[ar, t + 1], c_t1)
            r = jax.vmap(reward)(pos[ar, t + 1], goal)
            done = (t + 1 == T).astype(jnp.float32)
            a1 = actor.apply(P["ta"], o1)
            a1 = jnp.clip(a1 + jnp.clip(POL_NOISE * jax.random.normal(r6, a1.shape), -NOISE_CLIP, NOISE_CLIP), 0, 1)
            q1 = jax.vmap(lambda pc_: critic.apply(pc_, jnp.concatenate([o1, a1], -1))[:, 0])(P["tc"]).min(0)
            y = r + (1 - done) * GAMMA * q1

            if code == 8:
                ks = jnp.arange(K)
                mu = jax.nn.one_hot(ks, V) if a.oracle_msg else s_actor.apply(P["sa"], jax.vmap(colour)(ks))   # [K,V]
                same = (jnp.abs(mu[:, None] - mu[None]).max(-1) == 0).astype(jnp.float32)    # goals sharing a message
                post = same / same.sum(-1, keepdims=True)                                     # p(k' | mu_k)  [K,K]
                live = (t > 0)[:, None].astype(jnp.float32)
                o0 = jax.vmap(lambda m: jax.vmap(lobs)(pos[ar, t], vel[ar, t], m[None] * live))(mu)          # [K,B,11]
                o1 = jax.vmap(lambda m: jax.vmap(lobs)(pos[ar, t + 1], vel[ar, t + 1], jnp.broadcast_to(m, (B, V))))(mu)
                r_all = jax.vmap(lambda k: jax.vmap(reward, in_axes=(0, None))(pos[ar, t + 1], k))(ks)     # [K',B]
                a1 = actor.apply(P["ta"], o1)
                a1 = jnp.clip(a1 + jnp.clip(POL_NOISE * jax.random.normal(r6, a1.shape), -NOISE_CLIP, NOISE_CLIP), 0, 1)
                q1 = jax.vmap(lambda pc_: critic.apply(pc_, jnp.concatenate([o1, a1], -1))[..., 0])(P["tc"]).min(0)
                y = post @ r_all + (1 - done) * GAMMA * q1                                    # [K,B]
                act = jnp.broadcast_to(act, (K, B, 5))

            def c_loss(pc):
                q = jax.vmap(lambda pc_: critic.apply(pc_, jnp.concatenate([o0, act], -1))[..., 0])(pc)
                return jnp.mean((q - y[None]) ** 2)

            gc = jax.grad(c_loss)(P["c"])
            uc, O_c = opt_c.update(gc, O["c"], P["c"])
            pc_new = optax.apply_updates(P["c"], uc)

            def a_loss(pa):
                q = critic.apply(jax.tree.map(lambda x: x[0], pc_new), jnp.concatenate([o0, actor.apply(pa, o0)], -1))
                return -q.mean()

            ga = jax.grad(a_loss)(P["a"])
            ua, O_a = opt_a.update(ga, O["a"], P["a"])
            delay = (k % 2) == 0
            pa_new = jax.tree.map(lambda n, o: jnp.where(delay, n, o), optax.apply_updates(P["a"], ua), P["a"])
            O_a = jax.tree.map(lambda n, o: jnp.where(delay, n, o), O_a, O["a"])
            # speaker: message critic on the goal-blind listener's outcomes, actor through it, positive signalling
            kk = jax.random.randint(r7, (B,), 0, K)
            dk = jnp.sum((pos[:, 1:, 1] - pos[ar, 1:, 2 + kk]) ** 2, -1)
            ys = (dk < a.radius ** 2).any(-1).astype(jnp.float32) if a.reward == "sparse" else -dk.mean(-1)

            def s_loss(sp):
                sa, sc = sp
                qs = s_critic.apply(sc, jnp.concatenate([jax.vmap(colour)(kk), m0], -1))[:, 0]
                lc = jnp.mean((qs - ys) ** 2)
                mk = s_actor.apply(sa, jax.vmap(colour)(jnp.arange(K)))
                qa = s_critic.apply(jax.lax.stop_gradient(sc), jnp.concatenate([jax.vmap(colour)(jnp.arange(K)), mk], -1))
                spread = sum(jnp.linalg.norm(mk[i] - mk[j] + 1e-8) for i in range(K) for j in range(i + 1, K)) / 3
                return lc - qa.mean() - a.ps * spread

            gs = jax.grad(s_loss)((P["sa"], P["sc"]))
            us, O_s = opt_s.update(gs, O["s"], (P["sa"], P["sc"]))
            sa_new, sc_new = optax.apply_updates((P["sa"], P["sc"]), us)
            learn = it * NE * T > LEARN_START
            keep = lambda n, o: jax.tree.map(lambda x, y_: jnp.where(learn, x, y_), n, o)
            P2 = dict(a=keep(pa_new, P["a"]), c=keep(pc_new, P["c"]), sa=keep(sa_new, P["sa"]), sc=keep(sc_new, P["sc"]))
            P2["ta"] = jax.tree.map(lambda t_, s_: jnp.where(learn & delay, (1 - TAU) * t_ + TAU * s_, t_), P["ta"], P2["a"])
            P2["tc"] = jax.tree.map(lambda t_, s_: jnp.where(learn, (1 - TAU) * t_ + TAU * s_, t_), P["tc"], P2["c"])
            O2 = dict(a=keep(O_a, O["a"]), c=keep(O_c, O["c"]), s=keep(O_s, O["s"]))
            return (P2, O2, rng, it, sig, filled, buf, med, avg), None

        def update(carry, it):
            P, O, buf, rng, med, avg = carry
            sig = snoise(it)
            ep, rng = rollout(P, rng, sig, NE)
            oh = jax.nn.one_hot(ep["goal"], K)                                   # NE x K
            cnt = oh.sum(0)[:, None]
            sgn = jnp.sign(ep["msg"][None] - med[:, None])                       # K x NE x V
            med = med + a.sm_lr * jnp.where(cnt > 0, (oh.T[:, :, None] * sgn).sum(1) / jnp.maximum(cnt, 1), 0.0)
            avg = avg + a.sm_lr * jnp.where(cnt > 0, (oh.T @ ep["msg"]) / jnp.maximum(cnt, 1) - avg, 0.0)
            idx = (it * NE + jnp.arange(NE)) % BUF_EP
            buf = jax.tree.map(lambda b_, e: b_.at[idx].set(e), buf, ep)
            filled = jnp.minimum((it + 1) * NE, BUF_EP)
            (P, O, rng, *_), _ = jax.lax.scan(grad_step, (P, O, rng, it, sig, filled, buf, med, avg), jnp.arange(a.grad_steps))
            rng, re = jax.random.split(rng)
            ev = jax.lax.cond(it % (NU // 20) == 0, lambda: evaluate(P, re), lambda: jnp.zeros(5))
            return (P, O, buf, rng, med, avg), ev

        (P, *_), evs = jax.lax.scan(update, (P, O, buf, rng, jnp.full((K, V), 0.5), jnp.full((K, V), 0.5)), jnp.arange(NU))
        rng, re = jax.random.split(rng)
        return evs[:: NU // 20], evaluate(P, re)

    return train


if __name__ == "__main__":
    t0 = time.time()
    res = {"args": vars(a), "methods": {}}
    for m in a.methods.split(","):
        rngs = jax.random.split(jax.random.PRNGKey(a.seed), a.seeds)
        curve, final = jax.block_until_ready(jax.jit(jax.vmap(make_train(CODE[m])))(rngs))
        res["methods"][m] = dict(curve=curve.tolist(), final=final.tolist(),
                                 cols=["return", "success", "return_shuf", "success_shuf", "msg_spread"])
        se = lambda x: x.std() / a.seeds ** .5
        fr, fs = final[:, 0], final[:, 1]
        print(f"{m:11s} return {fr.mean():7.2f} ± {se(fr):.2f} | success {fs.mean():.3f} ± {se(fs):.3f} | msg-use: "
              f"return gap {(fr - final[:, 2]).mean():6.2f} ± {se(fr - final[:, 2]):.2f}, success gap "
              f"{(fs - final[:, 3]).mean():.3f} | msg spread {final[:, 4].mean():.2f} | AUC {curve[..., 0].mean():.2f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    json.dump(res, open(a.out, "w"))
