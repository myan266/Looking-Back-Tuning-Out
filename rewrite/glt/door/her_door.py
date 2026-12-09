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

Additions, each off by default (--supervision, --navigator, --huber, --all_goal, --spare, defined as in
chr_reference_task/her_ref.py, and --door_hold, which is new here). They port the no-teacher rule of
chr_attention_search: nothing pushes move or door values toward an action computed from positions or from the goal.
Evaluation also reports where the listener ends, how often the speaker holds the goal's door, and distinct words.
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
p.add_argument("--methods", default="none,naive,consistent")
p.add_argument("--out", default="results/door.json")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--supervision", type=float, default=0.0,
               help="weight of predicting the goal and the displacement to it from the listener's logged observation")
p.add_argument("--navigator", type=float, default=0.0,
               help="share of training episodes in which a scripted navigator steers the listener to a random landmark")
p.add_argument("--huber", action="store_true",
               help="twice the Huber loss on TD targets clipped to [0, 10] for moves and doors, instead of the squared loss")
p.add_argument("--all_goal", type=float, default=0.0,
               help="weight of TD of the recorded move under every goal's canonical word, with that goal's joint-act reward")
p.add_argument("--spare", type=float, default=0.0,
               help="weight of training the displacement head, under an unused word, toward a goal that shares its word")
p.add_argument("--decode", type=float, default=0.0,
               help="weight of training the displacement head toward the landmark the logged word names now: the "
                    "lowest-index goal with that canonical word, or for an unused word the goal reserved for it")
p.add_argument("--decode_split", action="store_true",
               help="average the decode term separately over steps with a used word and steps with an unused word")
p.add_argument("--owner_td", action="store_true",
               help="the listener's TD terms count only goals that are the lowest-index user of their canonical word")
p.add_argument("--door_hold", type=float, default=0.0,
               help="share of training episodes in which the speaker holds one uniformly random door throughout")
a = p.parse_args()

env = jaxmarl.make("MPE_simple_speaker_listener_v4")
T, K, V, ND = env.max_steps, 3, 3, 4
NE, B, GAMMA, LR = 20, 32, 0.9, 0.005
NU = int(a.timesteps // (NE * T))
BUF_EP = int(1e5 // T)
LEARN_START, TARGET_EVERY = 10000, 200
OBS, NOUT = 11 + 2, 5 + V + ND
AUXILIARY = K + 2 if a.supervision > 0 or a.spare > 0 or a.decode > 0 else 0   # goal logits and a 2-d displacement
CODE = {"none": 0, "naive": 1, "consistent": 2, "canon": 3}   # canon: noiseless message for the reward goal, every sample


class QNetwork(nn.Module):
    action_dim: int
    hidden_size: int
    num_layers: int

    @nn.compact
    def __call__(self, x):
        for _ in range(1, self.num_layers - 1):
            x = nn.relu(nn.Dense(self.hidden_size)(x))
        return nn.Dense(self.action_dim)(x)


net = QNetwork(NOUT + AUXILIARY, a.hidden, a.layers)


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


def huber(gap):
    small = jnp.minimum(jnp.abs(gap), 1.0)
    return small * (jnp.abs(gap) - small / 2)


def spare_word_partners(words):
    """For the speaker's word per goal [K]: the goal each unused word is reserved for, and whether it has one.
    Goals that share their word with a lower-index goal are paired with unused words in index order."""
    goal_ids, word_ids = jnp.arange(K), jnp.arange(V)
    owners = jnp.argmax(words[:, None] == words[None, :], axis=1) == goal_ids
    used = (words[:, None] == word_ids[None, :]).any(0)
    waiting_rank = jnp.sum((goal_ids[None, :] < goal_ids[:, None]) & ~owners[None, :], axis=1)
    unused_rank = jnp.sum((word_ids[None, :] < word_ids[:, None]) & ~used[None, :], axis=1)
    pairing = ~used[:, None] & ~owners[None, :] & (unused_rank[:, None] == waiting_rank[None, :])
    return jnp.argmax(pairing, axis=1), pairing.any(1), used


def word_meanings(words):
    """For the speaker's word per goal [K]: the goal each word names now [V], and which goals own their word [K]."""
    partner, _, used = spare_word_partners(words)
    lowest_user = jnp.argmax(words[None, :] == jnp.arange(V)[:, None], axis=1)
    owners = jnp.argmax(words[:, None] == words[None, :], axis=1) == jnp.arange(K)
    return jnp.where(used, lowest_user, partner), owners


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

        def rollout(params, rng, eps, n, shuffle=False, navigator=0.0, door_hold=0.0):
            rng, rr, rs = jax.random.split(rng, 3)
            _, st = jax.vmap(env.reset)(jax.random.split(rr, n))
            msg = speak(params, st.goal, rs, eps)
            guided = jax.random.bernoulli(jax.random.fold_in(rs, 1), navigator, (n,))
            guide_goal = jax.random.randint(jax.random.fold_in(rs, 2), (n,), 0, K)
            door_held = jax.random.bernoulli(jax.random.fold_in(rs, 3), door_hold, (n,))
            held_door = jax.random.randint(jax.random.fold_in(rs, 4), (n,), 1, ND)

            def body(carry, _):
                st, rng = carry
                rng, ra, re, rd, rf, rs2 = jax.random.split(rng, 6)
                cm = jnp.roll(st.c[:, 0], 1, 0) if shuffle else st.c[:, 0]
                o = jax.vmap(obs_from)(st.p_pos, st.p_vel[:, 1], cm, st.goal)
                q = net.apply(params, o)
                mv = jnp.argmax(q[:, 1, :5], -1)
                mv = jnp.where(jax.random.uniform(re, mv.shape) < eps, jax.random.randint(ra, mv.shape, 0, 5), mv)
                delta = st.p_pos[jnp.arange(n), 2 + guide_goal] - st.p_pos[:, 1] - 0.3 * st.p_vel[:, 1]
                axis = jnp.argmax(jnp.abs(delta), axis=-1)
                mv = jnp.where(guided, 1 + 2 * axis + (delta[jnp.arange(n), axis] >= 0), mv)
                door = jnp.argmax(q[:, 0, 8:NOUT], -1)
                door = jnp.where(jax.random.uniform(rd, door.shape) < eps, jax.random.randint(rf, door.shape, 0, ND), door)
                door = jnp.where(door_held, held_door, door)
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
            ends_on_landmark = onl[:, -1].any(-1)
            goal_door = ep["door"] - 1 == ep["goal"][:, None]
            return jnp.stack([hit.any(-1).mean(), hit.sum(-1).mean(), reach.any(-1).mean(),
                              reach[:, -1].mean(), (ends_on_landmark & ~reach[:, -1]).mean(), (~ends_on_landmark).mean(),
                              goal_door.mean(), hit.sum() / jnp.maximum(reach.sum(), 1)])

        def evaluate(params, rng):
            words = jnp.argmax(net.apply(params, jax.vmap(msg_obs)(jnp.arange(K)))[:, 5:5 + V], -1)
            distinct = (jax.nn.one_hot(words, V).sum(0) > 0).sum().astype(jnp.float32)
            return jnp.concatenate([evaluate1(params, rng, False), evaluate1(params, rng, True), distinct[None]])

        def update(carry, it):
            params, tparams, opt, buf, rng = carry
            eps = eps_sched(it)
            ep, rng = rollout(params, rng, eps, NE, navigator=a.navigator, door_hold=a.door_hold)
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
            msg = jnp.where(rel & (code == 2), speak(params, goal, r5, eps), msg0)
            msg = jnp.where(code == 3, speak(params, goal, r5, 0.0), msg)
            moh = jax.nn.one_hot(msg, V)
            regen = (rel & (code == 2)) | (code == 3)
            c_t = jnp.where(regen[:, None], jnp.where(t[:, None] > 0, moh, 0.0), comm[ar, t])
            c_t1 = jnp.where(regen[:, None], moh, comm[ar, t + 1])
            o0 = jax.vmap(obs_from)(pos[ar, t], vel[ar, t], c_t, goal)
            o1 = jax.vmap(obs_from)(pos[ar, t + 1], vel[ar, t + 1], c_t1, goal)
            r = jnp.take_along_axis(ja[ar, t], goal[:, None], -1)[:, 0].astype(jnp.float32)
            if a.reward == "dense":
                r = r - jnp.sum((pos[ar, t + 1, 1] - pos[ar, t + 1, 2 + goal]) ** 2, -1)
            done = (t + 1 == T).astype(jnp.float32)
            qn = net.apply(tparams, o1)
            y_l = r + (1 - done) * GAMMA * qn[:, 1, :5].max(-1)
            y_d = r + (1 - done) * GAMMA * qn[:, 0, 8:NOUT].max(-1)
            # grounded message learning on the goal-blind listener (any key, logged message)
            kk = jax.random.randint(r6, (B,), 0, K)
            onl = jax.vmap(jax.vmap(on_landmarks))(pos[:, 1:])
            ys = jnp.take_along_axis(onl, kk[:, None, None], -1)[..., 0].any(-1).astype(jnp.float32)
            canonical = jnp.argmax(net.apply(params, jax.vmap(msg_obs)(jnp.arange(K)))[:, 5:5 + V], -1)
            active = (t > 0).astype(jnp.float32)

            def goal_view(goal_index):
                word = jnp.broadcast_to(jax.nn.one_hot(canonical[goal_index], V), (B, V))
                same_goal = jnp.full((B,), goal_index)
                current = jax.vmap(obs_from)(pos[ar, t], vel[ar, t], word * active[:, None], same_goal)[:, 1]
                after = jax.vmap(obs_from)(pos[ar, t + 1], vel[ar, t + 1], word, same_goal)[:, 1]
                target = ja[ar, t, goal_index] + (1 - done) * GAMMA * net.apply(tparams, after)[:, :5].max(-1)
                return current, jnp.clip(target, 0, 10)

            views, view_targets = jax.vmap(goal_view, out_axes=1)(jnp.arange(K))        # [B,K,OBS], [B,K]
            logged_listener_obs = jax.vmap(obs_from)(pos[ar, t], vel[ar, t], comm[ar, t], g0)[:, 1]
            to_landmarks = pos[ar, t, 2:] - pos[ar, t, 1:2]                             # [B,K,2]
            partner, has_partner, used = spare_word_partners(canonical)
            normal = active * used[msg0]
            spare = active * ~used[msg0] * has_partner[msg0]
            meaning, owners = word_meanings(canonical)
            owner_goal = owners if a.owner_td else jnp.ones((K,), bool)

            def auxiliary_losses(pp):
                predictions = net.apply(pp, logged_listener_obs)[:, NOUT:]
                semantic = optax.softmax_cross_entropy_with_integer_labels(predictions[:, :K], g0)
                offset_error = lambda goal: jnp.mean((predictions[:, K:] - to_landmarks[ar, goal]) ** 2, -1)
                supervised = jnp.sum(normal * (semantic + offset_error(g0))) / jnp.maximum(normal.sum(), 1)
                prepared = jnp.sum(spare * offset_error(partner[msg0])) / jnp.maximum(spare.sum(), 1)
                decode_error = offset_error(meaning[msg0])
                decoded = jnp.sum(active * decode_error) / jnp.maximum(active.sum(), 1)
                if a.decode_split:
                    unused = active * ~used[msg0]
                    decoded = (jnp.sum(normal * decode_error) / jnp.maximum(normal.sum(), 1)
                               + jnp.sum(unused * decode_error) / jnp.maximum(unused.sum(), 1))
                return a.supervision * supervised + a.spare * prepared + a.decode * decoded

            def loss_fn(pp):
                q = net.apply(pp, o0)
                ql = jnp.take_along_axis(q[:, 1, :5], mv[:, None], -1)[:, 0]
                qd = jnp.take_along_axis(q[:, 0, 8:NOUT], door[:, None], -1)[:, 0]
                qs = jnp.take_along_axis(net.apply(pp, jax.vmap(msg_obs)(kk))[:, 5:5 + V], msg0[:, None], -1)[:, 0]
                pi = jax.nn.softmax(net.apply(pp, jax.vmap(msg_obs)(jnp.arange(K)))[:, 5:5 + V] / 0.1, -1)
                H = lambda x: -jnp.sum(x * jnp.log(x + 1e-8), -1)
                ps = -(H(pi.mean(0)) - H(pi).mean())
                if a.huber:
                    td_loss = (jnp.mean(2 * owner_goal[goal] * huber(ql - jnp.clip(y_l, 0, 10)))
                               + jnp.mean(2 * huber(qd - jnp.clip(y_d, 0, 10))))
                else:
                    td_loss = jnp.mean((ql - y_l) ** 2) + jnp.mean((qd - y_d) ** 2)
                loss = td_loss + jnp.mean((qs - ys) ** 2) + a.ps * ps
                if a.all_goal > 0:
                    view_q = jnp.take_along_axis(net.apply(pp, views)[..., :5],
                                                 jnp.broadcast_to(mv[:, None, None], (B, K, 1)), -1)[..., 0]
                    view_error = owner_goal[None, :] * huber(view_q - view_targets)
                    loss = loss + a.all_goal * jnp.sum(view_error) / jnp.maximum(B * owner_goal.sum(), 1)
                if AUXILIARY:
                    loss = loss + auxiliary_losses(pp)
                return loss

            learn = (it + 1) * NE * T > LEARN_START
            g = jax.grad(loss_fn)(params)
            upd, opt2 = tx.update(g, opt, params)
            params = jax.tree.map(lambda x, y_: jnp.where(learn, x, y_), optax.apply_updates(params, upd), params)
            opt = jax.tree.map(lambda x, y_: jnp.where(learn, x, y_), opt2, opt)
            tparams = jax.tree.map(lambda x, y_: jnp.where(it % TARGET_EVERY == 0, x, y_), params, tparams)
            ev = jax.lax.cond(it % (NU // 20) == 0, lambda: evaluate(params, r7), lambda: jnp.zeros(17))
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
                                 cols=[name + suffix for suffix in ("", "_shuf") for name in (
                                     "success", "joint_steps", "listener_reached", "ends_at_goal", "ends_at_other",
                                     "ends_nowhere", "goal_door_share", "goal_door_while_at_goal")] + ["distinct_words"])
        se = lambda x: x.std() / a.seeds ** .5
        fs = final[:, 0]
        print(f"{m:11s} success(joint act) {fs.mean():.3f} ± {se(fs):.3f} | joint steps {final[:, 1].mean():.2f} | "
              f"listener reached goal {final[:, 2].mean():.3f} | msg-use {(fs - final[:, 8]).mean():.3f} ± "
              f"{se(fs - final[:, 8]):.3f} | train joint-act any/true {jc[..., 0].mean():.3f}/{jc[..., 1].mean():.3f} | "
              f"AUC {curve[..., 0].mean():.3f} ({time.time() - t0:.0f}s)\n"
              f"            listener ends at goal {final[:, 3].mean():.3f}, other landmark {final[:, 4].mean():.3f}, "
              f"nowhere {final[:, 5].mean():.3f} | goal door held: all steps {final[:, 6].mean():.3f}, while listener at goal "
              f"{final[:, 7].mean():.3f} | reached with shuffled messages {final[:, 10].mean():.3f} | "
              f"distinct words {final[:, 16].mean():.2f}", flush=True)
    json.dump(res, open(a.out, "w"))
