"""Relabeling rules with a policy-gradient learner (IPPO) on Overcooked-V2.

Environment: JaxMARL's OvercookedV2, layout test_time_simple (Gessler et al. 2025), partial observability with
agent_view_size=2, 400-step episodes, the recipe ([0,0,0] or [1,1,1]) drawn at reset. The layout is unchanged:
agent_0 (left room) sees the recipe indicator and cannot cook; agent_1 (right room) cooks and serves and never sees
the recipe. We add one thing: a cheap-talk channel. Every step agent_0 (speaker) sends a word from a V-word vocabulary
alongside its move, and agent_1 (listener) receives that word with its observation of the same step.

Learner: IPPO (independent PPO, the standard JaxMARL/OvercookedV2 baseline), one CNN actor-critic per agent, shaped
rewards annealed to zero over the first half of training. Rewards and shaped rewards are computed for every recipe at
every step (the dynamics do not depend on the recipe), so relabeling recomputes them exactly.

Relabeling rules for the listener's batch (episode-level, with probability rho when the episode delivered a dish that
is some recipe; the reward goal k is the recipe of the first such dish):
  none   no relabeling (vanilla IPPO)
  naive  relabel the reward goal, keep the logged words                                  (standard HER)
  ad     relabel, and redraw every word from the current speaker for the ORIGINAL recipe (Ahilan & Dayan 2021)
  tchr   relabel, and redraw the words of relabeled episodes for the RELABELED recipe   (TCHR)
  chr    every episode's words become the speaker's most likely word for its reward goal  (CHR)
TCHR/CHR redraws (talk channel, default --redraw resim) re-simulate the speaker's room under the reward recipe from the
logged start state, with the cook repeating its logged actions and the logged environment keys (the rooms are walled, so
the cook's trajectory is unchanged), and take the speaker's words along that trajectory (sampled for TCHR, greedy for
CHR). Swapping the recipe at the logged states instead (--redraw state) queries the speaker at positions it reached under
the other recipe, which it need not visit under the relabeled one. A&D redraws for the original recipe at the logged
states. CHR relabels with probability rho like the others (--chr_rel 1); runs before 2026-12-06 had CHR without relabeling.
The listener's PPO old log-probabilities, values and advantages are recomputed on the edited batch (the relabeled
samples are treated as on-policy, as hindsight relabeling is usually combined with PPO/GRPO). The speaker trains on its
original data.

--moa w: model of other agents (Jaques et al. 2019): each agent gets a head predicting the other agent's move from its
own observation (the speaker's head also sees its own word), trained by cross-entropy with weight w.
--si w: social influence (Jaques et al. 2019), word channel only: the speaker's reward gains w x KL(p(a_cook | sent word) ||
sum_w' pi_s(w') p(a_cook | w')), with p the cook's actual policy (--si_src policy) or the speaker's MOA head (--si_src moa).
"""
import argparse, json, time
import jax, jax.numpy as jnp
import numpy as np
import optax, flax.linen as nn
from jaxmarl.environments.overcooked_v2.overcooked import OvercookedV2
from jaxmarl.environments.overcooked_v2.common import DynamicObject

p = argparse.ArgumentParser()
p.add_argument("--layout", default="test_time_simple")
p.add_argument("--seeds", type=int, default=3)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--timesteps", type=float, default=3e7)
p.add_argument("--envs", type=int, default=64)
p.add_argument("--ratio", type=float, default=0.8)
p.add_argument("--vocab", type=int, default=4)
p.add_argument("--lr", type=float, default=2.5e-4)
p.add_argument("--ent", type=float, default=0.01)
p.add_argument("--epochs", type=int, default=4)
p.add_argument("--minibatches", type=int, default=4)
p.add_argument("--shaping_frac", type=float, default=0.5, help="shaped rewards anneal to 0 over this fraction of training")
p.add_argument("--ps", type=float, default=0.0, help="positive-signalling bias on the speaker's words (Eccles et al. 2019)")
p.add_argument("--moa", type=float, default=0.0)
p.add_argument("--si", type=float, default=0.0,
               help="social influence (Jaques et al. 2019), word channel only: speaker reward bonus = si x KL between the "
                    "listener's move distribution under the sent word and its marginal over the speaker's word policy")
p.add_argument("--si_src", default="policy", choices=["policy", "moa"],
               help="policy: the listener's actual policy (centralised); moa: the speaker's MOA head, conditioned on its word")
p.add_argument("--methods", default="none,naive,ad,tchr,chr")
p.add_argument("--channel", default="talk", choices=["talk", "move"],
               help="talk: added cheap-talk words; move: no words, the speaker's movement (as the cook sees it) is the only channel")
p.add_argument("--check_resim", action="store_true", help="check that re-simulating the speaker leaves the cook's trajectory unchanged")
p.add_argument("--share", default="separate", choices=["separate", "shared"],
               help="separate: one network per agent; shared: one network for both (role input, as JaxMARL's IPPO), "
                    "trained on the sum of both agents' losses")
p.add_argument("--spk_mask", default="none", choices=["none", "reached"],
               help="reached: the speaker's policy gradient uses only episodes in which some dish was delivered (the condition the listener's relabeling already uses)")
p.add_argument("--neval", type=int, default=20)
p.add_argument("--fixed_speaker", type=float, default=-1.0,
               help="talk channel: q >= 0 replaces the learned speaker's words by a fixed channel: word = recipe index with probability q, else uniform (diagnostic: removes speaker learning and co-adaptation)")
p.add_argument("--fixed_cover", type=float, default=1.0,
               help="with --fixed_speaker: fraction of steps (drawn per step, logged) at which the fixed channel is goal-coded; "
                    "elsewhere it sends the constant word V-1 for every recipe (mimics a learned code that separates recipes in few states)")
p.add_argument("--mask_uncovered", type=int, default=0,
               help="diagnostic with --fixed_cover: 1 drops the cook's policy gradient on relabeled steps whose word is goal-uninformative; 2 also their value loss")
p.add_argument("--resim_obs", type=int, default=0,
               help="talk channel, TCHR/CHR: also replace the cook's observations of relabeled episodes by the re-simulation "
                    "with the speaker acting under the relabeled recipe (the cook sees what the speaker hands over)")
p.add_argument("--rel_informative", type=int, default=0,
               help="talk channel, learned speaker, TCHR/CHR: drop the cook's policy gradient on relabeled steps where the "
                    "speaker's greedy word (re-simulated under each recipe) is the same for every recipe (realistic M16 mask)")
p.add_argument("--inf_weight", type=float, default=0.0,
               help="with --rel_informative / --mask_uncovered: weight of the cook's policy gradient on relabeled steps that carry "
                    "no recipe evidence (0 = drop them, 1 = no mask)")
p.add_argument("--relabel_lp", default="recompute", choices=["recompute", "behaviour"],
               help="cook's PPO old log-probs on the edited batch: recompute = under the edited input (edited samples treated as on-policy); behaviour = under the logged input (importance ratio pi(a|edited)/pi(a|logged), clipped by PPO)")
p.add_argument("--save_params", default="", help="pickle the final (speaker, listener) parameters of every seed here")
p.add_argument("--redraw", default="resim", choices=["resim", "state"],
               help="talk channel, TCHR/CHR: resim = re-simulate the speaker's room under the reward recipe (the cook's "
                    "trajectory is unchanged) and take its words; state = the speaker's word at the logged states with the "
                    "recipe swapped (old behaviour; off-distribution when the speaker's position depends on the recipe)")
p.add_argument("--chr_rel", type=int, default=1, help="CHR relabels with probability rho (1, as in the paper) or not (0, old behaviour)")
p.add_argument("--out", default="results/overcooked/run.json")
a = p.parse_args()

env = OvercookedV2(layout=a.layout, agent_view_size=2)
T = env.max_steps
E = a.envs
V = a.vocab
R = env.possible_recipes                                   # K x 3 ingredient lists
K = R.shape[0]
RENC = jax.vmap(DynamicObject.get_recipe_encoding)(R)      # recipe encodings as stored in the state
NA = 6                                                     # right, down, left, up, stay, interact
NU = int(a.timesteps // (E * T))
NEVAL = a.neval
GAMMA, LAM, CLIP, VF, MAXG = 0.99, 0.95, 0.2, 0.5, 0.5
CODE = {"none": 0, "naive": 1, "ad": 2, "tchr": 3, "chr": 4}
OBS = env.obs_shape
MOVE = a.channel == "move"
FIX = a.fixed_speaker >= 0 and not MOVE


class Net(nn.Module):
    """CNN actor-critic. Speaker: move and word heads. Listener: the received word joins after the CNN."""
    speaker: bool

    @nn.compact
    def __call__(self, obs, word=None):
        x = nn.relu(nn.Conv(32, (3, 3))(obs))
        x = nn.relu(nn.Conv(32, (3, 3))(x))
        x = x.reshape(x.shape[:-3] + (-1,))
        x = nn.relu(nn.Dense(128)(x))
        if not self.speaker:
            x = jnp.concatenate([x, jax.nn.one_hot(word, V) * 4.0], -1)
        h = nn.relu(nn.Dense(128)(x))
        mv = nn.Dense(NA)(nn.relu(nn.Dense(64)(h)))
        v = nn.Dense(1)(nn.relu(nn.Dense(64)(x)))[..., 0]
        xm = x
        if self.speaker:   # the speaker's model of the cook is conditioned on its own word (Jaques et al.'s MOA)
            wv = jnp.zeros(x.shape[:-1] + (V,)) if word is None else jax.nn.one_hot(word, V) * 4.0
            xm = jnp.concatenate([x, wv], -1)
        moa = nn.Dense(NA, name="moa")(nn.relu(nn.Dense(64)(xm)))
        wd = nn.Dense(V)(nn.relu(nn.Dense(64)(h))) if self.speaker else jnp.zeros(mv.shape[:-1] + (V,))
        return mv, wd, v, moa


class UNet(nn.Module):
    """Shared network: both heads, a role input, and a word slot (the heard word for the cook, zeros for the speaker,
    whose MOA head gets its own word in the same slot). Same parameter tree for both roles."""
    role: int

    @nn.compact
    def __call__(self, obs, word=None):
        x = nn.relu(nn.Conv(32, (3, 3))(obs))
        x = nn.relu(nn.Conv(32, (3, 3))(x))
        x = x.reshape(x.shape[:-3] + (-1,))
        x = nn.relu(nn.Dense(128)(x))
        x = jnp.concatenate([x, jnp.broadcast_to(jax.nn.one_hot(self.role, 2), x.shape[:-1] + (2,))], -1)
        wv = jnp.zeros(x.shape[:-1] + (V,)) if word is None else jax.nn.one_hot(word, V) * 4.0
        xin = jnp.concatenate([x, wv if self.role == 1 else jnp.zeros_like(wv)], -1)
        h = nn.relu(nn.Dense(128)(xin))
        mv = nn.Dense(NA)(nn.relu(nn.Dense(64)(h)))
        v = nn.Dense(1)(nn.relu(nn.Dense(64)(xin)))[..., 0]
        moa = nn.Dense(NA, name="moa")(nn.relu(nn.Dense(64)(jnp.concatenate([x, wv], -1))))
        wd = nn.Dense(V)(nn.relu(nn.Dense(64)(h)))
        return mv, wd, v, moa


SHARE = a.share == "shared"
spk, lis = (UNet(0), UNet(1)) if SHARE else (Net(True), Net(False))


def mutual_info(counts):
    pj = counts / jnp.maximum(counts.sum(), 1.0)
    px, py = pj.sum(1, keepdims=True), pj.sum(0, keepdims=True)
    return jnp.sum(jnp.where(pj > 0, pj * (jnp.log2(pj + 1e-12) - jnp.log2(px * py + 1e-12)), 0.0))


def gae(r, v):
    """r, v: T x N. Episode ends after the last step (bootstrap 0)."""
    def f(carry, x):
        adv, nv = carry
        rr, vv = x
        d = rr + GAMMA * nv - vv
        adv = d + GAMMA * LAM * adv
        return (adv, vv), adv
    _, adv = jax.lax.scan(f, (jnp.zeros_like(v[0]), jnp.zeros_like(v[0])), (r, v), reverse=True)
    return adv, adv + v


def ppo_loss(logits, act, old_lp, adv, ent_coef):
    lp_all = jax.nn.log_softmax(logits)
    lp = jnp.take_along_axis(lp_all, act[..., None], -1)[..., 0]
    ratio = jnp.exp(lp - old_lp)
    pg = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - CLIP, 1 + CLIP) * adv).mean()
    ent = -(jnp.exp(lp_all) * lp_all).sum(-1).mean()
    return pg - ent_coef * ent


def fix_words(goal, key):
    """Fixed noisy channel: the recipe's index with probability q, else a uniform word."""
    k1, k2 = jax.random.split(key)
    return jnp.where(jax.random.uniform(k1, goal.shape) < a.fixed_speaker, goal, jax.random.randint(k2, goal.shape, 0, V)).astype(jnp.int32)


def make_train(code):
    tx = optax.chain(optax.clip_by_global_norm(MAXG),
                     optax.adam(optax.linear_schedule(a.lr, 0.0, NU * a.epochs * a.minibatches), eps=1e-5))

    def env_step(key, st, a0, a1):
        acts = env.action_set.take(jnp.stack([a0, a1]))
        st2, r, sh = env.step_agents(key, st, acts)
        rk, shk = jax.vmap(lambda enc: env.step_agents(key, st.replace(recipe=enc), acts)[1:])(RENC)   # K, K x 2
        st2 = st2.replace(step=st2.step + 1)
        return st2, rk, shk

    def cf_obs(st):   # speaker's observation under every recipe: K x obs
        return jax.vmap(lambda enc: env.get_obs(st.replace(recipe=enc))["agent_0"])(RENC)

    def step_only(key, st, a0, a1):
        st2, _, _ = env.step_agents(key, st, env.action_set.take(jnp.stack([a0, a1])))
        return st2.replace(step=st2.step + 1)

    def resim(ps, st0, keys, a1, goal, greedy, rng, a0_fixed=None):
        """Movement channel: replay the episode with the speaker acting under recipe `goal` (its own policy, sampled or
        greedy; or the given actions) and the cook repeating its logged actions with the logged environment keys.
        The rooms are walled off, so the cook's trajectory is unchanged; returns the cook's observations, its
        positions (for the check) and the speaker's words along the re-simulated trajectory (talk channel: teammate-
        consistent redraws)."""
        n = goal.shape[0]
        st = st0.replace(recipe=RENC[goal])

        def f(carry, x):
            st, rng = carry
            key, act1, t = x
            rng, r0 = jax.random.split(rng)
            obs = jax.vmap(env.get_obs)(st)
            mv0, wd0 = spk.apply(ps, obs["agent_0"])[:2]
            rng, rw_ = jax.random.split(rng)
            a0 = jnp.argmax(mv0, -1) if greedy else jax.random.categorical(r0, mv0)
            w0 = jnp.argmax(wd0, -1) if greedy else jax.random.categorical(rw_, wd0)
            if a0_fixed is not None:
                a0 = a0_fixed[t]
            st2 = jax.vmap(step_only)(key, st, a0, act1)
            return (st2, rng), (obs["agent_1"], st.agents.pos.x[:, 1], st.agents.pos.y[:, 1], w0)

        _, (ol, px, py, ws) = jax.lax.scan(f, (st, rng), (keys, a1, jnp.arange(T)))
        return ol, px, py, ws

    def rollout(ps, pl, rng, n, cf_listen=False):
        """cf_listen: talk: the listener receives the words the speaker would send for the other recipe
        (K=2: (g+1) % K); move: the speaker acts as if the recipe were the other one."""
        rng, rr = jax.random.split(rng)
        _, st = jax.vmap(env.reset)(jax.random.split(rr, n))
        g = jnp.argmax(st.recipe[:, None] == RENC[None], -1)
        st0 = st

        def step(carry, _):
            st, rng = carry
            rng, r0, r1, r2, r3 = jax.random.split(rng, 5)
            ocf = jax.vmap(cf_obs)(st)                                     # n x K x obs
            os_ = ocf[jnp.arange(n), g]
            ol = jax.vmap(lambda s_: env.get_obs(s_)["agent_1"])(st)
            mv0, wd, v0, _ = spk.apply(ps, os_)
            if MOVE and cf_listen:
                mv0 = spk.apply(ps, ocf[jnp.arange(n), (g + 1) % K])[0]
            a0 = jax.random.categorical(r0, mv0)
            w = jnp.zeros(n, jnp.int32) if MOVE else jax.random.categorical(r1, wd)
            cov = jax.random.uniform(jax.random.fold_in(r1, 7), (n,)) < a.fixed_cover
            if FIX:
                w = jnp.where(cov, fix_words(g, r1), V - 1)
            w_heard = w
            if cf_listen and not MOVE:
                _, wd_alt, _, _ = spk.apply(ps, ocf[jnp.arange(n), (g + 1) % K])
                w_heard = jnp.where(cov, fix_words((g + 1) % K, r3), V - 1) if FIX else jax.random.categorical(r3, wd_alt)
            mv1, _, v1, _ = lis.apply(pl, ol, w_heard)
            infl = jnp.zeros(n)
            if a.si > 0 and not MOVE:   # influence of the sent word on the cook's next move, counterfactual over words
                allw = jnp.broadcast_to(jnp.arange(V)[:, None], (V, n))
                if a.si_src == "policy":
                    lg = jax.vmap(lambda ww: lis.apply(pl, ol, ww)[0])(allw)          # V x n x NA
                else:
                    lg = jax.vmap(lambda ww: spk.apply(ps, os_, ww)[3])(allw)
                pa = jax.nn.softmax(lg, -1)
                pw = jax.nn.softmax(wd, -1)                                          # n x V
                marg = jnp.einsum("nv,vna->na", pw, pa)
                pm = pa[w, jnp.arange(n)]
                infl = jnp.sum(pm * (jnp.log(pm + 1e-8) - jnp.log(marg + 1e-8)), -1)
            a1 = jax.random.categorical(r2, mv1)
            keys = jax.random.split(rng, n)
            st2, rk, shk = jax.vmap(env_step)(keys, st, a0, a1)
            lp0 = jnp.take_along_axis(jax.nn.log_softmax(mv0), a0[:, None], -1)[:, 0]
            if not MOVE:
                lp0 = lp0 + jnp.take_along_axis(jax.nn.log_softmax(wd), w[:, None], -1)[:, 0]
            return (st2, rng), dict(ocf=ocf, ol=ol, a0=a0, a1=a1, w=w, lp0=lp0, v0=v0, rk=rk, shk=shk, keys=keys, infl=infl, cov=cov,
                                    px=st.agents.pos.x[:, 1], py=st.agents.pos.y[:, 1])

        (_, rng), tr = jax.lax.scan(step, (st, rng), None, T)
        tr["st0"] = st0
        return tr, g, rng

    def evaluate(ps, pl, rng):
        """Correct deliveries per episode with the true words and with the words for the other recipe; under the latter,
        deliveries of the other recipe (follow) and of the true one (stay)."""
        n = 64
        tr, g, _ = rollout(ps, pl, rng, n)
        dl = (tr["rk"] > 0)                                                # T x n x K deliveries of each recipe
        cor = dl[:, jnp.arange(n), g].sum(0).mean()
        wrong = dl.sum((0, 2)).mean() - cor
        trc, gc, _ = rollout(ps, pl, rng, n, cf_listen=True)
        dlc = (trc["rk"] > 0)
        stay = dlc[:, jnp.arange(n), gc].sum(0).mean()
        follow = dlc[:, jnp.arange(n), (gc + 1) % K].sum(0).mean()
        # speaker's channel: distinct most-likely words across recipes at the evaluation states
        return jnp.stack([cor, wrong, stay, follow])

    def train(rng):
        rng, k0, k1 = jax.random.split(rng, 3)
        ps = spk.init(k0, jnp.zeros((1,) + OBS))
        pl = ps if SHARE else lis.init(k1, jnp.zeros((1,) + OBS), jnp.zeros((1,), jnp.int32))
        os_, ol_ = tx.init(ps), tx.init(pl)

        def update(carry, it):
            ps, pl, os_, ol_, rng = carry
            shape_w = jnp.clip(1.0 - it / (a.shaping_frac * NU), 0.0, 1.0)
            tr, g, rng = rollout(ps, pl, rng, E)
            rng, rrel, rw, rperm0, rperm1 = jax.random.split(rng, 5)
            ar = jnp.arange(E)
            # ---- listener batch under the rule ----
            dl = tr["rk"] > 0                                              # T x E x K
            anyd = dl.any(-1)
            avail = anyd.any(0)
            first = jnp.argmax(anyd, 0)
            ach = jnp.argmax(dl[first, ar], -1)                            # recipe of the first delivered dish
            rel = (jax.random.uniform(rrel, (E,)) < a.ratio) & avail & (code >= 1) & ((code <= 3) | ((code == 4) & (a.chr_rel > 0)))
            k = jnp.where(rel, ach, g)
            ocf = tr["ocf"]                                                # T x E x K x obs
            spk_words = lambda goal: spk.apply(ps, ocf[:, ar, goal])[1]    # T x E x V word logits
            w_samp = lambda goal, key: jax.random.categorical(key, spk_words(goal))
            w = tr["w"]
            if FIX:                                                        # fixed channel: redraw / canonical words for the goal
                gT = lambda goal: jnp.broadcast_to(goal, (T, E))
                cv = tr["cov"]
                if code == 2:
                    w = jnp.where(cv, fix_words(gT(g), rw), V - 1)
                elif code == 3:
                    w = jnp.where(rel[None], jnp.where(cv, fix_words(gT(k), rw), V - 1), w)
                elif code == 4:
                    w = jnp.where(cv, gT(k), V - 1)
            elif code == 2:                                                # A&D: redraw for the original recipe
                w = w_samp(g, rw)
            elif code == 3 and a.redraw == "state":                        # TCHR at the logged states (off-distribution if k != g)
                w = jnp.where(rel[None], w_samp(k, rw), w)
            elif code == 4 and a.redraw == "state":                        # CHR: mode for the reward goal at the logged states
                w = jnp.argmax(spk_words(k), -1)
            elif (code == 3 or code == 4) and not MOVE:                   # re-simulate the speaker's room under recipe k
                _, _, _, w_r = resim(ps, tr["st0"], tr["keys"], tr["a1"], k, code == 4, rw)
                w = jnp.where(rel[None], w_r, w) if code == 3 else jnp.where(rel[None], w_r, jnp.argmax(spk_words(g), -1))
            ol = tr["ol"]
            if MOVE and code >= 2:   # A&D / TCHR / CHR: re-simulate the speaker under the original / reward recipe
                gr = g if code == 2 else k
                ol_r, _, _, _ = resim(ps, tr["st0"], tr["keys"], tr["a1"], gr, code == 4, rw)
                use = rel if code == 3 else jnp.ones(E, bool)
                ol = jnp.where(use[None, :, None, None, None], ol_r, ol)
            if MOVE:
                w = tr["w"]
            if a.resim_obs and not MOVE and code >= 3:
                ol_k, _, _, _ = resim(ps, tr["st0"], tr["keys"], tr["a1"], k, code == 4, rw)
                ol = jnp.where(rel[None, :, None, None, None], ol_k, ol)
            rl = tr["rk"][:, ar, k] + shape_w * tr["shk"][:, ar, k, 1]                     # T x E
            mv1, _, v1, _ = lis.apply(pl, ol, w)
            lp1 = jnp.take_along_axis(jax.nn.log_softmax(mv1), tr["a1"][..., None], -1)[..., 0]
            if a.relabel_lp == "behaviour":   # PPO's old log-prob = the probability under what the cook actually observed,
                mvb = lis.apply(pl, tr["ol"], tr["w"])[0]   # so the ratio corrects edited samples by pi(a|edited)/pi(a|logged)
                lp1 = jnp.take_along_axis(jax.nn.log_softmax(mvb), tr["a1"][..., None], -1)[..., 0]
            adv1, tgt1 = gae(rl, v1)
            # ---- speaker batch (original) ----
            rs = tr["rk"][:, ar, g] + shape_w * tr["shk"][:, ar, g, 0] + a.si * tr["infl"]
            adv0, tgt0 = gae(rs, tr["v0"])
            os_obs = ocf[:, ar, g]
            flat = lambda x: x.reshape((T * E,) + x.shape[2:])
            B0 = dict(o=flat(os_obs), a=flat(tr["a0"]), w=flat(tr["w"]), lp=flat(tr["lp0"]), adv=flat(adv0),
                      tgt=flat(tgt0), other=flat(tr["a1"]), g=flat(jnp.broadcast_to(g, (T, E))),
                      m=flat(jnp.broadcast_to(avail if a.spk_mask == "reached" else jnp.ones(E, bool), (T, E)).astype(jnp.float32)))
            m1 = jnp.ones((T, E), jnp.float32)
            if a.rel_informative and not FIX and not MOVE and code >= 3:   # K = 2: compare the greedy words under both recipes
                _, _, _, wa = resim(ps, tr["st0"], tr["keys"], tr["a1"], jnp.zeros_like(k), True, rw)
                _, _, _, wb = resim(ps, tr["st0"], tr["keys"], tr["a1"], jnp.ones_like(k), True, rw)
                m1 = jnp.where(rel[None] & (wa == wb), a.inf_weight, 1.0)
            if a.rel_informative and MOVE and code >= 1:   # movement: the cook's view is identical whichever recipe the speaker pursues
                oa, _, _, _ = resim(ps, tr["st0"], tr["keys"], tr["a1"], jnp.zeros_like(k), True, rw)
                ob, _, _, _ = resim(ps, tr["st0"], tr["keys"], tr["a1"], jnp.ones_like(k), True, rw)
                m1 = jnp.where(rel[None] & (oa == ob).all((2, 3, 4)), a.inf_weight, 1.0)
            if FIX and a.mask_uncovered:
                m1 = jnp.where(rel[None] & ~tr["cov"], a.inf_weight, 1.0)
            B1 = dict(o=flat(ol), a=flat(tr["a1"]), w=flat(w), lp=flat(lp1), adv=flat(adv1), tgt=flat(tgt1),
                      other=flat(tr["a0"]), m=flat(m1).astype(jnp.float32))

            def loss0(pp, b):
                mv, wd, v, moa = spk.apply(pp, b["o"], b["w"])
                mk = b["m"]
                nm = jnp.maximum(mk.sum(), 1.0)
                mu = (mk * b["adv"]).sum() / nm
                adv = (b["adv"] - mu) / (jnp.sqrt((mk * (b["adv"] - mu) ** 2).sum() / nm) + 1e-8)
                lpa = jax.nn.log_softmax(mv)
                lpw = jax.nn.log_softmax(wd)
                lp = jnp.take_along_axis(lpa, b["a"][:, None], -1)[:, 0]
                if not MOVE:
                    lp = lp + jnp.take_along_axis(lpw, b["w"][:, None], -1)[:, 0]
                ratio = jnp.exp(lp - b["lp"])
                pg = -(mk * jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - CLIP, 1 + CLIP) * adv)).sum() / nm
                H = lambda l: -(jnp.exp(l) * l).sum(-1)
                ent = H(lpa).mean() + (0.0 if MOVE else H(lpw).mean())
                loss = pg + VF * ((v - b["tgt"]) ** 2).mean() - a.ent * ent
                if a.ps > 0 and not MOVE:   # positive signalling: high marginal word entropy, low entropy given the recipe
                    pw = jnp.exp(lpw)
                    Hp = lambda x: -(x * jnp.log(x + 1e-8)).sum(-1)
                    loss = loss - a.ps * (Hp(pw.mean(0)) - H(lpw).mean())
                if a.moa > 0:
                    loss = loss - a.moa * jnp.take_along_axis(jax.nn.log_softmax(moa), b["other"][:, None], -1).mean()
                return loss

            def loss1(pp, b):
                mv, _, v, moa = lis.apply(pp, b["o"], b["w"])
                mk = b["m"]
                nm = jnp.maximum(mk.sum(), 1.0)
                mu = (mk * b["adv"]).sum() / nm
                adv = mk * (b["adv"] - mu) / (jnp.sqrt((mk * (b["adv"] - mu) ** 2).sum() / nm) + 1e-8)
                vm = mk if a.mask_uncovered >= 2 else jnp.ones_like(mk)
                loss = ppo_loss(mv, b["a"], b["lp"], adv, a.ent) + VF * (vm * (v - b["tgt"]) ** 2).sum() / jnp.maximum(vm.sum(), 1.0)
                if a.moa > 0:
                    loss = loss - a.moa * jnp.take_along_axis(jax.nn.log_softmax(moa), b["other"][:, None], -1).mean()
                return loss

            def epoch(c, key):
                ps, pl, os_, ol_ = c
                perm = jax.random.permutation(key, T * E).reshape(a.minibatches, -1)

                def mb(c2, idx):
                    ps, pl, os_, ol_ = c2
                    b0 = jax.tree.map(lambda x: x[idx], B0)
                    b1 = jax.tree.map(lambda x: x[idx], B1)
                    if SHARE:   # one network: one step on the sum of both agents' losses
                        gs = jax.grad(lambda pp: loss0(pp, b0) + loss1(pp, b1))(ps)
                        us, os_ = tx.update(gs, os_, ps)
                        ps = optax.apply_updates(ps, us)
                        return (ps, ps, os_, ol_), None
                    g0 = jax.grad(loss0)(ps, b0)
                    u0, os_ = tx.update(g0, os_, ps)
                    g1 = jax.grad(loss1)(pl, b1)
                    u1, ol_ = tx.update(g1, ol_, pl)
                    return (optax.apply_updates(ps, u0), optax.apply_updates(pl, u1), os_, ol_), None

                c, _ = jax.lax.scan(mb, (ps, pl, os_, ol_), perm)
                return c, None

            (ps, pl, os_, ol_), _ = jax.lax.scan(epoch, (ps, pl, os_, ol_), jax.random.split(rperm0, a.epochs))
            # training metrics: correct deliveries / episode, I(G;M) of the speaker, I(K;M) of the listener's batch
            cGM = jnp.zeros((K, V)).at[jnp.broadcast_to(g, (T, E)), tr["w"]].add(1.0)
            cKM = jnp.zeros((K, V)).at[jnp.broadcast_to(k, (T, E)), w].add(1.0)
            cor = tr["rk"][:, ar, g].sum(0).mean() / 20.0
            pk = jnp.bincount(k, length=K) / E
            HK = -jnp.sum(jnp.where(pk > 0, pk * jnp.log2(pk + 1e-12), 0.0))         # entropy of the batch's reward goal: ceiling on I(K;M)
            sub = ocf[::20]                                                         # T/20 x E x K x obs
            pwk = jax.nn.softmax(jax.vmap(lambda kk: spk.apply(ps, sub[:, :, kk])[1], out_axes=2)(jnp.arange(K)), -1)   # t x E x K x V
            gspread = 0.5 * jnp.abs(pwk[:, :, 0] - pwk[:, :, 1]).sum(-1).mean()        # TV between the word policies of the two recipes
            gargmax = (pwk[:, :, 0].argmax(-1) != pwk[:, :, 1].argmax(-1)).mean()
            olsub = tr["ol"][::20]
            pa = jax.nn.softmax(jax.vmap(lambda ww: lis.apply(pl, olsub, jnp.full(olsub.shape[:2], ww))[0])(jnp.arange(V)), -1)  # V x t x E x NA
            wsens = 0.5 * jnp.abs(pa - pa.mean(0, keepdims=True)).sum(-1).mean()     # cook's move change across words
            met = jnp.stack([cor, mutual_info(cGM), mutual_info(cKM), rel.mean(), tr["infl"].mean(), gspread, gargmax, wsens,
                             avail.mean(), HK])
            is_eval = it % (NU // NEVAL) == (NU // NEVAL) - 1
            ev = jax.lax.cond(is_eval, lambda: evaluate(ps, pl, rperm1), lambda: jnp.zeros(4))
            return (ps, pl, os_, ol_, rng), (met, ev)

        (ps, pl, *_), (mets, evs) = jax.lax.scan(update, (ps, pl, os_, ol_, rng), jnp.arange(NU))
        sel = jnp.arange(NU // NEVAL - 1, NU, NU // NEVAL)[:NEVAL]
        rng, re = jax.random.split(rng)
        final = jax.vmap(lambda kk: evaluate(ps, pl, kk))(jax.random.split(re, 8)).mean(0)
        return mets, evs[sel], final, (ps, pl)

    def check(rng):
        ps = spk.init(jax.random.PRNGKey(1), jnp.zeros((1,) + OBS))
        pl = ps if SHARE else lis.init(jax.random.PRNGKey(2), jnp.zeros((1,) + OBS), jnp.zeros((1,), jnp.int32))
        tr, g, rng = rollout(ps, pl, rng, 32)
        same_ol, _, _, _ = resim(ps, tr["st0"], tr["keys"], tr["a1"], g, False, rng, a0_fixed=tr["a0"])
        ol2, px, py, _ = resim(ps, tr["st0"], tr["keys"], tr["a1"], (g + 1) % K, False, rng)
        return (jnp.abs(same_ol - tr["ol"]).max(), (px != tr["px"]).sum() + (py != tr["py"]).sum(),
                (ol2 != tr["ol"]).any((2, 3, 4)).mean(), (tr["rk"] > 0).sum())

    def probe_redraw(ps, pl, rng):
        """Words actually sent vs words from re-simulating the speaker under the true recipe g and under the other one."""
        n = 64
        tr, g, rng = rollout(ps, pl, rng, n)
        r1, r2 = jax.random.split(rng)
        _, _, _, wg = resim(ps, tr["st0"], tr["keys"], tr["a1"], g, False, r1)
        _, _, _, wk = resim(ps, tr["st0"], tr["keys"], tr["a1"], (g + 1) % K, False, r2)
        dl = tr["rk"] > 0
        anyd = dl.any(-1); first = jnp.argmax(anyd, 0)
        ach = jnp.argmax(dl[first, jnp.arange(n)], -1)
        wrong_first = anyd.any(0) & (ach != g)
        def mi(goal, w, sel):
            c = jnp.zeros((K, V)).at[jnp.broadcast_to(goal, (T, n)), w].add(jnp.broadcast_to(sel[None], (T, n)).astype(jnp.float32))
            return mutual_info(c)
        al = jnp.ones(n, bool)
        return jnp.stack([mi(g, tr["w"], al), mi(g, wg, al), mi((g + 1) % K, wk, al),
                          mi(g, tr["w"], wrong_first), mi((g + 1) % K, wk, wrong_first), wrong_first.mean(),
                          (tr["w"] == wg).mean()])

    train.check = check
    train.probe_redraw = probe_redraw
    return train


if __name__ == "__main__":
    import os
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    t0 = time.time()
    if a.check_resim:
        c = jax.jit(make_train(0).check)(jax.random.PRNGKey(0))
        print("replay with logged speaker actions: max |obs diff| %s; cook position mismatches with a different speaker: %s; "
              "fraction of cook observations that change: %.3f; deliveries %s" % tuple(map(float, c)))
        raise SystemExit
    res = {"args": vars(a), "methods": {}}
    print(f"layout {a.layout}, channel {a.channel}, K={K} recipes, V={V} words, {NU} updates of {E}x{T} steps, moa {a.moa}, si {a.si} ({a.si_src}), ps {a.ps}, {a.share} networks, spk_mask {a.spk_mask}", flush=True)
    for m in a.methods.split(","):
        rngs = jax.random.split(jax.random.PRNGKey(a.seed), a.seeds)
        mets, evs, final, prm = jax.block_until_ready(jax.jit(jax.vmap(make_train(CODE[m])))(rngs))
        if a.save_params:
            import pickle
            pickle.dump(jax.device_get(prm), open(f"{a.save_params}_{m}.pkl", "wb"))
        res["methods"][m] = dict(train=np.asarray(mets).tolist(), curve=np.asarray(evs).tolist(),
                                 final=np.asarray(final).tolist(),
                                 train_cols=["correct_deliveries", "I(G;M)", "I(K;M)", "relabeled_frac", "influence", "spk_goal_spread_tv", "spk_argmax_differs", "cook_word_sens_tv", "delivered_frac", "H(K)"],
                                 cols=["correct", "wrong", "cf_stay", "cf_follow"],
                                 influence=np.asarray(mets)[..., 4].tolist() if np.asarray(mets).shape[-1] > 4 else None)
        f = np.asarray(final)
        se = lambda x: x.std() / max(a.seeds, 1) ** .5
        last = np.asarray(mets)[:, -max(NU // NEVAL, 1):].mean(1)
        print(f"{m:6s} correct {f[:, 0].mean():6.2f} ± {se(f[:, 0]):.2f} | wrong {f[:, 1].mean():5.2f} | "
              f"msg-use {(f[:, 0] - f[:, 2]).mean():6.2f} | cf follow {f[:, 3].mean():5.2f} stay {f[:, 2].mean():5.2f} | "
              f"I(G;M) {last[:, 1].mean():.2f} I(K;M) {last[:, 2].mean():.2f} bits | spk goal TV {last[:, 5].mean():.3f} cook word TV {last[:, 7].mean():.3f} | H(K) {last[:, 9].mean():.2f} | per-seed correct "
              f"{np.round(f[:, 0], 2).tolist()} ({time.time() - t0:.0f}s)", flush=True)
        json.dump(res, open(a.out, "w"))
