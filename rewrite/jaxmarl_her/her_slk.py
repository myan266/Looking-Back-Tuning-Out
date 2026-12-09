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
import numpy as np
import optax, flax.linen as nn
from jaxmarl.environments.mpe.simple import SimpleMPE
from jaxmarl.environments.mpe.simple_speaker_listener import SimpleSpeakerListenerMPE, AGENT_NAMES
from jaxmarl.environments.mpe.default_params import ADVERSARY_COLOUR, AGENT_COLOUR
from jaxmarl.environments.spaces import Box, Discrete

p = argparse.ArgumentParser()
p.add_argument("--k", type=int, default=3)
p.add_argument("--seeds", type=int, default=8)
p.add_argument("--neval", type=int, default=20, help="evaluation windows")
p.add_argument("--probe", type=int, default=0, help="1: log Q_s and the listener's paired response to every word at every window")
p.add_argument("--timesteps", type=float, default=1e7)
p.add_argument("--reward", default="sparse", choices=["sparse", "dense"])
p.add_argument("--radius", type=float, default=0.1)
p.add_argument("--fixed_layout", type=int, default=0, help="1: landmarks at the same positions every episode (agents still random); 2: also the listener's start position, so a word-deaf listener reaches the same landmark every time, as the cook in Overcooked")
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
p.add_argument("--spk_policy", default="eps", choices=["eps", "softmax"],
               help="speaker's word choice in training: eps-greedy on its code, or softmax over its values (--spk_temp)")
p.add_argument("--spk_temp", type=float, default=0.05)
p.add_argument("--reset_at", type=float, default=-1.0,
               help="diagnostic: at this fraction of training re-initialise the listener network (--reset_what net; the "
                    "optimizer state and its learning-rate schedule are kept) and/or restart the replay buffer (buffer)")
p.add_argument("--reset_what", default="net", choices=["net", "buffer", "both"])
p.add_argument("--post_chan", default="deploy", choices=["deploy", "train"],
               help="post: channel whose posterior weights the reward: the speaker as deployed at evaluation (greedy for a learned "
                    "speaker, the noisy channel for a fixed one) or its training policy including exploration")
p.add_argument("--csr_ratio", type=float, default=0.5, help="chr_csr: swap probability for samples kept under their original goal")
p.add_argument("--fixed_eps", type=int, default=0,
               help="1: the fixed channel also explores like the learned speaker: a uniform word w.p. eps (the schedule)")
p.add_argument("--fixed_map_early", default="", help="fixed channel's map before --map_switch (e.g. 0,0: one word for all)")
p.add_argument("--map_switch", type=float, default=0.0, help="fraction of training at which --fixed_map replaces --fixed_map_early")
p.add_argument("--fixed_map", default="", help="with --fixed_speaker: word the fixed channel sends for each goal, e.g. 0,1,1 "
               "(a pooled code); default: the goal's own index")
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
p.add_argument("--code", default="argmax", choices=["argmax", "lift", "assign"],
                help="speaker's greedy word for goal k: argmax_m Q_s(k,m), or lift: argmax_m [Q_s(k,m) - mean_k' Q_s(k',m)] "
                     "(drops each word's goal-independent value); assign: one word per goal, greedy matching on lift")
p.add_argument("--explore", default="eps", choices=["eps", "ucb"],
               help="speaker's behaviour: eps-greedy on its code, or ucb: the code with a bonus ucb_c*sqrt(log N / n(k,m)) "
                    "for (goal, word) pairs it has rarely sent (decayed counts); CHR's canonical word is the speaker's deterministic "
                    "choice including the bonus; greedy evaluation uses no bonus")
p.add_argument("--ucb_c", type=float, default=0.5)
p.add_argument("--net", default="shared", choices=["shared", "separate"],
               help="MLP learner: one network for speaker and listener (agent one-hot), or one network each")
p.add_argument("--goal_obs", default="colour", choices=["colour", "onehot"],
                help="speaker's view of its goal: JaxMARL's landmark colours (0.15, goal 0.65) or a one-hot vector")
p.add_argument("--spk_mask", default="none", choices=["none", "reached", "gated", "evidence"],
               help="reached: train the speaker only on episodes in which the listener came within radius of some landmark "
                    "(the condition the listener's hindsight already uses); episodes with nothing achieved give all-zero targets")
p.add_argument("--gate_reach", type=float, default=0.5,
               help="gated: apply the reached mask only while the fraction of replayed episodes in which the listener reached "
                    "some landmark is below this; above it every episode trains the speaker (no-arrival episodes count as failures)")
p.add_argument("--spk_mask_until", type=float, default=1.0,
               help="apply --spk_mask only for this fraction of training; afterwards the speaker trains on every episode")
p.add_argument("--spk_relabel", default="all", choices=["all", "own", "consistent", "match", "hindsight"],
                help="speaker hindsight: all = any goal kk with the logged word (standard HER on the speaker); own = only the "
                     "goal the word was sent for; consistent = goal kk only if the speaker's current word for kk is the logged word; match = the listener's rule applied to the "
                     "speaker: none -> own; standard -> all; TCHR -> relabeled goal weighted by pi_s(logged word | kk); "
                     "CHR -> relabeled goal kept iff the logged word is the speaker's canonical word for kk; hindsight = the "
                     "listener's own replay rule (same sample, same reward goal: on-target w.p. ratio, else the original goal). "
                     "The speaker sees the goal, so its posterior is a point mass and the rule is plain HER on its word")
p.add_argument("--spk_select", default="greedy", choices=["greedy", "slow", "hyst"],
               help="how the speaker turns values into its code (M18, code churn): greedy = argmax of current values; "
                    "slow = argmax of a slow Polyak copy of its network (--slow_tau); hyst = keep each goal's current word "
                    "unless another word's value exceeds it by --hyst_margin. Decision rules only: no loss, same network")
p.add_argument("--freeze_at", type=float, default=1.0,
               help="freeze test: from this fraction of training on, the speaker's greedy code is the one at that moment "
                    "(eps-noise as before; the listener keeps learning; the logged sends give the frozen code)")
p.add_argument("--slow_tau", type=float, default=0.002)
p.add_argument("--hyst_margin", type=float, default=0.1)
p.add_argument("--spk_explore", default="iid", choices=["iid", "goal"],
                help="speaker's exploratory word: iid = a fresh uniform word every episode (independent of the goal); "
                     "goal = a uniform word per goal, held for --explore_period updates (exploration as a random code)")
p.add_argument("--explore_period", type=int, default=500, help="updates between redraws of the exploratory words (goal)")
p.add_argument("--moa_message", choices=["replay", "logged", "original_goal"], default="replay",
               help="Input for the action-prediction loss only. Logged uses the collection observation; required with post_all(_log).")
p.add_argument("--ne", type=int, default=20, help="episodes collected per update (fewer = more updates per env step)")
p.add_argument("--keep_moa_head", action="store_true", help="Keep MOA architecture at zero loss weight.")
a = p.parse_args()
all_message_methods = {"post_all", "post_all_log"}
requested_methods = set(a.methods.split(","))
if a.switch_at >= 0 and a.after:
    requested_methods.add(a.after)
if a.moa > 0 and requested_methods & all_message_methods and a.moa_message != "logged":
    p.error("--moa with post_all or post_all_log requires --moa_message logged; "
            "all-message TD has no single replay word for the recorded action")
has_moa_head = a.moa > 0 or a.keep_moa_head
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
_fm = [[int(w) for w in g.split("|")] for g in a.fixed_map.split(",")] if a.fixed_map else [[k] for k in range(K)]
FP = jnp.array([[ws.count(m) / len(ws) for m in range(K)] for ws in _fm])   # goal x word: fixed channel's naming distribution
FMAP = jnp.array([ws[0] for ws in _fm])                                     # its first (mode) word per goal
_fe = [[int(w) for w in g.split("|")] for g in a.fixed_map_early.split(",")] if a.fixed_map_early else _fm
FP_E = jnp.array([[ws.count(m) / len(ws) for m in range(K)] for ws in _fe])
FMAP_E = jnp.array([ws[0] for ws in _fe])
FIXED_LATE = [None]   # set inside the update: True once the late map applies
FIXED_LM = jnp.stack([0.6 * jnp.cos(2 * jnp.pi * jnp.arange(K) / K + 0.3), 0.6 * jnp.sin(2 * jnp.pi * jnp.arange(K) / K + 0.3)], -1)


def reset(key):
    obs, st = env.reset(key)
    if a.fixed_layout:
        st = st.replace(p_pos=st.p_pos.at[2:].set(FIXED_LM))
    if a.fixed_layout >= 2:   # listener also starts at the same place: a word-deaf listener reaches the same landmark every time
        st = st.replace(p_pos=st.p_pos.at[1].set(jnp.zeros(2)), p_vel=st.p_vel.at[1].set(jnp.zeros(2)))
    return obs, st
T = env.max_steps
NE, B, GAMMA, LR = a.ne, a.batch, a.gamma, 0.005
NU = int(a.timesteps // (NE * T))
BUF_EP = int(1e5 // T)
LEARN_START, TARGET_EVERY = 10000, 200
DL = 2 + 3 * K                                   # listener observation length
OBS, ACT = max(K, DL) + 2, max(K, 5)
ACT_OUT = ACT + (5 if has_moa_head else 0)                # MOA head: outputs ACT..ACT+4
CODE = {"none": 0, "naive": 1, "consistent": 2, "regen": 3, "naive_regen": 4, "mask": 5, "masknull": 6, "maskdiff": 7, "reweight": 8,
        "tchr_emp": 9, "tchr_any": 10, "dropmsg": 11, "borrow": 14, "borrow_gate": 16, "canon": 20, "canon_rel": 21, "smodel": 24, "smodel_rel": 25, "csr": 26, "csr_canon": 27, "chr_csr": 28, "tchr_csr": 29, "chr_bal": 30, "chr_sens": 31, "post": 32, "post_log": 33, "post_all": 34, "post_all_log": 35, "chr_s": 36, "chr_t": 37, "chr2": 38}
# canon = CHR (canonical hindsight replay); canon_rel = CHR on relabeled samples only; consistent = TCHR (sampled);
# borrow_gate = TCHR-log; post = posterior-reward replay (PRR), post_log = PRR with the speaker estimated from logged
# (goal, message) counts; post_all(_log) = all-message replay: every transition updates the listener's value under every
# message with the PRR target (no relabeling ratio, no hindsight goal, no message proposal). Codes are kept stable so stored results remain readable.
NEVAL = a.neval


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
        if has_moa_head:
            lis = jnp.concatenate([lis, nn.Dense(5, name="moa")(nn.relu(nn.Dense(h)(z)))], -1)
        return jnp.where(x[..., -1:] > 0.5, lis, spk)


class SepNet(nn.Module):
    """Separate speaker and listener MLPs, selected by the role bit."""
    hidden_size: int

    @nn.compact
    def __call__(self, x):
        spk = QNetwork(ACT_OUT, self.hidden_size, a.layers, name="speaker")(x)
        lis = QNetwork(ACT_OUT, self.hidden_size, a.layers, name="listener")(x)
        return jnp.where(x[..., -1:] > 0.5, lis, spk)


net = AttnNet(a.hidden) if a.listener == "attn" else (SepNet(a.hidden) if a.net == "separate"
                                                      else QNetwork(ACT_OUT, a.hidden, a.layers))
PADL = OBS - 2 - DL


def colour(goal):
    if a.goal_obs == "onehot":
        return jax.nn.one_hot(goal, K)
    return jnp.full((K,), 0.15).at[goal].set(0.65)


def speaker_obs(goal):
    return jnp.concatenate([colour(goal), jnp.zeros(OBS - 2 - K), jnp.array([1.0, 0.0])])


def listener_obs(pos, vel, comm):
    return jnp.concatenate([vel, (pos[2:] - pos[1]).ravel(), comm, jnp.zeros(PADL), jnp.array([0.0, 1.0])])


def logged_moa_obs(replay_obs, heard, t):
    # Replace only the communication slice. The first action precedes delivery.
    start = 2 + 2 * K
    return replay_obs.at[:, start:start + K].set(jnp.where(t[:, None] > 0, heard, 0.0))


def factual_moa_obs(pos, vel, heard, t):
    """The recorded action was taken under the unmodified geometry and word."""
    return jax.vmap(listener_obs)(pos, vel, jnp.where(t[:, None] > 0, heard, 0.0))


def all_message_joint_counts(pair_table, z_idx, has_word):
    """Effective (Z, reward goal, word) counts of an all-message TD batch.

    Z is the empirical future hit (or no hit). Each post-receipt row trains the
    full analytical pairing p(m)p(k|m); a pre-receipt row trains no word.
    The product within a batch does not assume independence across windows.
    """
    goal_word = pair_table / pair_table.sum()
    n_z = jnp.zeros(pair_table.shape[0] + 1, dtype=pair_table.dtype)
    n_z = n_z.at[z_idx].add(has_word.astype(n_z.dtype))
    return n_z[:, None, None] * goal_word[None, :, :]


def reward(pos, goal):
    d2 = jnp.sum((pos[1] - pos[2 + goal]) ** 2)
    return -d2 if a.reward == "dense" else (d2 < a.radius ** 2).astype(jnp.float32)


def qtable(params):
    """Speaker's values Q_s(k, m), goals x words."""
    return net.apply(params, jax.vmap(speaker_obs)(jnp.arange(K)))[:, :K]


def FPt():
    return FP if FIXED_LATE[0] is None else jnp.where(FIXED_LATE[0], FP, FP_E)


CODE_OVR = [None]   # set inside a traced update when --spk_select is not greedy: the code every word choice uses


def spk_code(params, cnt=None):
    """Speaker's greedy word for every goal; cnt (goals x words, decayed send counts) adds the UCB bonus."""
    if CODE_OVR[0] is not None:
        return CODE_OVR[0]
    return spk_code_raw(params, cnt)


def spk_values(params):
    q = qtable(params)
    return q - q.mean(0, keepdims=True) if a.code in ("lift", "assign") else q


def spk_code_raw(params, cnt=None):
    q = qtable(params)
    if a.code in ("lift", "assign"):
        q = q - q.mean(0, keepdims=True)
    if cnt is not None and a.explore == "ucb":
        q = q + a.ucb_c * jnp.sqrt(jnp.log(cnt.sum() + jnp.e) / (cnt + 1.0))
    if a.code == "assign":   # greedy one-to-one matching: repeatedly take the best remaining (goal, word) pair
        def body(i, c):
            used_k, used_m, out = c
            masked = jnp.where(used_k[:, None] | used_m[None, :], -jnp.inf, q)
            idx = jnp.argmax(masked)
            kk, mm = idx // K, idx % K
            return used_k.at[kk].set(True), used_m.at[mm].set(True), out.at[kk].set(mm)
        _, _, out = jax.lax.fori_loop(0, K, body, (jnp.zeros(K, bool), jnp.zeros(K, bool), jnp.zeros(K, jnp.int32)))
        return out
    return jnp.argmax(q, -1)


def mutual_info(counts):
    pj = counts / jnp.maximum(counts.sum(), 1.0)
    px, py = pj.sum(1, keepdims=True), pj.sum(0, keepdims=True)
    return jnp.sum(jnp.where(pj > 0, pj * (jnp.log2(pj + 1e-12) - jnp.log2(px * py + 1e-12)), 0.0))


def probe(params, rng, n=256):
    """Paired probe of the current pair: the same n start states played with every word fixed for the whole episode.
    Returns Q_s (goal x word), hit (landmark k x word m: P(end within radius of k | m)), near (P(nearest landmark at the
    end is k | m)) and sens (fraction of start states whose nearest end landmark differs between at least two words)."""
    rr, rs = jax.random.split(rng)
    _, st0 = jax.vmap(reset)(jax.random.split(rr, n))

    def play(word):
        msg = jnp.full((n,), word)

        def step(carry, _):
            st, rng = carry
            rng, r1 = jax.random.split(rng)
            o = jax.vmap(listener_obs)(st.p_pos, st.p_vel[:, 1], st.c[:, 0])
            mv = jnp.argmax(net.apply(params, o)[:, :5], -1)
            _, st2, _, _, _ = jax.vmap(env.step_env)(jax.random.split(r1, n), st, {"speaker_0": msg, "listener_0": mv})
            return (st2, rng), None

        (st, _), _ = jax.lax.scan(step, (st0, rs), None, T)
        d = jnp.linalg.norm(st.p_pos[:, 1:2] - st.p_pos[:, 2:], axis=-1)        # n x K
        return (d < a.radius).astype(jnp.float32), jnp.argmin(d, -1)

    hit, nearest = jax.vmap(play)(jnp.arange(K))                                  # K(word) x n x K, K(word) x n
    sens = (nearest != nearest[:1]).any(0).mean()
    near = jax.nn.one_hot(nearest, K).mean(1)                                     # word x landmark
    return qtable(params), hit.mean(1).T, near.T, sens


def word_sensitive(params, pos0, vel0, rng):
    """Speaker evidence mask (V4 for the speaker): re-simulate the current greedy listener from each logged start state
    (positions pos0: n x (2+K) x 2, listener velocity vel0: n x 2) with every word held all episode, and return whether the
    set of landmarks it reaches differs between at least two words, i.e. whether the episode says anything about words."""
    n = pos0.shape[0]
    _, tm = jax.vmap(reset)(jax.random.split(jax.random.PRNGKey(0), n))
    st0 = tm.replace(p_pos=pos0, p_vel=jnp.zeros_like(tm.p_vel).at[:, 1].set(vel0))

    def play(word):
        msg = jnp.full((n,), word)

        def step(st, r):
            o = jax.vmap(listener_obs)(st.p_pos, st.p_vel[:, 1], st.c[:, 0])
            mv = jnp.argmax(net.apply(params, o)[:, :5], -1)
            _, st2, _, _, _ = jax.vmap(env.step_env)(jax.random.split(r, n), st, {"speaker_0": msg, "listener_0": mv})
            return st2, jnp.sum((st2.p_pos[:, 1:2] - st2.p_pos[:, 2:]) ** 2, -1) < a.radius ** 2

        _, hit = jax.lax.scan(step, st0, jax.random.split(rng, T))
        return hit.any(0)                                                          # n x K

    R = jax.vmap(play)(jnp.arange(K))                                             # word x n x K
    return jax.lax.stop_gradient((R != R[:1]).any((0, 2)).astype(jnp.float32))


def make_train(code0, code1=None):
    if a.moa > 0 and {code0, code1} & {CODE[name] for name in all_message_methods} and a.moa_message != "logged":
        raise ValueError("all-message TD with action prediction requires the factual logged observation")

    def train(rng):
        rng, r0 = jax.random.split(rng)
        params = net.init(r0, jnp.zeros((1, OBS)))
        params0 = jax.tree.map(lambda x: x, net.init(jax.random.fold_in(r0, 99), jnp.zeros((1, OBS))))   # fresh init for --reset_at
        tx = optax.chain(optax.clip_by_global_norm(25.0), optax.radam(optax.linear_schedule(LR, 1e-10, NU)))
        opt = tx.init(params)
        buf = dict(pos=jnp.zeros((BUF_EP, T + 1, 2 + K, 2)), vel=jnp.zeros((BUF_EP, T + 1, 2)),
                   comm=jnp.zeros((BUF_EP, T + 1, K)), mv=jnp.zeros((BUF_EP, T), jnp.int32),
                   msg=jnp.zeros((BUF_EP,), jnp.int32), goal=jnp.zeros((BUF_EP,), jnp.int32))
        eps_sched = optax.linear_schedule(1.0, 0.05, 0.1 * NU)

        def speak(params, goal, rng, eps, cnt=None, ecode=None):
            r1, r2 = jax.random.split(rng)
            if a.fixed_speaker >= 0:   # fixed noisy channel: correct name with prob q, else uniform
                qf = a.fixed_speaker * (1.0 - eps) if a.fixed_eps else a.fixed_speaker
                return jnp.where(jax.random.uniform(r1, goal.shape) < qf,
                                 jax.random.categorical(jax.random.fold_in(r1, 1), jnp.log(FPt()[goal] + 1e-12)),
                                 jax.random.randint(r2, goal.shape, 0, K))
            m = spk_code(params, cnt)[goal]
            if a.spk_policy == "softmax" and not (isinstance(eps, float) and eps == 0.0):
                # probability matching (Lewis-game urn learners): sample the word from softmax(Q_s(goal, .) / temp);
                # a literal eps of 0 (evaluation, CHR's mode word) stays greedy
                return jax.random.categorical(r1, qtable(params)[goal] / a.spk_temp)
            xw = jax.random.randint(r2, m.shape, 0, K) if ecode is None else ecode[goal]   # exploratory word
            return jnp.where(jax.random.uniform(r1, m.shape) < eps, xw, m)

        def rollout(params, rng, eps, n, greedy_only=False, shuffle=False, alt=None, swap_at=0, chan=None, ecode=None):
            """alt: if given, from step swap_at on the speaker sends its message for goal alt instead of the true goal."""
            rng, rr, rm = jax.random.split(rng, 3)
            _, st = jax.vmap(reset)(jax.random.split(rr, n))
            msg = speak(params, st.goal, rm, 0.0 if greedy_only else eps, None if greedy_only else chan,
                        None if greedy_only else ecode)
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
            ms = spk_code(params)
            distinct = (jax.nn.one_hot(ms, K).sum(0) > 0).sum().astype(jnp.float32)
            return jnp.concatenate([evaluate1(params, rng, False, chan), evaluate1(params, rng, True, chan), distinct[None]])

        def intervene(params, rng, swap_at, chan=None):
            """Send the speaker's message for a different goal j != g from step swap_at on (0: whole episode).
            Returns the fraction of episodes ending within radius of j (follows) and of g (stays)."""
            n = 512
            r1, r2 = jax.random.split(rng)
            _, st = jax.vmap(reset)(jax.random.split(jax.random.split(r1, 3)[1], n))   # same reset key as rollout
            alt = (st.goal + jax.random.randint(r2, (n,), 1, K)) % K
            ep, _ = rollout(params, r1, 0.0, n, True, False, alt, swap_at, chan)
            fin = ep["pos"][:, -1]
            near = lambda g: (jnp.linalg.norm(fin[:, 1] - fin[jnp.arange(n), 2 + g], axis=-1) < a.radius).mean()
            return jnp.stack([near(alt), near(ep["goal"])])

        def evaluate_final(params, rng, chan=None):
            r1, r2, r3 = jax.random.split(rng, 3)
            return jnp.concatenate([evaluate(params, r1, chan), intervene(params, r2, 0, chan), intervene(params, r3, T // 2, chan)])

        def update(carry, it):
            params, tparams, opt, buf, rng, cKM, cGM, cZM, chan, dZM, ema, ecode, cKMZ, sparams, hc = carry
            RS = int(a.reset_at * NU)
            if a.reset_at >= 0 and a.reset_what in ("net", "both"):
                params = jax.tree.map(lambda p0, p_: jnp.where(it == RS, p0, p_), params0, params)
                tparams = jax.tree.map(lambda p0, p_: jnp.where(it == RS, p0, p_), params0, tparams)
            if a.spk_select == "slow":
                hc = spk_code_raw(sparams)
            elif a.spk_select == "hyst":
                qv = spk_values(params)
                cand = jnp.argmax(qv, -1)
                gain = jnp.take_along_axis(qv, cand[:, None], -1)[:, 0] - jnp.take_along_axis(qv, hc[:, None], -1)[:, 0]
                hc = jnp.where(gain > a.hyst_margin, cand, hc)
            if a.freeze_at < 1.0:   # greedy until the freeze, then the code at that moment
                hc = jnp.where(it < int(a.freeze_at * NU), spk_code_raw(params), hc)
            CODE_OVR[0] = None if (a.spk_select == "greedy" and a.freeze_at >= 1.0) else hc
            if a.spk_explore == "goal":   # redraw the exploratory word of every goal now and then
                rng, rx1, rx2 = jax.random.split(rng, 3)
                ecode = jnp.where(jax.random.uniform(rx1) < 1.0 / a.explore_period, jax.random.randint(rx2, (K,), 0, K), ecode)
            ex = ecode if a.spk_explore == "goal" else None
            eps = eps_sched(it)
            FIXED_LATE[0] = it >= int(a.map_switch * NU)
            code = code0 if code1 is None else jnp.where(it >= int(a.switch_at * NU), code1, code0)
            ep, rng = rollout(params, rng, eps, NE, chan=chan, ecode=ex)
            chan = 0.999 * chan + jax.nn.one_hot(ep["goal"], K).T @ jax.nn.one_hot(ep["msg"], K)   # logged channel counts
            # smodel: listener-side speaker model from logged (stored goal, message) pairs, recency-weighted; no speaker access
            ema = a.sm_decay * ema + jax.nn.one_hot(ep["goal"], K).T @ jax.nn.one_hot(ep["msg"], K)
            idx = (it * NE + jnp.arange(NE)) % BUF_EP
            buf = jax.tree.map(lambda b_, e: b_.at[idx].set(e), buf, ep)
            filled = jnp.minimum((it + 1) * NE, BUF_EP)
            clear = a.reset_at >= 0 and a.reset_what in ("buffer", "both")
            if clear:   # sample only episodes stored since the reset: the newest `filled` ones
                filled = jnp.where(it >= RS, jnp.minimum((it - RS + 1) * NE, BUF_EP), filled)
            rng, r1, r2, r3, r4, r5, r6, r7 = jax.random.split(rng, 8)
            ei = jax.random.randint(r1, (B,), 0, filled)
            if clear:
                ei = jnp.where(it >= RS, (it * NE + NE - 1 - ei) % BUF_EP, ei)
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
            rel = (jax.random.uniform(r4, (B,)) < a.ratio) & avail & ((code == 1) | (code == 2) | (code == 4) | (code == 5) | (code == 6) | (code == 7) | (code == 8) | (code == 9) | (code == 14) | (code == 20) | (code == 21) | (code == 24) | (code == 25) | (code == 28) | (code == 29) | (code == 32) | (code == 33) | (code == 36) | (code == 37) | (code == 38))
            # borrow_gate (TCHR-log): borrowed messages with ratio rho * (1 - I(Z;M) / I(G;M)) from decayed counts: relabel
            # heavily while the listener ignores words, back off to original data once it listens
            gate = jnp.clip(mutual_info(dZM) / jnp.maximum(mutual_info(chan), 1e-3), 0.0, 1.0)
            rel_m = (jax.random.uniform(jax.random.fold_in(r4, 5), (B,)) < a.ratio * (1.0 - gate)) & avail & (code == 16)
            rel = rel | rel_m
            # chr_bal: CHR with arrival-balanced relabeling. Each landmark's arrivals are relabeled w.p. rho / (K f_j), f_j its
            # share of arrivals in the batch (capped at 1): a blind habit's arrivals mostly stay failures for the sent goal's
            # word, rare arrivals become positives for their own word. No symmetry assumption, batch statistics only.
            u4 = jax.random.uniform(r4, (B,))
            fa = (jax.nn.one_hot(ach, K) * avail[:, None]).sum(0) / jnp.maximum(avail.sum(), 1)
            rho_b = jnp.minimum(1.0, a.ratio / (K * jnp.maximum(fa[ach], 1e-6)))
            rel = rel | ((u4 < rho_b) & avail & (code == 30))
            # chr_sens: CHR relabeling only on episodes whose outcome depends on the word (re-simulated greedy listener from
            # the logged start under every word; V4 for the listener): word-blind habit arrivals are not relabeled
            if code0 == 31 or code1 == 31:
                sens = word_sensitive(params, pos[:, 0], vel[:, 0], jax.random.fold_in(r4, 7)) > 0
                rel = rel | ((u4 < a.ratio) & avail & sens & (code == 31))
            goal = jnp.where(rel, ach, g0)
            rel_any = (jax.random.uniform(jax.random.fold_in(r4, 1), (B,)) < a.ratio) & (code == 10)
            goal = jnp.where(rel_any, jax.random.randint(jax.random.fold_in(r4, 2), (B,), 0, K), goal)
            rel = rel | rel_any
            # smodel(_rel): relabel only to goals the speaker model is confident about (otherwise keep the original sample)
            sm_ok = (ema.max(-1) - jnp.sort(ema, -1)[:, -2]) >= a.sm_conf * jnp.maximum(ema.sum(-1), 1e-6)
            smc = (code == 24) | (code == 25)
            rel = jnp.where(smc, rel & sm_ok[ach], rel)
            goal = jnp.where(smc, jnp.where(rel, ach, g0), goal)
            m_goal = speak(params, goal, r5, eps, chan, ex)    # under the (possibly relabeled) reward goal
            m_orig = speak(params, g0, r6, eps, chan, ex)      # under the original goal
            msg = jnp.where(rel & ((code == 2) | (code == 10) | (code == 29)), m_goal, m0)
            m_emp = jax.random.categorical(jax.random.fold_in(r5, 1), jnp.log(chan[goal] + 1.0))   # draw from logged channel
            msg = jnp.where(rel & (code == 9), m_emp, msg)
            # borrow: the message of a fresh episode (this iteration, current speaker) whose original goal is z
            cand = (ep["goal"][None, :] == goal[:, None]) * (1.0 + jax.random.uniform(jax.random.fold_in(r5, 2), (B, NE)))
            m_bor = jnp.where(cand.max(-1) > 0, ep["msg"][jnp.argmax(cand, -1)], m_emp)
            msg = jnp.where(rel & ((code == 14) | (code == 16)), m_bor, msg)
            msg = jnp.where((code == 3) | (code == 4), m_orig, msg)
            # canon: every sample's message is the speaker's most likely message for its reward goal (clean channel);
            # canon_rel: only relabeled samples. For the fixed channel (correct w.p. q, else uniform) the mode is the goal.
            # (with --explore ucb the deterministic choice includes the bonus: only the random eps noise is dropped)
            m_mode = jnp.where(FIXED_LATE[0], FMAP[goal], FMAP_E[goal]) if a.fixed_speaker >= 0 else speak(params, goal, r5, 0.0, chan)
            msg = jnp.where((code == 20) | (code == 28) | (code == 30) | (code == 31) | (rel & (code == 21)), m_mode, msg)
            # chr_s (sampled CHR): every sample's message is one word drawn from the deployed speaker for its reward goal
            # (the evaluation policy: no exploration, no UCB bonus); a noisy or shared channel is matched by sampling
            m_dep = speak(params, goal, jax.random.fold_in(r5, 4), 0.0)
            msg = jnp.where(code == 36, m_dep, msg)
            # chr_t: every sample's message is a fresh draw from the speaker's current training policy (exploration
            # included) for its reward goal; TCHR does this for relabeled samples only and keeps the logged word otherwise
            msg = jnp.where(code == 37, m_goal, msg)
            # chr2 (CHR-2): TCHR's rule without the speaker's exploration noise. Only relabeled samples change; their
            # message is drawn from the speaker's deployed policy for the relabeled goal (no exploration). For an
            # eps-greedy speaker this is its greedy word, so chr2 reproduces canon_rel exactly.
            msg = jnp.where(rel & (code == 38), m_dep, msg)
            # smodel: every confident sample gets the model's most likely word for its reward goal; smodel_rel: relabeled only
            m_sm = jnp.argmax(ema[goal], -1)
            msg = jnp.where(((code == 24) & sm_ok[goal]) | (rel & (code == 25)), m_sm, msg)
            # csr: counterfactual state replay (teammates' variant): keep goal and message, swap the positions of the
            # original goal's landmark and the landmark reached over the whole episode, so the trajectory reaches the goal;
            # csr_canon: the same with every message replaced by the speaker's noiseless message for the goal (CHR's words)
            u6 = jax.random.uniform(jax.random.fold_in(r4, 6), (B,))
            swp = (u6 < a.ratio) & avail & (ach != g0) & ((code == 26) | (code == 27))
            # chr_csr: CHR (relabel w.p. ratio, canonical words) and, on samples kept under their original goal, the CSR swap
            # w.p. csr_ratio: hindsight arrivals keep early competence, swaps give the goal's word arrivals at the goal
            swp = swp | ((u6 < a.csr_ratio) & ~rel & avail & (ach != g0) & ((code == 28) | (code == 29)))
            # tchr_csr: the same with TCHR's sampled words (valid for a stochastic speaker, M13)
            perm = jnp.arange(pos.shape[2])[None, :].repeat(B, 0)
            perm = jnp.where(swp[:, None] & (perm == 2 + g0[:, None]), 2 + ach[:, None],
                             jnp.where(swp[:, None] & (perm == 2 + ach[:, None]), 2 + g0[:, None], perm))
            pos_l = jnp.take_along_axis(pos, perm[:, None, :, None], axis=2)      # listener's copy only
            msg = jnp.where(code == 27, m_mode, msg)
            # post (PRR): a relabeled sample carries a message sampled for its hindsight goal, and every sample's reward is
            # the expected reward under the posterior over goals given its message, p(k | m) ~ p(k) pi_s(m | k), with the
            # speaker's training policy pi_s (no top-1 word: synonyms and words shared by several goals keep their weight).
            # post_log: the same with pi_s estimated from logged (goal, message) counts (no speaker access).
            if a.fixed_speaker >= 0:
                qf = a.fixed_speaker * (1.0 - eps) if (a.fixed_eps and a.post_chan == "train") else a.fixed_speaker
                PS = qf * FPt() + (1.0 - qf) / K
            elif a.post_chan == "deploy":   # evaluation sends the greedy code (no exploration, no UCB bonus)
                PS = jax.nn.one_hot(spk_code(params), K)
            elif a.spk_policy == "softmax":
                PS = jax.nn.softmax(qtable(params) / a.spk_temp, -1)
            else:
                xd = jnp.full((K, K), 1.0 / K) if ex is None else jax.nn.one_hot(ex, K)
                PS = (1.0 - eps) * jax.nn.one_hot(spk_code(params, chan), K) + eps * xd
            PJ = jnp.where(code == 33, ema + 1e-3, PS / K + 1e-6)   # joint p(k, m) up to a constant (uniform goal prior);
            # words the deployed speaker never sends fall back to the prior
            m_post = jnp.where(code == 33, jax.random.categorical(jax.random.fold_in(r5, 3), jnp.log(ema[goal] + 1e-3)), m_goal)
            # before the word arrives (t = 0) the genuine logged message is kept, so the bootstrap uses the real message law
            msg = jnp.where(rel & (t > 0) & ((code == 32) | (code == 33)), m_post, msg)
            moh = jax.nn.one_hot(msg, K)
            moh = jnp.where((rel & (code == 5))[:, None], 0.0, moh)   # mask: relabeled samples carry no message
            moh = jnp.where((rel & (code == 6))[:, None], -1.0, moh)  # mask with a null token distinct from "no message yet"
            moh = jnp.where((rel & (goal != g0) & (code == 7))[:, None], 0.0, moh)  # mask only when the goal changed
            drop = (jax.random.uniform(jax.random.fold_in(r4, 3), (B,)) < a.ratio) & (code == 11)
            moh = jnp.where(drop[:, None], 0.0, moh)          # dropmsg: zero the message without relabeling
            masked = (rel & ((code == 5) | (code == 6))) | (rel & (goal != g0) & (code == 7)) | drop
            # reweight: keep the stored message and weight the sample by pi_s(m | reward goal) / pi_s(m | original goal)
            if a.fixed_speaker >= 0:
                pim = lambda m, k: a.fixed_speaker * FPt()[k, m] + (1 - a.fixed_speaker) / K
            else:
                gm = spk_code(params)
                pim = lambda m, k: (1 - eps) * (m == gm[k]) + eps / K
            wis = jnp.where(rel & (code == 8), jnp.clip(pim(m0, goal) / pim(m0, g0), 0.0, 10.0), 1.0)
            o0 = jax.vmap(listener_obs)(pos_l[ar, t], vel[ar, t], jnp.where(t[:, None] > 0, moh, 0.0))
            o1 = jax.vmap(listener_obs)(pos_l[ar, t + 1], vel[ar, t + 1], moh)
            r = jax.vmap(reward)(pos_l[ar, t + 1], goal)
            post = PJ[:, msg].T
            post = post / post.sum(-1, keepdims=True)                 # B x K posterior over goals given the replayed message
            post = jnp.where(t[:, None] > 0, post, 1.0 / K)            # before receipt: the goal prior
            r_all = jax.vmap(lambda P_: jax.vmap(lambda k: reward(P_, k))(jnp.arange(K)))(pos_l[ar, t + 1])
            r = jnp.where((code == 32) | (code == 33), (post * r_all).sum(-1), r)
            done = (t + 1 == T).astype(jnp.float32)
            y = r + (1 - done) * GAMMA * net.apply(tparams, o1)[:, :5].max(-1)
            ALL = code0 in (34, 35) or code1 in (34, 35)
            if ALL:   # all-message replay: the Bellman operator of the deployed channel, for every message at once
                PJa = jnp.where(code == 35, ema + 1e-3, PS / K + 1e-6)          # joint p(k, m), goals x words
                pm_all = PJa.sum(0) / PJa.sum()                                # p(m): how often each word is heard
                post_all = (PJa / PJa.sum(0, keepdims=True)).T                 # words x goals: p(k | m)
                eyeK = jnp.eye(K)
                o0_all = jax.vmap(lambda mo: jax.vmap(listener_obs)(pos_l[ar, t], vel[ar, t],
                                  jnp.where(t[:, None] > 0, jnp.broadcast_to(mo, (B, K)), 0.0)))(eyeK)   # K x B x obs
                o1_all = jax.vmap(lambda mo: jax.vmap(listener_obs)(pos_l[ar, t + 1], vel[ar, t + 1],
                                  jnp.broadcast_to(mo, (B, K))))(eyeK)
                v1_all = net.apply(tparams, o1_all)[..., :5].max(-1)                       # K x B
                y_all = post_all @ r_all.T + (1 - done)[None] * GAMMA * v1_all            # sum_k p(k|m) r_k + bootstrap
                # before the word is heard: prior reward and the expected bootstrap over the word about to arrive
                y0 = r_all.mean(-1) + (1 - done) * GAMMA * (pm_all[:, None] * v1_all).sum(0)
                y_all = jnp.where((t == 0)[None], y0[None], y_all)
                w_all = jnp.where((t == 0)[None], 1.0 / K, pm_all[:, None])               # weight of each message copy
            # grounded speaker hindsight on the goal-blind listener: any landmark kk, logged message m0
            kk = jax.random.randint(r7, (B,), 0, K)
            if a.spk_relabel == "own":
                kk = g0
            if a.spk_relabel == "hindsight":
                kk = goal
            if a.spk_relabel == "consistent":   # keep a relabeled goal only where the logged word is the speaker's word for it
                sw = ((kk == g0) | (spk_code(params)[kk] == m0)).astype(jnp.float32)
            else:
                sw = jnp.ones(B)
            if a.spk_relabel == "match":   # one relabeling rule for both agents (the listener's rule is `code`)
                kk = jnp.where(code == 0, g0, kk)
                cw = spk_code(params)[kk] == m0
                p_send = jnp.where(cw, 1.0 - eps, 0.0) + eps / K          # pi_s(m0 | kk) of the eps-greedy speaker
                sw = jnp.where(kk == g0, 1.0, jnp.where(code == 2, p_send, jnp.where(code == 20, cw.astype(jnp.float32), 1.0)))
            dk = jnp.sum((pos[:, 1:, 1] - pos[ar, 1:, 2 + kk]) ** 2, -1)
            if a.spk_mask in ("reached", "gated"):
                rch = (jnp.sum((pos[:, 1:, 1:2] - pos[:, 1:, 2:]) ** 2, -1) < a.radius ** 2).any((1, 2)).astype(jnp.float32)
                on = it < int(a.spk_mask_until * NU)
                if a.spk_mask == "gated":
                    on = on & (rch.mean() < a.gate_reach)
                sw = sw * jnp.where(on, rch, 1.0)
            if a.spk_mask == "evidence":   # train the speaker only on episodes whose outcome would change with the word
                sw = sw * word_sensitive(params, pos[:, 0], vel[:, 0], jax.random.fold_in(r7, 9))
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
                if ALL:
                    qa = jnp.take_along_axis(net.apply(pp, o0_all)[..., :5], jnp.broadcast_to(mv[None, :, None], (K, B, 1)), -1)[..., 0]
                    td = jnp.where((code == 34) | (code == 35), jnp.sum(w_all * (qa - y_all) ** 2) / B, td)
                loss = td + jnp.sum(sw * (qs - ys) ** 2) / jnp.maximum(sw.sum(), 1.0) + a.ps * ps
                if a.moa > 0:   # MOA: predict the listener's logged move from its observation
                    aux_obs = o0
                    if a.moa_message == "logged":
                        aux_obs = factual_moa_obs(pos[ar, t], vel[ar, t], buf["comm"][ei, t], t)
                    elif a.moa_message == "original_goal":
                        # Current greedy word for the pre-relabel goal. Preserve the delivery delay.
                        clean = (jnp.where(FIXED_LATE[0], FMAP[g0], FMAP_E[g0]) if a.fixed_speaker >= 0
                                 else speak(params, g0, r6, 0.0, chan))
                        aux_obs = logged_moa_obs(o0, jax.nn.one_hot(clean, K), t)
                    lg = net.apply(pp, aux_obs)[:, ACT:ACT + 5]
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
            z_idx = jnp.where(avail, ach, K)
            m_idx = jnp.where(masked, K, msg)                         # masked messages are a separate symbol
            pairs = cKM.at[goal, m_idx].add(1.0)
            joint_pairs = cKMZ.at[z_idx, goal, m_idx].add(1.0)
            if ALL:
                is_all = (code == 34) | (code == 35)
                joint_all = all_message_joint_counts(PJa, z_idx, t > 0)
                pairs = jnp.where(is_all, cKM.at[:, :K].add(joint_all.sum(0)), pairs)
                joint_pairs = jnp.where(is_all, cKMZ.at[:, :, :K].add(joint_all), joint_pairs)
            cKM = pairs
            cKMZ = joint_pairs
            cGM = cGM.at[g0, m0].add(1.0)
            cZM = cZM.at[ach, m0].add(avail.astype(jnp.float32))
            dZM = 0.999 * dZM + jnp.zeros((K, K)).at[ach, m0].add(avail.astype(jnp.float32))
            is_eval = it % (NU // NEVAL) == (NU // NEVAL) - 1
            ev = jax.lax.cond(is_eval, lambda: evaluate(params, r7, chan), lambda: jnp.zeros(5))
            # Conditional MI uses the same weighted population as the pairing
            # diagnostic. Physical hit rates/entropy instead use every sampled row.
            pz_pairs = cKMZ.sum((1, 2)) / jnp.maximum(cKMZ.sum(), 1.0)
            cmi = jnp.sum(pz_pairs * jax.vmap(mutual_info)(cKMZ))
            actual_hits = cZM.sum(1)
            achieved_frac = actual_hits.sum() / jnp.maximum(cGM.sum(), 1.0)
            pa_ = actual_hits / jnp.maximum(actual_hits.sum(), 1.0)
            hz = -jnp.sum(jnp.where(pa_ > 0, pa_ * jnp.log2(pa_ + 1e-12), 0.0))
            mi = jnp.where(is_eval, jnp.stack([mutual_info(cGM), mutual_info(cKM), mutual_info(cZM), cmi, achieved_frac, hz]), 0.0)
            snap = jnp.where(is_eval, jnp.stack([cGM, cKM[:, :K]]), 0.0)          # co-occurrence matrices of the window
            # arrival log (this update's replay batch): per landmark slot, [arrivals, arrivals that end the episode there,
            # arrivals in episodes whose original goal is that slot]
            endk = jnp.sum((pos[ar, T, 1] - pos[ar, T, 2 + ach]) ** 2, -1) < a.radius ** 2
            ohA = jax.nn.one_hot(ach, K) * avail[:, None]
            arrlog = jnp.where(is_eval, jnp.stack([ohA.sum(0), (ohA * endk[:, None]).sum(0), (ohA * (ach == g0)[:, None]).sum(0)]) / B, 0.0)
            if a.probe:
                pz = lambda: (jnp.zeros((K, K)), jnp.zeros((K, K)), jnp.zeros((K, K)), jnp.zeros(()))
                pr = jax.lax.cond(is_eval, lambda: probe(params, r6), pz)
            else:
                pr = None
            cKM = jnp.where(is_eval, 0.0, cKM)
            cGM = jnp.where(is_eval, 0.0, cGM)
            cZM = jnp.where(is_eval, 0.0, cZM)
            cKMZ = jnp.where(is_eval, 0.0, cKMZ)
            sparams = jax.tree.map(lambda x, y_: a.slow_tau * x + (1 - a.slow_tau) * y_, params, sparams)
            CODE_OVR[0] = None
            FIXED_LATE[0] = None
            return (params, tparams, opt, buf, rng, cKM, cGM, cZM, chan, dZM, ema, ecode, cKMZ, sparams, hc), (ev, mi, (snap, arrlog), pr)

        z = jnp.zeros((K, K))
        rng, rx = jax.random.split(rng)
        pr0 = probe(params, rng) if a.probe else None   # before any learning
        (params, *_, chan, _, _, _, _, hcf), (evs, mis, snaps, prs) = jax.lax.scan(
            update, (params, params, opt, buf, rng, jnp.zeros((K, K + 1)), z, z, z, z, z,
                     jax.random.randint(rx, (K,), 0, K), jnp.zeros((K + 1, K, K + 1)), params, spk_code_raw(params)),
            jnp.arange(NU))
        sel = jnp.arange(NU // NEVAL - 1, NU, NU // NEVAL)[:NEVAL]
        rng, re = jax.random.split(rng)
        prs = None if prs is None else jax.tree.map(lambda x0, x: jnp.concatenate([x0[None], x[sel]]), pr0, prs)
        CODE_OVR[0] = None if (a.spk_select == "greedy" and a.freeze_at >= 1.0) else hcf
        fin = evaluate_final(params, re, chan)
        CODE_OVR[0] = None
        snaps, arrl = snaps
        return evs[sel], mis[sel], (snaps[sel], arrl[sel]), fin, params, prs

    return train


def crossplay(sp, lp, rng, n=512):
    """Greedy success when the speaker uses parameters sp (another seed) and the listener lp."""
    rr, rs = jax.random.split(rng)
    _, st = jax.vmap(reset)(jax.random.split(rr, n))
    msg = spk_code(sp)[st.goal]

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


def respond(lp, rng, word, n=512):
    """Listener's response to a fixed word: fraction of episodes ending within radius of each landmark (K,)."""
    rr, rs = jax.random.split(rng)
    _, st = jax.vmap(reset)(jax.random.split(rr, n))
    msg = jnp.full((n,), word)

    def step(carry, _):
        st, rng = carry
        rng, r1 = jax.random.split(rng)
        o = jax.vmap(listener_obs)(st.p_pos, st.p_vel[:, 1], st.c[:, 0])
        mv = jnp.argmax(net.apply(lp, o)[:, :5], -1)
        _, st2, _, _, _ = jax.vmap(env.step_env)(jax.random.split(r1, n), st, {"speaker_0": msg, "listener_0": mv})
        return (st2, rng), None

    (st, _), _ = jax.lax.scan(step, (st, rs), None, T)
    d = jnp.linalg.norm(st.p_pos[:, 1:2] - st.p_pos[:, 2:], axis=-1)            # n x K
    return (d < a.radius).mean(0)


def word_share(x):
    """x: goals x words. Share of the word-dependent variation that is the same for every goal (word main effect)."""
    main = x.mean(-2, keepdims=True) - x.mean((-2, -1), keepdims=True)
    inter = x - x.mean(-1, keepdims=True) - x.mean(-2, keepdims=True) + x.mean((-2, -1), keepdims=True)
    vm, vi = (main ** 2).mean((-2, -1)), (inter ** 2).mean((-2, -1))
    return vm / jnp.maximum(vm + vi, 1e-12)


if __name__ == "__main__":
    t0 = time.time()
    res = {"args": vars(a), "methods": {}, "replay_diagnostics": {
        "post_all": "I(K;M), I(K;M|Z) and cooc use analytical p(m)p(k|m) per post-receipt replay row, joined to its empirical Z.",
        "legacy": "Other replay rules keep their sampled training-pair diagnostic.",
        "physical": "I(G;M), I(Z;M), achieved_frac and H(Z achieved) use the original replay rows at all timesteps.",
    }}
    for m in a.methods.split(","):
        rngs = jax.random.split(jax.random.PRNGKey(a.seed), a.seeds)
        code1 = CODE[a.after] if a.switch_at >= 0 and a.after else None
        curve, mi, (snaps, arrl), final, params, prs = jax.block_until_ready(jax.jit(jax.vmap(make_train(CODE[m], code1)))(rngs))
        xp = None
        if a.fixed_speaker < 0:   # cross-play: speaker of seed i+1 with listener of seed i
            other = jax.tree.map(lambda x: jnp.roll(x, 1, 0), params)
            xp = jax.jit(jax.vmap(crossplay))(other, params, jax.random.split(jax.random.PRNGKey(a.seed + 1), a.seeds))
        # co-occurrence matrices per seed at every evaluation point (seeds x 20 x 2 x K x K)
        diag = {}
        if a.fixed_speaker < 0:   # speaker values and the listener's response to each word, per seed
            qt = jax.vmap(qtable)(params)                                                   # S x K(goal) x K(word)
            rsp = jax.jit(jax.vmap(lambda lp, r: jax.vmap(lambda w: respond(lp, r, w))(jnp.arange(K))))(
                params, jax.random.split(jax.random.PRNGKey(a.seed + 2), a.seeds)).swapaxes(1, 2)   # S x goal x word
            diag = dict(qtable=qt.tolist(), response=rsp.tolist(), q_word_share=word_share(qt).tolist(),
                        resp_word_share=word_share(rsp).tolist())
        if prs is not None:   # per window (index 0 = before learning): S x (NEVAL+1) x ...
            diag.update(probe_q=prs[0].tolist(), probe_hit=prs[1].tolist(), probe_near=prs[2].tolist(), probe_sens=prs[3].tolist())
        res["methods"][m] = dict(**diag, curve=curve.tolist(), mi=mi.tolist(), final=final.tolist(),
                                 crossplay=None if xp is None else xp.tolist(),
                                 arrivals=arrl.tolist(), arrivals_cols=["arrive", "arrive_and_end_there", "arrive_own_goal"],
                                 cooc=snaps.tolist(), cooc_cols=["(G,M) logged", "(K,M) trained"],
                                 cols=["return", "success", "return_shuffled", "success_shuffled", "distinct_msgs"],
                                 final_cols=["return", "success", "return_shuffled", "success_shuffled", "distinct_msgs",
                                             "cf_follow", "cf_stay", "swap_follow", "swap_stay"],
                                 mi_cols=["I(G;M)", "I(K;M)", "I(Z;M)", "I(K;M|Z)", "achieved_frac", "H(Z achieved)"])
        se = lambda x: x.std() / a.seeds ** .5
        fr, fs = final[:, 0], final[:, 1]
        print(f"K={K} {m:12s} return {fr.mean():7.2f} ± {se(fr):.2f} | success {fs.mean():.3f} ± {se(fs):.3f} | "
              f"msg-use {(fs - final[:, 3]).mean():.3f} / {(fr - final[:, 2]).mean():.2f} | distinct "
              f"{final[:, 4].mean():.1f}/{K} | I(G;M) {mi[:, -1, 0].mean():.2f} I(K;M) {mi[:, -1, 1].mean():.2f} I(Z;M) {mi[:, -1, 2].mean():.2f} I(K;M|Z) {mi[:, -1, 3].mean():.2f} bits "
              f"| AUC {curve[..., 1].mean():.3f} | counterfactual follow {final[:, 5].mean():.3f} stay {final[:, 6].mean():.3f} "
              f"| mid-swap follow {final[:, 7].mean():.3f} stay {final[:, 8].mean():.3f} "
              f"| cross-play {'-' if xp is None else f'{float(xp.mean()):.3f}'} "
              f"| goal-independent share: Q_s {np.mean(diag.get('q_word_share', [np.nan])):.2f} "
              f"response {np.mean(diag.get('resp_word_share', [np.nan])):.2f} ({time.time() - t0:.0f}s)", flush=True)
    json.dump(res, open(a.out, "w"))
