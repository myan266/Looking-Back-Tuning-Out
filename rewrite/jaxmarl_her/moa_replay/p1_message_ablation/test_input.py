"""Run from jaxmarl_her with python moa_replay/p1_message_ablation/test_input.py."""
import sys
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.argv = ["her_slk.py","--k","8","--listener","attn","--moa","1"]
import her_slk as h

k = h.K
t = jnp.array([0,1,5])
heard = jnp.eye(k)[jnp.array([2,3,4])]
replay = jnp.eye(k)[jnp.array([0,7,4])].at[0].set(0.)
pos = jax.random.normal(jax.random.PRNGKey(1),(3,k+2,2))
vel = jnp.ones((3,2))
obs = jax.vmap(h.listener_obs)
td = obs(pos,vel,replay)
before = np.array(td)
aux = jax.jit(h.logged_moa_obs)(td,heard,t)
np.testing.assert_array_equal(aux,obs(pos,vel,heard.at[0].set(0.)))
np.testing.assert_array_equal(td,before)
np.testing.assert_array_equal(aux[[0,2],:],td[[0,2],:])
assert not np.array_equal(aux[1],td[1])
params = h.net.init(jax.random.PRNGKey(3),td)
def ce(p,x):
    return -jax.nn.log_softmax(h.net.apply(p,x)[:,h.ACT:],axis=-1)[:,1].mean()
g1,g2 = [jax.grad(ce)(params,x) for x in (td,aux)]
assert all(np.all(v==0) for v in jax.tree.leaves(g2["params"]["speaker"]))
assert any(np.any(x!=y) for x,y in zip(jax.tree.leaves(g1),jax.tree.leaves(g2)))
print("PASS: first-step mask, identity, substitution, TD input, auxiliary gradient and speaker isolation")
