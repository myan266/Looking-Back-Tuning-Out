"""Focused PRR/MOA regressions. Run from jaxmarl_her with the JAX interpreter."""
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

entry = Path(__file__).with_name("her_slk.py")
sys.argv = [str(entry), "--k", "2", "--listener", "attn", "--moa", "1"]
import her_slk as h


def test_weighted_joint():
    count = jax.jit(h.all_message_joint_counts)
    # Ignore t=0 hit and miss alike. Include none as a proper Z stratum.
    pair = jnp.array([[9., 1.], [1., 9.]])
    z = jnp.array([0, 0, 1, 2, 2, 2])
    present = jnp.array([False, True, False, True, False, True])
    c = count(pair, z, present)
    np.testing.assert_allclose(c.sum((1, 2)), [1., 0., 2.], atol=1e-6)
    np.testing.assert_allclose(c.sum(0), 3 * pair / pair.sum(), atol=1e-6)
    np.testing.assert_array_equal(count(pair, z, ~jnp.ones_like(present)), np.zeros((3, 2, 2)))

    # Check conditional MI is not the unconditional pairing statistic. Two
    # updates see disjoint Z strata and use opposing channels. Their marginal
    # channel is independent but each stratum is perfectly informative.
    a = count(jnp.eye(2), jnp.array([0]), jnp.array([True]))
    b = count(1 - jnp.eye(2), jnp.array([1]), jnp.array([True]))
    joint = a + b
    pz = joint.sum((1, 2)) / joint.sum()
    np.testing.assert_allclose(h.mutual_info(joint.sum(0)), 0., atol=1e-6)
    np.testing.assert_allclose((pz * jax.vmap(h.mutual_info)(joint)).sum(), 1., atol=1e-6)


def test_factual_moa_observation():
    ar = jax.vmap(h.listener_obs)
    pos = jnp.arange(16., dtype=jnp.float32).reshape((2, 4, 2))
    swapped = pos.at[:, 2:].set(pos[:, 2:][:, ::-1])
    vel = jnp.ones((2, 2))
    heard = jnp.array([[1., 0.], [0., 1.]])
    t = jnp.array([0, 1])
    replay = ar(swapped, vel, heard[:, ::-1])
    old_logged = h.logged_moa_obs(replay, heard, t)
    got = jax.jit(h.factual_moa_obs)(pos, vel, heard, t)
    factual = ar(pos, vel, heard.at[0].set(0.))
    np.testing.assert_array_equal(got, factual)
    assert not np.array_equal(got, old_logged), "CSR must not leave swapped geometry in the factual auxiliary observation"
    np.testing.assert_array_equal(got, h.logged_moa_obs(ar(pos, vel, heard), heard, t))


def test_compatibility():
    for mode in ("post_all", "post_all_log"):
        # t-switch has to be caught as well as primary runs.
        for flags in (("--methods", mode), ("--methods", "canon", "--after", mode, "--switch_at", "0.5")):
            p = subprocess.run([sys.executable, str(entry), "--moa", "1", *flags],
                               capture_output=True, text=True, check=False)
            assert p.returncode == 2, p.stderr
            assert "requires --moa_message logged" in p.stderr
    try:
        h.make_train(h.CODE["post_all"])
    except ValueError as exc:
        assert "logged observation" in str(exc)
    else:
        raise AssertionError("direct trainer call must also reject the mismatched auxiliary input")


if __name__ == "__main__":
    test_weighted_joint()
    test_factual_moa_observation()
    test_compatibility()
    print("PASS: weighted conditional replay diagnostic, CSR factual observation, legacy identity, and MOA CLI compatibility")
