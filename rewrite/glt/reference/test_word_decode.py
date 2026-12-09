"""Regression tests for extra vocabulary entries in GLT reference."""
import sys
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

with patch.object(sys, "argv", ["her_ref.py"]):
    from her_ref import decode_loss, spare_word_partners, word_meanings


class DecodeTest(unittest.TestCase):
    def test_only_used_and_validly_paired_words_contribute(self):
        words = jnp.array([6, 6, 4])
        partner, has_partner, used = spare_word_partners(words)
        meaning, owners = word_meanings(words, partner, used)
        np.testing.assert_array_equal(jnp.flatnonzero(used), [4, 6])
        np.testing.assert_array_equal(jnp.flatnonzero(has_partner), [0])
        np.testing.assert_array_equal(meaning[jnp.array([4, 6, 0])], [2, 0, 1])
        np.testing.assert_array_equal(owners, [True, False, True])
        errors = jnp.full((10,), 100.0).at[4].set(1).at[6].set(3).at[0].set(8)
        self.assertAlmostEqual(float(decode_loss(errors, used, has_partner, False)), 4.0)
        self.assertAlmostEqual(float(decode_loss(errors, used, has_partner, True)), 10.0)
        for split in (False, True):
            grad = jax.grad(lambda e: decode_loss(e, used, has_partner, split))(errors)
            np.testing.assert_array_equal(np.asarray(grad)[~np.asarray(used | has_partner)], np.zeros(7))

    def test_all_unmatched_in_batch_gives_zero_loss_and_gradient(self):
        words = jnp.array([6, 5, 4])
        _, has_partner, used = spare_word_partners(words)
        heard = jnp.array([0, 1, 9])
        for split in (False, True):
            loss = lambda e: decode_loss(e, used[heard], has_partner[heard], split)
            errors = jnp.array([4.0, 7.0, 10.0])
            self.assertEqual(float(loss(errors)), 0)
            np.testing.assert_array_equal(jax.grad(loss)(errors), np.zeros(3))


if __name__ == "__main__":
    unittest.main()
