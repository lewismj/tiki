"""permute_net.py: a reordered network evaluates exactly as the original, and the orders it finds are
permutations that make fewer groups nonzero."""

import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from permute_net import GROUP, active_pairs, greedy_order, nonzero_group_share, permuted, sorted_order
from tests.test_cross_check import FENS, random_model
from tiki_nnue import binary
from tiki_nnue.export import quantise, quantised_eval, read_network, write_network
from tiki_nnue.model import THREAT_WIDTH


class PermuteNetTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.network = quantise(random_model(5, factoriser=True))

    def test_reordered_network_evaluates_the_same(self):
        pairs = self.network["ft_bias"].shape[0] // 2
        order = np.random.default_rng(2).permutation(pairs)
        reordered = permuted(self.network, order)
        for fen in FENS:
            self.assertEqual(quantised_eval(self.network, fen), quantised_eval(reordered, fen), fen)

    def test_reordered_threat_network_evaluates_the_same(self):
        """Threat pairs reordered among themselves and the rest among themselves, as main does."""
        network = quantise(random_model(6, factoriser=True, threats=True))
        pairs = network["ft_bias"].shape[0] // 2
        split = THREAT_WIDTH // 2
        rng = np.random.default_rng(7)
        order = np.concatenate([rng.permutation(split), split + rng.permutation(pairs - split)])
        reordered = permuted(network, order)
        for fen in FENS:
            self.assertEqual(quantised_eval(network, fen), quantised_eval(reordered, fen), fen)

    def test_reordered_network_survives_the_file_format(self):
        pairs = self.network["ft_bias"].shape[0] // 2
        reordered = permuted(self.network, np.random.default_rng(3).permutation(pairs))
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "net.nnue")
            write_network(reordered, path)
            loaded = read_network(path)
        for name, values in reordered.items():
            np.testing.assert_array_equal(values, loaded[name], name)

    def test_active_pairs_match_the_first_layer_inputs(self):
        records = binary.encode([f"{fen} | 0 | 0.5" for fen in FENS[:4]])
        active = active_pairs(self.network, records)
        self.assertEqual(active.shape, (2 * len(records), self.network["ft_bias"].shape[0] // 2))
        self.assertTrue(active.any())

    def test_orders_are_permutations_that_cut_nonzero_groups(self):
        # Pairs that are nonzero together, spread over different groups as trained.
        rng = np.random.default_rng(4)
        pairs, samples = 64, 2000
        together = rng.random((samples, pairs // GROUP)) < 0.2
        active = np.zeros((samples, pairs), dtype=bool)
        spread = rng.permutation(pairs)
        for k in range(pairs):
            active[:, spread[k]] = together[:, k // GROUP] & (rng.random(samples) < 0.9)
        identity = np.arange(pairs)
        for order in (greedy_order(active), sorted_order(active)):
            self.assertEqual(sorted(order.tolist()), identity.tolist())
            self.assertLessEqual(nonzero_group_share(active, order), nonzero_group_share(active, identity))
        self.assertLess(nonzero_group_share(active, greedy_order(active)), 0.25)


if __name__ == "__main__":
    unittest.main()
