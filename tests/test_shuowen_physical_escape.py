from fractions import Fraction
import math
import unittest

import numpy as np
from ilm.shuowen_physical_escape import (events, image_cost, longer_wins, mixture_bits,
                                        residual_costs, slot_mode)


class PhysicalTest(unittest.TestCase):
    def test_neighbors_at_borders_and_all_pixels(self):
        ink = np.random.default_rng(42).integers(0, 256, size=1024, dtype=np.uint8).tobytes()
        ctx, residual = events(ink)
        reconstructed = [ink[0]]
        for i, (c, res) in enumerate(zip(ctx, residual), 1):
            y, x = divmod(i, 32)
            left = reconstructed[i-1] if x else 0
            above = reconstructed[i-32] if y else 0
            diagonal = reconstructed[i-33] if x and y else 0
            bins = (y//8, x//8, left//64, above//64, min(3, abs(left-above)//32))
            self.assertEqual(c, sum(b * 4**j for j, b in enumerate(reversed(bins))))
            prediction = sorted((left, above, left + above - diagonal))[1]
            reconstructed.append((int(res) + prediction) % 256)
        self.assertEqual(ink, bytes(reconstructed))

    def test_smoothing_and_unseen_tile(self):
        local = np.zeros((1024, 256), dtype=np.uint32)
        ctx, res = events(bytes(1024))
        np.add.at(local, (ctx, res), 3)
        global_counts = local.sum(axis=0)
        costs = residual_costs(local, global_counts)
        np.testing.assert_allclose(np.exp2(-costs).sum(axis=1), 1)
        self.assertLess(image_cost(costs, bytes(1024)), 16)
        self.assertGreater(image_cost(costs, bytes([255, 0])*512), 8)
        self.assertEqual(image_cost(np.full((1024,256), 8.), bytes(1024)),8192)
        self.assertEqual(mixture_bits(0., 5000), 5010)
        self.assertAlmostEqual(2**-mixture_bits(.25, 8), (1023*.25+1/256)/1024)
        with self.assertRaises(ValueError):
            events(b"bad")

    def test_ranking_preserves_a_tiny_prior(self):
        # Equal empirical masses: exp2(-2000) underflows yet the prior decides.
        self.assertEqual(slot_mode(np.array([.5,.5]), np.array([2100.,2000.])), 1)
        self.assertEqual(slot_mode(np.array([.5,.5]), np.array([2000.,2000.])), 0)
        # Both signs of the tradeoff between empirical and image probability.
        for x in (.5000001,.500001,.50001,.501):
            ps, bs = np.array([x,1-x]), np.array([12.,8.])
            expected = np.argmax(1023*ps+np.exp2(-bs))
            self.assertEqual(slot_mode(ps,bs),expected)
        rng = np.random.default_rng(123)
        for _ in range(30):
            law = rng.dirichlet(np.ones(8)*1000000000)
            bits = rng.integers(8,30,size=8)
            self.assertEqual(slot_mode(law,bits),np.argmax(1023*law+np.exp2(-bits)))
        self.assertFalse(longer_wins(1, 2, {1:1, 2:1}, [.5]*4,[9000.]*4))
        for n in range(2,5):
            lengths = {1:1,n:64}
            empirical = [.5,.25,.5,.5]
            bits = [8,9,10,11]
            ratio = Fraction(64*2**n+1, 2**n) / Fraction(3,2)
            for i in range(1,n):
                ratio *= (1023*Fraction(empirical[i])+Fraction(1,2**bits[i]))/1024
            self.assertEqual(longer_wins(1,n,lengths,empirical,bits),ratio>1)
