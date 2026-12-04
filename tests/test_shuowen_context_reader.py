from hashlib import sha256
from io import BytesIO
from itertools import product
import math
import unittest

import numpy as np
from PIL import Image

from ilm.seal_gloss_ink import Ink, NEGATIVE
from ilm.shuowen_context_reader import MASK, Model, build_counts, context_cells


class Eye:
    radicals = ["A", "B"]

    def predict(self, image):
        return {"nearest_id": "example", "radicals": {"A": .8, "B": .2}}


def strip(*tiles):
    canvas = Image.new("L", (32 * len(tiles), 32))
    for i, tile in enumerate(tiles):
        cell = Image.frombytes("L", (32, 32), tile.translate(NEGATIVE))
        canvas.paste(cell, (i * 32, 0))
    out = BytesIO()
    canvas.save(out, format="PNG")
    return out.getvalue()


class ReaderTest(unittest.TestCase):
    def setUp(self):
        self.raw = [bytes([i]) * 1024 for i in [10, 20, 30, 40]]
        self.keys = [sha256(v).hexdigest() for v in self.raw]
        palette = dict(zip(self.keys, self.raw))
        lookup = dict(zip("甲乙也", self.keys[:3]))
        lookup["丙"] = self.keys[0]
        self.ink = Ink(lookup, {k: v for k, v in palette.items() if k in lookup.values()})
        self.left = strip(self.raw[0], MASK, self.raw[1])
        self.right = strip(self.raw[1], MASK, self.raw[0])
        entries = [dict(id=str(i), radical=r, gloss=g) for i, (r, g) in enumerate(
            [("A", "甲也"), ("A", "丙也"), ("B", "乙也"), ("B", "乙乙也"),
             ("A", "甲乙甲甲也"), ("B", "乙乙乙乙乙也")])]
        examples = [r | {"context_png": self.left if r["radical"] == "A" else self.right} for r in entries]
        self.counts = build_counts(entries, examples, self.ink)
        self.model = Model(self.counts, self.ink, Eye())

    def test_bag_and_order(self):
        for mode in ("ordered", "bag", "context", "exchanged", "image"):
            first = self.model.features(b"x", self.left, mode)
            second = self.model.features(b"x", self.right, mode)
            a, b = self.model._empirical(first), self.model._empirical(second)
            np.testing.assert_allclose(a.sum(axis=1), 1, atol=1e-14)
            if mode in ("bag", "image"):
                np.testing.assert_array_equal(a, b)
            else:
                self.assertFalse(np.array_equal(a, b))
        image = self.model.features(b"x", None, "image")
        for quote in (None, strip(MASK, self.raw[3])):
            state = self.model.features(b"x", quote, "ordered")
            np.testing.assert_array_equal(self.model._empirical(image), self.model._empirical(state))
        self.assertEqual(context_cells(self.left), [self.keys[0], None, self.keys[1]])
        with self.assertRaises(ValueError):
            context_cells(strip(MASK, MASK))

    def test_open_tail_and_exact_mode(self):
        state = self.model.features(b"x", self.left)
        self.assertEqual(self.model.score_details(state, [self.raw[3]])["glyph_bits"], [8202])
        self.assertEqual(self.model.score(state, [self.keys[3]] * 1200),
                         self.model._length_bits(1200) + 1200*8202)
        self.assertTrue(math.isinf(self.model.score(state, [])))
        self.assertAlmostEqual(sum(2**-self.model._length_bits(n) for n in range(1, 100)), 1)
        answer = self.model.free(state)
        self.assertEqual(self.model.score(state, answer["body_keys"]), answer["bits"])
        enumerated = min(self.model.score(state, seq) for n in range(1, 8)
                         for seq in product(self.model.keys, repeat=n))
        self.assertEqual(answer["bits"], enumerated)
        self.assertEqual(answer["png"], self.ink.render(answer["gloss"]))
        self.assertEqual(self.counts["readings"][self.keys[0]], sorted(["甲", "丙"]))
        self.assertEqual(self.model.printed[self.model.index[self.keys[0]]], min("甲丙"))

    def test_conditional_probabilities(self):
        # Independently apply each smoothing level at body position 1.
        state = self.model.features(b"x", self.left)
        target = self.keys[0]
        key_left, key_right = self.keys[:2]
        base = .8 * ((3 + 8*.5)/11) + .2 * ((0 + 8*.5)/11)
        feature_prob = []
        for key in (key_left, key_right, "-1/"+key_left, "1/"+key_right):
            counts = self.counts["features"][key][0]
            feature_prob.append((counts[target] + 4 * base)/(sum(counts.values()) + 4))
        expected = sum(feature_prob) / 4
        empirical = self.model._empirical(state)[0, self.model.index[target]]
        self.assertAlmostEqual(expected, empirical)
        self.assertAlmostEqual(self.model.score_details(state, [target])["glyph_bits"][0],
                               -math.log2(expected * 1023/1024))
