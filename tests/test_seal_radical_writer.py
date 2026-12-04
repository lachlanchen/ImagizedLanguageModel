import itertools
import unittest

import numpy as np

from ilm.seal_radical_writer import Writer, template, VARIABLE


class TestRadicalWriter(unittest.TestCase):
    def setUp(self):
        pairs = [('木','木木也'), ('木','木屬也'), ('魚','木屬也'), ('艸','青也'), ('也','也也')]
        self.writer = Writer([dict(id=str(i), radical=r, gloss=g) for i,(r,g) in enumerate(pairs)])

    def test_routes_and_collisions(self):
        w = self.writer
        q = np.array([0.05, 0.21, 0.24, 0.50])
        mass = w.distribution(q)
        reference = dict.fromkeys(w.surfaces, 0.0)
        for r,t in itertools.product(w.radicals,w.templates):
            i = w.radical_index[r]
            reference[t.replace(VARIABLE,r)] += q[i]*(w.observed[r,t]+8*w.priors[t])/w.denominators[i]
        np.testing.assert_allclose(mass,list(reference.values()),rtol=1e-14,atol=1e-16)
        self.assertAlmostEqual(mass.sum(),1)
        self.assertGreater(reference['魚魚也'],0)
        self.assertNotIn('魚魚也',w.training.values())
        self.assertEqual(template('也','也也'),VARIABLE+'也')
        self.assertTrue(w.explain('木屬也',q)['witness'] in w.training)
        with self.assertRaises(ValueError):
            w.distribution([0,0,0,0])

    def test_source_free_and_controls(self):
        eye = {'radicals':dict.fromkeys(self.writer.radicals,0.25),
               'neighbors':[{'id':'0','weight':0.4},{'id':'1','weight':0.3},{'id':'2','weight':0.3}],
               'nearest_id':'0'}
        arms = self.writer.decode(eye)['arms']
        self.assertEqual(arms['direct']['gloss'],'木屬也')
        self.assertEqual(arms['prior']['gloss'],'木屬也')
        self.assertEqual(arms['nearest']['gloss'],'木木也')
