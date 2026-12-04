from itertools import product
import unittest

import numpy as np
from scipy import sparse
import torch

from ilm.oracle_account_reader import Language, SignNet, pixels
from scripts.train_oracle_account_reader import training_data


class OracleAccountTest(unittest.TestCase):
    def test_enumerated_paths_and_permutations(self):
        n = np.array([7,3])
        counts = np.array([[1,6],[0,1]])
        lang = Language(n, sparse.csr_matrix(counts))
        p = n/n.sum()
        trans = (counts+8*p)/(counts.sum(1)[:,None]+8)
        q = np.array([[.7,.3],[.15,.85],[.7,.3]])
        marginal = np.zeros_like(q)
        for path in product(range(2), repeat=3):
            a,b,c = path
            weight = p[a]*trans[a,b]*trans[b,c]*np.prod(q[range(3),path]/p[list(path)])
            marginal[range(3),path] += weight
        np.testing.assert_allclose(lang.posterior(q), marginal/marginal.sum(1)[:,None])
        methods = lang.all_orders(q,[b"z",b"a",b"z"])
        np.testing.assert_array_equal(methods["bag"][0], methods["bag"][2])
        perm = [1,2,0]
        np.testing.assert_array_equal(methods["bag"][perm], lang.all_orders(q[perm],[b"a",b"z",b"z"])["bag"])
        self.assertFalse(np.allclose(methods["context"],methods["reverse"]))

    def test_pixel_and_batch_shapes(self):
        cells = np.full((3,64,64),8,dtype=np.uint8)
        cells[0,30,30] = 200
        x = pixels(cells,"rubbing")
        self.assertEqual(x[0,30,30],1)
        self.assertTrue((x[1:]==0).all())
        imgs = torch.from_numpy(x)[None].repeat(2,1,1,1)
        ix = torch.tensor([1,0,2])
        batch = imgs[torch.tensor([0,1,1]),ix,None]
        self.assertEqual(SignNet(10)(batch).shape,(3,10))

    def test_counts_skip_unlabelled(self):
        row = dict(start=8,cells=[dict(facsimile="s",rubbing=None)]*4,
                   labels=[["a","我"],[None,None],["b","用"],["a","我"]])
        offsets, _, _, classes, counts = training_data([row])
        self.assertEqual(offsets.tolist(),[8,10,11])
        self.assertEqual(classes[0]["frequency"],2)
        self.assertEqual(counts.toarray().tolist(),[[0,0],[1,0]])
