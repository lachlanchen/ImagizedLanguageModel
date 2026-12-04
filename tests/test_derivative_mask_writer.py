import unittest

import numpy as np
import torch
from ilm import derivative_ink as ink
from ilm.derivative_mask_writer import Network,Writer,attached_mass,pool_surfaces,source_addresses


class MaskedDefinitionTest(unittest.TestCase):
    def test_optical_rows_and_affix(self):
        fields=("unsound","sound","un-","free from fault")
        self.assertEqual(list(ink.read_source(ink.source(*fields)).values()),list(fields))
        self.assertEqual(ink.read_answer(ink.answer(ink.ALPHABET)),ink.normalized(ink.ALPHABET))
        self.assertEqual(ink.read_answer(ink.answer("")),"")

    def test_unknown_addresses_and_collisions(self):
        self.assertEqual(source_addresses(["elm","oak","elm","a"],{"a":2},{"a":1}),
                         ([0,0,0,2],[2,3,2,1],["elm","oak"]))
        gen=torch.tensor([[[0.,2.],[1.,0.]]],dtype=torch.float64,requires_grad=True)
        ptr=torch.tensor([[[1.,2.,0.,8.],[0.,2.,1.,7.]]],dtype=torch.float64,requires_grad=True)
        gate=torch.tensor([[.3,-.2]],dtype=torch.float64,requires_grad=True)
        ids=torch.tensor([[1,2,2,0]])
        pad=torch.tensor([[False,False,False,True]])
        target=torch.tensor([[2,1]])
        pool=pool_surfaces(gen,ptr,gate,ids,pad,3)
        exact=pool.gather(2,target.unsqueeze(-1)).squeeze(-1)
        fast=attached_mass(gen,ptr,gate,ids,pad,target)
        torch.testing.assert_close(pool.sum(-1),torch.ones_like(gate))
        torch.testing.assert_close(exact,fast)
        for a,b in zip(torch.autograd.grad(exact.sum(),(gen,ptr,gate),retain_graph=True),
                       torch.autograd.grad(fast.sum(),(gen,ptr,gate))):
            torch.testing.assert_close(a,b)

    def test_committed_surface_and_stop(self):
        torch.manual_seed(2)
        writer=Writer(Network(np.zeros((3,ink.FEATURES)),2,16),["oak"],["oak"])
        page=ink.source("oaken","oak","-en","wood of oak")
        r=writer.predict(page)
        all_sites=[i for s in r["trace"]["stages"] for i in s["committed"]]
        self.assertEqual(sorted(all_sites),list(range(r["trace"]["count"])))
        self.assertEqual(ink.read_answer(r["png"]),r["text"])
