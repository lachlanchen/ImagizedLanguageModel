import math
import random
import unittest

from ilm.definition_count import BASE, BOS, EOS, HEAD, NEXT, START, Model, Page, Roles
from ilm.definition_count_sparse import CountGroup, SparseModel


class TestSparseChoice(unittest.TestCase):
    def test_rounded_tie_block(self):
        unit = math.ulp(.5)
        words = [b"a",b"b",b"m",b"z"]
        terms = dict(zip(words,[.1*unit,.7*unit,.9*unit,1.4*unit]))
        bucket = CountGroup(13,words,terms)
        for base in [0.,.25,.5,1.,128.]:
            top = max(base+v for v in terms.values())
            expected = min(w for w,v in terms.items() if base+v==top)
            self.assertEqual(bucket.representative(base,top),expected)
        self.assertEqual(bucket.representative(.5,.5+unit),b"b")

    def test_root_address_order_changes_actual_tie(self):
        words = [b"\x01"*12,b"\x02"*12]
        page = Page(words[1],words[1],b"aff",())
        count = 2**54
        literal_first = [(0,count),(1,count),(BASE,1),(HEAD,1),(EOS,1)]
        copies_first = [literal_first[i] for i in (0,2,3,1,4)]
        for rows,expected in [(literal_first,words[0]),(copies_first,words[1])]:
            args = "ordered",words,[100]*94,1000,{(b"",()):dict(rows)}
            roles = Roles(page,"ordered")
            self.assertEqual(Model(*args).choose(roles,START),expected)
            self.assertEqual(SparseModel(*args).choose(roles,START),expected)

    def test_sparse_correction_and_masked_addresses(self):
        rng = random.Random(36591)
        words = [bytes([k])*3 for k in range(12)]
        actions = [EOS,BASE,HEAD,NEXT,-6,-7,-8,-9,*range(len(words))]
        histories = [(BOS,BOS),(BOS,HEAD),(HEAD,BASE),(BASE,NEXT)]
        self.asserted_steps = 0
        for trial in range(8):
            tables = {}
            rng.shuffle(actions)
            tables[b"",()] = {a:rng.randrange(1,30) for a in actions}
            for h in [(),*histories,*set(h[-1:] for h in histories)]:
                chosen = rng.sample(actions,4)
                tables[b"aff",h] = {a:rng.randrange(1,150) for a in chosen}
            for arm in ("ordered","bag","plain"):
                args = arm,words,[i+1 for i in range(94)],200,tables
                dense,sparse = Model(*args),SparseModel(*args)
                gloss = (words[2],words[2],b"\x2a") if trial%2 else ()
                page = Page(words[0],words[0],b"aff",gloss)
                roles = Roles(page,arm)
                for ptr in (None,*range(len(roles.gloss))):
                    for h in histories:
                        self.assertEqual(sparse.choose(roles,(h,ptr)),dense.choose(roles,(h,ptr)))
                        self.asserted_steps += 1
        self.assertGreaterEqual(self.asserted_steps,160)

    def test_eos_first_and_no_root_literal(self):
        # The escape of a long word is too small to alter the rounded total.
        w = b"\x01"*22
        args = "plain",[w],[100]*94,1000,{(b"",()):{BASE:1,EOS:1,-8:50}}
        page = Page(w,w,b"a",())
        roles = Roles(page,"plain")
        self.assertIsNone(Model(*args).choose(roles,START))
        self.assertIsNone(SparseModel(*args).choose(roles,START))

    def test_escape_winner(self):
        # Enough equiprobable long literals that the most frequent escape
        # character beats the individual counted masses.
        words = [bytes([i,j,0]) for i in range(40) for j in range(40)]
        counts = {i:1 for i in range(len(words))}
        counts[EOS] = 1
        args = "ordered",words,[9000]+[0]*93,5500,{(b"",()):counts}
        roles = Roles(Page(words[0],words[1],b"a",()),"ordered")
        self.assertEqual(Model(*args).choose(roles,START),b"\x00")
        self.assertEqual(SparseModel(*args).choose(roles,START),b"\x00")
