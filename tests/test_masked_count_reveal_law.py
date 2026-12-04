"""Small exhaustive checks on the actual finite-canvas probability interface."""
import math
import unittest

from ilm import masked_count_definition as motor
from ilm import derivative_ink as ink
from scripts.check_masked_count_reveal import fixture


class TestMaskedRevealLaw(unittest.TestCase):
    def test_complete_canvases_and_absent_surface(self):
        page = ink.source("go","go","-x","a go a")
        alternate = ink.source("went","walk","-ed","walk")
        trainer = motor.Trainer()
        for raw,sense in [(page,"go"),(page,"go a"),(page,"a go go"),
                          (alternate,"a go a"),(alternate,"go go"),(alternate,"go")]:
            trainer.observe(motor.native.Page.read(raw),motor.native.target_words(ink.answer(sense)))
        model = motor.Model(trainer.state())
        session = model.session(page)
        self.assertEqual(len(session.surfaces),2)
        self.assertEqual(session.index.keys(),set((motor.native.key("go"),motor.native.key("a"))))
        for mode in ("infill","left"):
            law = {}
            def draw(canvas,prob):
                if None not in canvas:
                    self.assertNotIn(tuple(canvas),law)
                    law[tuple(canvas)] = prob
                    return
                j,p = session.select(canvas,mode)
                for w,value in zip(session.surfaces,p,strict=True):
                    nxt = canvas.copy()
                    nxt[j] = w
                    draw(nxt,prob*value)
            for length,q in enumerate(session.lengths(),1):
                if q>0:
                    draw([None]*length,q)
            self.assertAlmostEqual(math.fsum(law.values()),1.,places=14)
            self.assertEqual(len(law),2+4+8)
            for words,p in law.items():
                self.assertAlmostEqual(2**-model.score(page,words,mode),p,places=14)
            self.assertTrue(math.isinf(model.score(page,[motor.native.key("absent")],mode)))
            self.assertTrue(math.isinf(model.score(page,(),mode)))
            self.assertTrue(math.isinf(model.score(page,[session.surfaces[0]]*4,mode)))

    def test_adaptive_branch_changes_reveal_order(self):
        out = fixture()
        self.assertEqual(len(out["exhaustive"]["infill"]["orders"]),2)
        self.assertEqual(out["greedy_complete_mass"],"9/25")
        self.assertEqual(out["alternative_complete_mass"],"19/50")
