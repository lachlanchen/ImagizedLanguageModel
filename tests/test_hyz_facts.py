import unittest
from ilm.hyz_factual_reader import Facts, features


class FactsTest(unittest.TestCase):
    def test_order_and_reloaded_bank(self):
        lines = [["A","B"], ["A","B"], ["B","A"], ["B","A"]]
        ordered = [features(s,True) for s in lines]
        unordered = [features(s,False) for s in lines]
        answers = ["rain","rain","hunt","hunt"]
        model = Facts(**Facts.fit(ordered,answers).serialize())
        self.assertEqual([model.predict(doc) for doc in ordered],answers)
        self.assertEqual([Facts.fit(unordered,answers).predict(d) for d in unordered],["hunt"]*4)
        self.assertIsNone(Facts.fit([],[]).predict(ordered[0]))
