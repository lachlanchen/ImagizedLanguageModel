import unittest
from dataclasses import replace
from hashlib import sha256

from scripts.recount_tla_carrier_partition import Line, ancestry, component_key, normalized, partition


def node(*parents, carrier=False):
    return {"class": "BTSTCObject" if carrier else "BTSText",
            "type": "TCObject" if carrier else None, "parents": list(parents)}


def line(key):
    return Line(key, "member", key, frozenset({key}), frozenset(), ((key,),),
                frozenset({key}), frozenset({((key,),)}), 1, False, False)


class CarrierRecountTest(unittest.TestCase):
    def test_all_paths_stop_at_first_carrier(self):
        nodes = {"text": node("a", "b"), "a": node("stone"), "b": node("stone"),
                 "stone": node("irrelevant", carrier=True)}
        self.assertEqual(ancestry(nodes, "text"), ({"stone"}, set()))
        nodes["b"] = node("b", None, "missing", "root")
        nodes["root"] = node()
        self.assertEqual(ancestry(nodes, "text"), ({"stone"}, {"cycle", "missing", "root"}))

    def test_nonrenderable_alternative_and_ambiguous_carrier_bridge(self):
        first = line("published-a")
        second = replace(line("published-b"), targets=frozenset({normalized(" a\u0308  b ")}))
        bridge = replace(line("published-c"), carriers=first.carriers,
                         targets=frozenset({"other", "ä b"}), faults=frozenset({"missing"}),
                         alternatives=2, premium_german=True)
        groups = partition([first, second, bridge, line("separate")])
        group, = [g for g in groups if len(g["ids"]) == 3]
        self.assertEqual(group["split"], "excluded")
        self.assertEqual(group["flags"], {"ancestry": True, "premium_source": False, "premium_german": True})

    def test_hash_and_partial_block(self):
        literal = '["tla-carrier-partition-v1",["a","é"]]'.encode("utf-8")
        self.assertEqual(component_key(["é", "a", "é"]), sha256(literal).hexdigest())
        rows = [line(str(i)) for i in range(6)]
        groups = partition(rows)
        self.assertEqual(groups, partition(rows[::-1]))
        self.assertEqual([g["split"] for g in groups], ["dev", "test", "train", "train", "dev", "test"])


if __name__ == "__main__":
    unittest.main()
