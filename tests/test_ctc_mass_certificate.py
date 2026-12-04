from collections import Counter
from itertools import product
import math
import unittest

from ilm.ctc_mass_certificate import certify


def collapse(path):
    return "".join(chr(96+k) for i,k in enumerate(path) if k and (i == 0 or path[i-1] != k))


def exhaustive(rows, keep=None):
    full, survived = Counter(), Counter()
    lost = [0]*len(rows)
    for path in product(range(len(rows[0])), repeat=len(rows)):
        w = math.prod(row[k] for row,k in zip(rows,path))
        word = collapse(path)
        full[word] += w
        for i in range(len(rows)):
            if keep is not None and collapse(path[:i+1]) not in keep[i]:
                lost[i] += w
                break
        else:
            survived[word] += w
    return full, survived, lost


def label(word):
    if not word:
        return None
    return (word[0], "-x")


class TestCTCMass(unittest.TestCase):
    def test_restriction_and_first_pruning_against_path_enumeration(self):
        rows = [[1,3,2],[2,1,1],[1,4,0],[3,2,1],[2,1,3]]
        keep = [{"a","b"},{"" ,"a","ab"},{"a","ab","aa"},{"ab","aba"},{"ab","abab"}]
        full, survivors, loss = exhaustive(rows, keep)
        nominated = {"", "a", "aa", "ba", "bbb", "ababab"}
        r = certify(rows, nominated, label, kept_by_frame=keep)
        self.assertEqual(list(map(int,r["beam"]["first_drop_at_frame"])),loss)
        self.assertEqual({k:int(v) for k,v in r["beam"]["surviving_paths"].items()},
                         {k:v for k,v in survivors.items() if v})
        self.assertEqual(int(r["beam"]["discarded"]),sum(loss))
        self.assertLess(int(r["residual"]),sum(loss))
        for s,n in r["spelling_numerators"].items():
            self.assertEqual(int(n),full[s])
        for item in r["groups"]:
            authentic = sum(p for s,p in full.items() if label(s) == item["value"])
            self.assertLessEqual(int(item["lower"]),authentic)
            self.assertGreaterEqual(int(item["upper"]),authentic)

    def test_greedy_path_is_not_the_map_spelling(self):
        r = certify([[3,2],[3,2]], [""], label, beam_width=1)
        self.assertEqual(r["head_choice"]["value"],"")           # pruned beam
        self.assertFalse(r["head_choice"]["certified"])
        recovered = certify([[3,2],[3,2]], ["","a"],label,beam_width=1)
        self.assertEqual(recovered["spelling_numerators"],{"":"9","a":"16"})
        self.assertTrue(recovered["head_choice"]["certified"])
        self.assertEqual(recovered["head_choice"]["value"],"a")
        self.assertEqual(recovered["residual"],"0")

    def test_multiple_spellings_can_certify_one_joint_decision(self):
        classify = lambda s: None if not s else ("base","-x")
        r = certify([[3,2,2]], ["","a","b","b"],classify)
        self.assertEqual(r["pair_choice"],dict(value=("base","-x"),certified=True,rival_upper="3"))
        self.assertEqual(r["head_choice"]["value"],"")
        r = certify([[2,1,1]], ["a","b",""],classify)
        self.assertEqual(r["pair_choice"]["value"],("base","-x"))
        self.assertFalse(r["pair_choice"]["certified"])           # abstention tied, sorted last
        r = certify([[3,2,2]], ["a","b"],lambda s:None)
        self.assertIsNone(r["pair_choice"]["value"])
        self.assertTrue(r["pair_choice"]["certified"])

    def test_repeats_empty_zero_and_exact_binary_input(self):
        r = certify([[0.,1.],[0.,1.],[1.,0.],[0.,1.]], ["a","aa","aaa"], label)
        self.assertEqual(r["spelling_numerators"],{"a":"0","aa":"1","aaa":"0"})
        self.assertEqual(certify([],["","b"],label)["spelling_numerators"],{"":"1","b":"0"})
        tiny = 2.**-70
        r = certify([[1.,tiny]], ["","a"],label)
        self.assertEqual(int(r["denominator"]),2**70+1)
        self.assertEqual(int(r["spelling_numerators"]["a"]),1)

    def test_all_certified_results_agree_with_exhaustive_map(self):
        frames = ([1,1,1],[3,1,2],[1,0,2],[0,1,0])
        for rows in product(frames, repeat=3):
            full, _, _ = exhaustive(rows)
            true_groups = Counter()
            for s,n in full.items():
                true_groups[label(s)] += n
            for width in (1,2,4):
                r = certify(rows,["aa",""],label,beam_width=width)
                for choice,law in [(r["pair_choice"],true_groups),(r["head_choice"],full)]:
                    if choice["certified"]:
                        best = choice["value"]
                        self.assertTrue(all(law[best]>n for s,n in law.items() if s!=best))

    def test_invalid_frames_and_trace(self):
        for row in ([0,0],[1,-1],[float("nan"),1],[float("inf"),1]):
            with self.assertRaises(ValueError):
                certify([row],[],label)
        with self.assertRaises(ValueError):
            certify([[1,1]],[],label,kept_by_frame=[])
        with self.assertRaises(ValueError):
            certify([[1,1]],["b"],label)
