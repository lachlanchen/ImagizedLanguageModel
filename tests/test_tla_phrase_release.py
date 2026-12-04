from types import SimpleNamespace
import unittest

from scripts.account_tla_phrase_translation import pair_test, summary
from scripts.freeze_tla_phrase_translation import attach_donors, path_summary


class PhraseReleaseTest(unittest.TestCase):
    def test_paired_quality_and_latency_have_separate_denominators(self):
        self.assertEqual(pair_test(0, 0), 1)
        self.assertEqual(pair_test(5, 0), 1 / 32)
        rows = [
            dict(
                native_seconds=2.0,
                relay_online_seconds=t,
                novel=True,
                path="multiple_emitting_phrases",
                grades={
                    role: {"context": c, "relay": q}
                    for role in ("primary", "secondary")
                },
            )
            for t, c, q in ((24, True, False), (None, False, True), (2, False, False))
        ]
        result = summary(rows)
        self.assertEqual(
            (result["n"], result["measured"], result["ratio_summed"]), (3, 2, 6.5)
        )
        self.assertEqual(result["pairs_above_tenfold"], 1)
        self.assertEqual(result["readers"]["primary"]["sign_test_native_better"], 0.75)

    def test_native_word_slots_and_silent_witness(self):
        training = {
            "r": SimpleNamespace(
                component="c", source=(("x",), (), ("b",)), target=(("u",), (), ("v",))
            )
        }

        def edge(start, stop, out, ids):
            return dict(
                start=start,
                end=start + 1,
                out_start=out,
                out_end=out + len(ids),
                target_ids=ids,
                witness=dict(
                    id="r",
                    component="c",
                    source=[start, start + 1],
                    target=[stop, stop + len(ids)],
                ),
            )

        path = [edge(0, 0, 0, [0, 1, 2]), edge(1, 3, 3, [])]

        def expand(ids):
            return [training["r"].target[i] for i in ids]

        args = (training["r"].target, (("a",), ("b",)), path, training, expand)
        self.assertEqual(
            path_summary(*args),
            dict(emitting_edges=1, different_witness_spelling=1, silent_edges=1),
        )
        path[0]["out_end"] -= 1
        with self.assertRaisesRegex(ValueError, "output span"):
            path_summary(*args)

    def test_exchange_skips_component_and_wraps(self):
        rows = [
            dict(id=i, component=c, donor_id=d, arms=dict(context={"png": i}))
            for i, c, d in [("a", 1, "c"), ("b", 1, "c"), ("c", 2, "a")]
        ]
        attach_donors(rows)
        self.assertEqual([r["arms"]["exchanged"]["png"] for r in rows], ["c", "c", "a"])
        rows[2]["donor_id"] = "b"
        with self.assertRaisesRegex(ValueError, "donor"):
            attach_donors(rows)
