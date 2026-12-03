"""Exercise the paired scoring path with a fixed synthetic writer and no fit."""

from io import BytesIO
from zipfile import ZipFile

from ilm.visual_lm.grounded_ink import render_answer
from ilm.visual_lm.natural_reason import picture
from scripts.eval_visual_splice_specimens import ARMS, evaluate, select_word, summarize
from scripts.fit_visual_spans import Images


def tile(value):
    return bytes([value]) * 1024


class FixedWriter:
    period = tile(30)

    def plan(self, words):
        end = 0 if words[0] == tile(42) else 1
        return 2, 3, 0, end

    def write(self, words, *, copy=True):
        c, r, s, e = self.plan(words)
        return words[:c] + (self.period,), (words[s:e] if copy else ()) + words[r:]


def test_registered_selection_depends_only_on_source_and_references():
    long = tile(2) * 3
    later = tile(3) * 3
    words = (tile(1), long, later, tile(4))
    targets = (words[:3], words)
    assert select_word(words, targets, (3, 3, 0, 3)) == (1, None)
    assert select_word(words, (words[:3], (long, long, later)), (3, 3, 0, 3)) == (2, None)
    assert select_word(words, targets, (3, 3, 0, 0))[0] is None
    assert select_word(words, targets, None)[0] is None


def test_both_substitutions_mirrored_control_and_partial_loss():
    writer = FixedWriter()
    words = (tile(1) * 3, tile(2), tile(3), tile(4))
    targets = writer.write(words)
    with ZipFile(BytesIO(), "w") as archive:
        images = Images(archive)
        frozen = dict(plan=list(writer.plan(words)), source=images.add(picture(words)), arms={
            arm: dict(image=images.add(render_answer(writer.write(words, copy=arm == "copy"))))
            for arm in ARMS
        })
        rows = [(dict(id="fixture", position=0), words, targets, frozen)]
        cases = evaluate(rows, writer, (tile(41), tile(42)), images)
    views = cases[0]["views"]
    assert views["yan"]["arms"]["copy"]["occurrences"] == [1, 1]
    assert views["zhong"]["arms"]["copy"]["occurrences"] == [1, 0]
    summary = summarize(cases)
    assert summary["copy"]["english_vs_both"]["english_only"] == 1
    for metric in ("once_in_each", "equals_substituted_english", "exact_reference"):
        assert summary["copy"]["by_view"]["yan"][metric] == 1
        assert summary["copy"]["by_view"]["zhong"][metric] == 0
    assert summary["plan_stability"]["yan"]["all_four"] == 1
    assert summary["plan_stability"]["zhong"]["end"] == 0
    assert summary["no_copy"]["both_substitutions"]["equals_substituted_english"] == 1
    assert summary["no_copy"]["both_substitutions"]["once_in_each"] == 0
