from hashlib import sha256

import numpy as np
from PIL import Image

from ilm.seal_gloss import canonical
from ilm.seal_gloss_reader import SealReader
from ilm.seal_lexical_lookup import ERROR, FIELDS, LexicalLookup, approximate_scores, possible_rows


class FixtureReader:
    record = SealReader.record

    def __init__(self, rows, hashes):
        self.fixed = np.zeros((len(rows), 324), np.float32)
        self.fixed[:, :2] = rows
        self.embeddings = np.zeros((len(rows), 96), np.float32)
        self.hashes = np.array(hashes)
        self.rows = [dict(head=str(i), ref=f"ref-{i}") for i in range(len(rows))]
        self.entries = {r["head"]: dict(gloss="alias", id=i, text="entry")
                        for i, r in enumerate(self.rows)}

    def query_vectors(self, mask):
        fixed = np.zeros(324, np.float32)
        fixed[:2] = 0.5
        return fixed, np.zeros(96, np.float32)


def picture():
    return Image.fromarray(np.array([[255, 0], [255, 255]], np.uint8))


def test_duplicate_image_exclusion_and_address_tie():
    image = picture()
    address = sha256(canonical(image).tobytes()).hexdigest()
    reader = FixtureReader([(1, 0)] * 2 + [(0.25, 0)] * 2, [address, address, "a", "b"])
    record, diag = LexicalLookup(reader).read_with_diagnostics(image)
    assert record == dict(head="2", gloss="alias", xu_id=2, text="entry", ref="ref-2", visual_head="2")
    assert diag == dict(route="dense_ambiguous", retained=2, status="read", excluded=2)


def test_rounding_hides_the_later_winner():
    reader = FixtureReader([(0.5, 0), (0.5, 2**-26)], ["a", "b"])
    assert np.ptp(approximate_scores(reader, *reader.query_vectors(None))) == 0
    record, diag = LexicalLookup(reader).read_with_diagnostics(picture())
    assert record["ref"] == "ref-1"
    assert diag["route"] == "dense_ambiguous"


def test_certified_and_norm_guard_fallback():
    reader = FixtureReader([(0.5, 0), (0.25, 0)], ["a", "b"])
    record, diag = LexicalLookup(reader).read_with_diagnostics(picture())
    assert record["ref"] == "ref-0" and diag["route"] == "certified"
    reader.fixed[1, 0] = 2
    record, diag = LexicalLookup(reader).read_with_diagnostics(picture())
    assert record["ref"] == "ref-1" and diag["route"] == "dense_guard"


def test_blank_and_no_eligible():
    image = picture()
    address = sha256(canonical(image).tobytes()).hexdigest()
    lookup = LexicalLookup(FixtureReader([(1, 0)], [address]))
    record, diag = lookup.read_with_diagnostics(Image.new("L", (2, 2), 255))
    assert record == dict.fromkeys(FIELDS) and diag == dict(status="empty", excluded=0, retained=0, route="empty")
    record, diag = lookup.read_with_diagnostics(image)
    assert record == dict.fromkeys(FIELDS) and diag == dict(status="read", excluded=1, retained=0, route="no_eligible")


def test_possible_rows_includes_boundary():
    scores = np.array([0.5, 0.5 - 2 * ERROR, 0.5 - 3 * ERROR, 1])
    assert possible_rows(scores, np.arange(3)).tolist() == [0, 1]
