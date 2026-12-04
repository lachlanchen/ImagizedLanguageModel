from fractions import Fraction

from scripts.etym import hyz_accounts as release
from scripts.etym.prepare_hyz_accounts import align, tokens


def test_local_read_as_and_damage():
    positions, valid = tokens("又(有)[甲]乙")
    assert valid and positions == [("又", "有"), (), ("乙",)]
    score, path = align(["有", None, "乙"], positions)
    assert score == Fraction(2, 3)
    assert [p[0] for p in path] == ["match", "different", "match"]
    assert align(["有"], tokens("又")[0])[0] == 0


def test_swap_is_evidence_with_a_cost():
    score, path = align(["甲", "乙", "丁"], tokens("乙甲丁")[0])
    assert score == Fraction(2, 3)
    assert path == [["swap", 0, 2, 0, 2], ["match", 2, 3, 2, 3]]
    assert align([None], tokens("□")[0])[0] == 0


def test_all_new_addresses_and_both_views():
    from io import BytesIO
    from PIL import Image

    cases = list(release.cases())
    assert len({r["reader_id"] for r in cases}) == len(cases) == 83
    for row in cases:
        assert not row["prior_strict"]
        for kind in ("rubbing", "facsimile"):
            im = Image.open(BytesIO(release.image(row, kind)))
            for cell in row["source"][kind]["crops"]:
                _, _, w, h = cell["xywh"]
                x = cell["strip_x"]
                assert (
                    release.digest(im.crop((x, 0, x + w, h)).tobytes())
                    == cell["gray_sha256"]
                )
