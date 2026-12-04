"""Native raster and audience isolation checks on constructed TLA strings."""

from io import BytesIO

from PIL import Image
import pytest

from scripts.etym import tla_translation_data as data


def test_sentence_punctuation_spaces_and_visible_ink_roundtrip():
    bank = {}
    text = "  Ä,\u00a0Ö! "
    target = data.encode(text, "target", bank)
    assert [len(w) for w in target] == [0, 0, 2, 2, 0]
    assert target == data.render_known("  A\u0308, Ö! ")
    png = data.pack(target, bank)
    assert data.read(png) == target
    with Image.open(BytesIO(png)) as page:
        assert page.size == (256, 32)
        byte = bank[target[2][0]][0]
        assert page.getpixel((64, 0)) == 255 - byte
    assert data.read(data.pack((), bank)) == ()


@pytest.mark.parametrize(
    "source,reason",
    [
        ("𓅓<g>M12B</g>", "source_markup"),
        ("𓅓\ufe02", "source_variation"),
        ("𓅓\U00013430𓅓", "source_layout"),
        ("𓅓x", "source_nonsign"),
    ],
)
def test_full_sentence_exclusion_preserves_unrepresentable_sign(source, reason):
    with pytest.raises(ValueError, match=reason):
        data.encode(source, "source")


def test_source_cell_and_empty_integrity():
    bank = {}
    seq = data.encode("𓅓 𓅓", "source", bank)
    assert seq[0] == seq[1]
    assert data.read(data.pack(seq, bank)) == seq
    with pytest.raises(ValueError, match="Bad native glyph"):
        data.pack(seq, {seq[0][0]: data.WHITE})
    out = BytesIO()
    Image.new("L", (1, 32), 0).save(out, format="PNG")
    with pytest.raises(ValueError, match="Bad empty"):
        data.read(out.getvalue())


def test_wrong_external_sha_rejected_before_reference_join(tmp_path):
    path = tmp_path / "seal.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="external"):
        next(data.references("test", freeze_path=path, freeze_sha256="0" * 64))
