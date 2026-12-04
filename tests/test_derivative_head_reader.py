from io import BytesIO
from unittest.mock import Mock, patch

from PIL import Image
import pytest

from ilm import derivative_ink as ink
from ilm import derivative_head_reader as reader


def pack(image):
    result = BytesIO()
    image.save(result, format="PNG")
    return result.getvalue()


def test_crop_is_only_head_pixels():
    head = ink.answer("starkly")
    for gloss in ("short", "much longer than the first field of this page"):
        page = ink.source("starkly", "other", "-er", gloss)
        assert reader.crop_head(page) == head
    assert reader.read_head(head) == "starkly"
    with pytest.raises(ValueError):
        reader.read_head(page)
    with pytest.raises(ValueError):
        reader.crop_head(head)


def test_native_front_end_rejects_noncanonical_cells():
    with Image.open(BytesIO(ink.answer("starkly"))) as original:
        changed = original.copy()
        changed.putpixel((0, 0), 254)
        bad = [pack(changed), pack(original.convert("RGB"))]
    bad += [
        ink.answer(""),
        ink.answer("two words"),
        ink.answer("a" * 33),
        ink.render(["starkly"], "alternate"),
    ]
    for png in bad:
        with pytest.raises(ValueError):
            reader.read_head(png)
    assert reader.read_head(ink.answer("a" * 32)) == "a" * 32


@pytest.mark.parametrize(
    "head,base,prefix,suffix,chosen,reason,distances",
    [
        ("starkly", "stark", "st-", "-ly", "-ly", None, (4, 0)),
        ("cats", "cat", "c", "go", "c-", None, (2, 2)),
        ("cats", "a", "c", "s", None, "unresolved_tie", (2, 2)),
        ("cats", "cat", "-c", "s-", None, "no_valid_affix", (None, None)),
        ("cats", "cats", "-c", "s", "-s", "invalid_base", (None, None)),
        ("cats", "CAT", "c", "s", None, "invalid_base", (None, None)),
        ("undo", "do", "un-", None, "un-", None, (0, None)),
    ],
)
def test_affix_choice(head, base, prefix, suffix, chosen, reason, distances):
    got = reader.analyze(head, dict(base=base, prefix=prefix, suffix=suffix))
    assert got["affix"] == chosen and got["reason"] == reason
    assert got["base"] == (None if reason == "invalid_base" else base)
    assert got["status"] == ("abstain" if reason else "ok")
    assert tuple(got["distances"].values()) == distances


def test_dictionary_reads_only_authenticated_indexed_first_record(
    tmp_path, monkeypatch
):
    # A noun and verb for the same lemma. Include an unrenderable first sense
    # with a valid second sense to check that rank one is never replaced.
    from zipfile import ZipFile

    path = tmp_path / "synsets.zip"
    with ZipFile(path, "w") as archive:
        for pos in ("noun", "verb", "adj", "adv"):
            index, data = [], bytearray()
            if pos in ("noun", "verb"):
                for word, glosses in [
                    ("mark", [pos + ' wording; "example"']),
                    ("foreign", ["é", "an English second sense"]),
                ]:
                    offsets = []
                    for gloss in glosses:
                        offset = f"{len(data):08d}"
                        data.extend(f"{offset} synthetic | {gloss}\n".encode())
                        offsets.append(offset)
                    index.append(f"{word} n {len(offsets)} 0 1 0 " + " ".join(offsets))
            archive.writestr("wordnet/index." + pos, "\n".join(index))
            archive.writestr("wordnet/data." + pos, data)
    monkeypatch.setattr(reader, "WN", path)
    monkeypatch.setattr(reader, "WN_SHA", reader.sha256(path.read_bytes()).hexdigest())
    reader._first_senses.cache_clear()
    reader._base_sense.cache_clear()
    try:
        assert reader.read_base_sense("mark") == (
            "noun wording",
            dict(pos="noun", rank=1, offset="00000000"),
        )
        assert reader.read_base_sense("foreign") is None
        assert reader.read_base_sense("absent") is None
        assert reader.read_base_sense("BAD") is None
    finally:
        reader._first_senses.cache_clear()
        reader._base_sense.cache_clear()


def test_predict_separates_repeated_relations_and_opaque_output():
    import gzip

    raw = gzip.decompress(reader.ATLAS.read_bytes())
    symbols = {ch: raw[1024 * i : 1024 * (i + 1)] for i, ch in enumerate(ink.ALPHABET)}
    keys = {name: tuple(symbols[c] for c in name) for name in reader.RELATIONS}
    canonical = {
        name: reader.sha256(b"".join(key)).hexdigest() for name, key in keys.items()
    }
    model = Mock(relations=set(keys.values()))
    model.predict.side_effect = [[symbols["a"]], [b"?" * 1024], [symbols["s"]]]
    instance = reader.Reader(model, symbols, canonical)
    with patch.object(reader, "read_base_sense", side_effect=AssertionError):
        result = instance.predict(ink.answer("as"), "nearest")
    assert result["raw"] == dict(base="a", prefix=None, suffix="s")
    assert result["raw_ink"]["prefix"] == [reader.sha256(b"?" * 1024).hexdigest()]
    assert [c.args for c in model.predict.call_args_list] == [
        ((symbols["a"], symbols["s"]), key, "nearest") for key in keys.values()
    ]
