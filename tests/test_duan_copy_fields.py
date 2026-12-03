import gzip

from PIL import Image
import pytest

from scripts.etym import prepare_duan_copy_fields as ds


def test_field_availability_distinct_forms_and_native_cells():
    ink = [bytes([v, 0]) * 512 for v in (77, 123)]
    palette = {ds.page.tile_key(b): b for b in ink}
    keys = dict(zip("反音", palette, strict=True))
    for raw, expected in [
        (["反音切", "反音"], "available"),
        ("反音切／音反切", "ambiguous"),
        ("未收切", "unsupported"),
        ("音", "missing"),
    ]:
        status, field = ds.disposition(ds.parser.field_spellings(raw), keys)
        assert status == expected
        image = ds.render_field(field, palette)
        replayed, tiles = ds.read_field(ds.png(image))
        assert replayed == field
        if status == "available":
            assert field == tuple(keys.values()) and tiles == palette
            assert image.size == (64, 32)
        else:
            assert (
                field == ()
                and image.size == (32, 32)
                and image.getextrema() == (255, 255)
            )
    with pytest.raises(ValueError):
        ds.read_field(ds.png(Image.new("L", (64, 32), 255)))


def test_optical_prefix_ignores_even_an_undecodable_note_suffix(tmp_path):
    path = tmp_path / "synthetic.sources.jsonl.gz"
    with gzip.open(path, "wb") as f:
        f.write(
            b'{"id":"duan/0","char":"A","clauses":[[1],[2]],"clause_ordinals":[0,3],"notes":\xff}\n'
        )
    assert list(ds.optical.held_prefixes(path)) == [
        dict(id="duan/0", char="A", clauses=[[1], [2]], clause_ordinals=[0, 3])
    ]
    for split in ("test", "demo", "development"):
        with pytest.raises(ValueError, match="train or dev"):
            ds.sources(split)


def test_exchange_keeps_repeats_unavailable_and_every_clause(tmp_path, monkeypatch):
    blank = ds.png(ds.render_field((), {}))
    tiles = {
        i: (ds.page.tile_key(raw), raw)
        for i, v in enumerate((41, 63))
        for raw in [bytes([v, 0]) * 512]
    }
    keys = tuple(k for k, _ in tiles.values())
    palette = dict(tiles.values())
    available = ds.png(ds.render_field(keys, palette))
    hs = [ds.sha256(raw).hexdigest() for raw in (available, blank)]
    with ds.ZipFile(tmp_path / "fields.zip", "w") as z:
        for h, raw in zip(hs, (available, blank), strict=True):
            z.writestr(h + ".png", raw)
    heads = "ABAC"
    donors = ds.successors(heads)
    assert donors == dict(A="B", B="C", C="A")
    ledger = tmp_path / "dev.entries.jsonl.gz"
    entries = [
        dict(
            id=f"duan/{i}",
            headword=head,
            clauses=[[0], [1]],
            clause_ordinals=[1, 3],
            field_png=hs[int(head != "A")],
            field_status={"A": "available", "B": "unsupported", "C": "missing"}[head],
            donor_headword=donors[head],
        )
        for i, head in enumerate(heads)
    ]
    ds.data.write_gzip(ledger, map(ds.data.line, entries))
    monkeypatch.setattr(
        ds.optical, "select_tiles", lambda indices: {i: tiles[i] for i in indices}
    )
    rows, loaded = ds._sources(
        "dev", tmp_path, {p.name: ds.data.hashfile(p) for p in tmp_path.iterdir()}
    )
    assert len(rows) == 8 and loaded == palette
    for i, r in enumerate(rows):
        assert r["id"] == f"duan/{i//2}/clause/{i%2}" and r["ordinal"] == [1, 3][i % 2]
        assert r["field"] == (keys if r["headword"] == "A" else ())
        assert r["exchanged_field"] == (keys if r["donor_headword"] == "A" else ())
    with pytest.raises(ValueError, match="Changed spelling source"):
        ds._sources("dev", tmp_path, {ledger.name: "bad"})
