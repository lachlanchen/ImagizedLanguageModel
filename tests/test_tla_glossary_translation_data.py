import gzip
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from scripts.etym import tla_translation_data as native
from scripts.etym import tla_glossary_translation_data as data
from scripts.etym.prepare_tla_glossary_translation import exclude


def test_other_translation_excludes_entire_input():
    mates = [SimpleNamespace(source_hash="one", target_hash=g) for g in ("a", "b")]
    source = {"fit": set(), "old": set()}
    target = {"fit": set(), "old": {"b"}}
    assert exclude(mates, source, target) == ("old_target",)
    source["old"].add("one")
    assert exclude(mates, source, target) == ("old_source", "old_target")
    assert not exclude(
        mates, {"fit": set(), "old": set()}, {"fit": set(), "old": set()}
    )


def test_only_sealed_outputs_unlock_all_genuine_addresses(tmp_path, monkeypatch):
    public = tmp_path / "public"
    public.mkdir()
    private = tmp_path / "private"
    registration = public / "registration.md"
    registration.write_text("fixture")
    receipt = public / "preparation.json"
    for name, path in (
        ("ROOT", tmp_path),
        ("PUBLIC", public),
        ("PRIVATE", private),
        ("PROTOCOL", registration),
        ("RECEIPT", receipt),
    ):
        monkeypatch.setattr(data, name, path)
    cells = bytes(range(256)) * 4
    key = native.H(cells)
    seq = ((key,),)
    png = native.pack(seq, {key: cells})
    member = native.H(png) + ".png"
    row = dict(
        id="sample",
        source=seq,
        row=1,
        corpus="fixture",
        component="block",
        source_text="fixture",
        png_sha256=native.H(png),
        member=member,
    )
    with ZipFile(public / "dev.sources.zip", "w") as archive:
        archive.writestr(member, png)
    s = public / "dev.sources.jsonl.gz"
    s.write_bytes(gzip.compress(native.dump(row) + b"\n"))
    entries = [
        dict(id=str(i), target=target)
        for i, target in enumerate((seq, seq, ((), *seq)))
    ]
    labels = gzip.compress(native.dump(dict(id="sample", entries=entries)) + b"\n")
    receipt.write_bytes(
        native.dump(
            dict(
                api_sha256=native.file_hash(data.__file__),
                codec_sha256=native.file_hash(native.__file__),
                protocol_sha256=native.file_hash(registration),
                files={
                    s.name: native.file_hash(s),
                    "dev.sources.zip": native.file_hash(public / "dev.sources.zip"),
                    "dev.references.jsonl.gz": native.H(labels),
                },
            )
        )
    )
    assert next(data.inputs("dev")).png == png and not private.exists()
    freeze = tmp_path / "freeze.json"
    binding = {"public/preparation.json": native.file_hash(receipt)}
    freeze.write_bytes(native.dump(dict(bindings=binding, files={})))
    with pytest.raises(ValueError, match="External"):
        list(data.references("dev", freeze_path=freeze, freeze_sha256="unknown"))
    with pytest.raises(ValueError, match="Both"):
        list(
            data.references(
                "dev", freeze_path=freeze, freeze_sha256=native.file_hash(freeze)
            )
        )
    files = {}
    for name in data.REQUIRED:
        (tmp_path / name).write_text(name)
        files[name] = native.file_hash(tmp_path / name)
    freeze.write_bytes(native.dump(dict(bindings=binding, files=files)))
    private.mkdir()
    (private / "dev.references.jsonl.gz").write_bytes(labels)
    r = next(
        data.references(
            "dev", freeze_path=freeze, freeze_sha256=native.file_hash(freeze)
        )
    )
    assert len(r.entries) == 3 and r.alternatives == (seq, ((), *seq))
    (tmp_path / "test_pixels.zip").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="differs"):
        list(
            data.references(
                "dev", freeze_path=freeze, freeze_sha256=native.file_hash(freeze)
            )
        )
