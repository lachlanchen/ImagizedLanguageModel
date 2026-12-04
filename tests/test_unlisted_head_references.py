import gzip
from io import BytesIO
import json
from zipfile import ZipFile

import pytest

from scripts.etym import affix_definition_data as helper
from scripts.etym import unlisted_head_references as data


def test_joint_release_gate_and_failed_test_member(tmp_path, monkeypatch):
    def publish(folder, name, raw):
        path = folder / name
        path.write_bytes(raw)
        return path, helper.sha(path)

    def encode(obj):
        return json.dumps(obj).encode()

    def lines(rows):
        return gzip.compress(b"".join(encode(r) + b"\n" for r in rows), mtime=0)

    def archive(blobs):
        out = BytesIO()
        with ZipFile(out, "w") as z:
            for raw in blobs:
                z.writestr(helper.digest(raw) + ".png", raw)
        return out.getvalue()

    def seal(folder, bindings):
        files = {p.name: helper.sha(p) for p in folder.iterdir()}
        return publish(
            folder,
            "freeze.json",
            encode(
                dict(
                    files=files,
                    bindings={str(p.relative_to(tmp_path)): h for p, h in bindings},
                )
            ),
        )

    monkeypatch.setattr(helper, "ROOT", tmp_path)
    cases = [dict(id=s, group=s, ordinal=0, split=s) for s in ("dev", "test")]
    reserve = publish(tmp_path, "reservation.json", encode(cases))
    monkeypatch.setattr(data.src, "RESERVATION", reserve[0])
    monkeypatch.setattr(data.src, "RESERVATION_SHA256", reserve[1])
    monkeypatch.setattr(
        data.src,
        "inputs",
        lambda s: [
            dict(
                next(r for r in cases if r["id"] == s),
                source=helper.digest(s.encode()),
                png=s.encode(),
            )
        ],
    )
    refs = [
        r | dict(available=True, definitions=["Fixture"], addresses=[[]]) for r in cases
    ]
    private = publish(tmp_path, "fixture.private.gz", lines(refs))
    monkeypatch.setattr(data, "PRIVATE", private[0])
    avail = publish(
        tmp_path,
        "available.json",
        encode(
            dict(
                qualified=True,
                reservation_sha256=reserve[1],
                cases=[r | dict(available=True, distinct_definitions=1) for r in cases],
                private_references_sha256=private[1],
            )
        ),
    )
    monkeypatch.setattr(data, "AVAILABILITY", avail[0])
    monkeypatch.setattr(data, "AVAILABILITY_SHA256", avail[1])
    blobs = [r["id"].encode() for r in cases]
    pages = [
        r
        | dict(
            head_png=helper.digest(b), page_png=None, attested_page_png=helper.digest(b)
        )
        for r, b in zip(cases, blobs, strict=True)
    ]
    seals = []
    for attr in ("PAGES", "NATIVE", "QWEN"):
        folder = tmp_path / attr
        folder.mkdir()
        monkeypatch.setattr(data, attr, folder)
        publish(folder, "pixels.zip", archive(blobs))
        if attr == "PAGES":
            publish(folder, "pages.jsonl.gz", lines(pages))
            seals.append(seal(folder, [reserve]))
            monkeypatch.setattr(data, "PAGES_SHA256", seals[-1][1])
        else:
            arms = (
                ("masked", "edit", "base", "attested")
                if attr == "NATIVE"
                else ("head", "page")
            )
            rows = [
                r | dict(arms={k: {"png": r["head_png"]} for k in arms}) for r in pages
            ]
            if attr == "NATIVE":
                publish(folder, "emissions.jsonl.gz", lines(rows))
            else:
                publish(folder, "responses.json", encode(dict(cases=rows)))
                publish(folder, "raw.zip", archive(blobs))
                publish(folder, "cost.json", b"{}")
            seals.append(seal(folder, [reserve, avail, *seals]))
    pins = [h for p, h in seals[1:]]
    assert list(data.references("dev", *pins)) == refs[:1]
    # Even an intact DEV entry cannot be used when TEST changes in the joint ZIP.
    (data.QWEN / "pixels.zip").write_bytes(archive([blobs[0], b"changed test bits"]))
    data.PRIVATE.unlink()
    with pytest.raises(ValueError, match="Changed output pixels.zip"):
        list(data.references("dev", *pins))
