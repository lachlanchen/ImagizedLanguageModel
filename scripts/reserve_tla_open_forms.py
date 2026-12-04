"""Reserve both complete pictured TLA cohorts using only prior source and FIT images."""

import gzip
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from scripts.etym import tla_phrase_translation_data as phrase
from scripts.etym import tla_translation_data as native
from scripts.etym import tla_word_reading_data as fit


ROOT = native.ROOT
OUT = ROOT / "references/evidence/tla_open_form_assessment"
PROTOCOL = ROOT / "references/tla_open_form_assessment_protocol.md"
PROTOCOL_SHA = "748b18c6581200799f46720017572252a9e4326b9d87be76648180a74c184d9a"
FIT_SHA = "9466bbdb227b04f5994ee58ad0483ec57300a173a04bdb953e3d880e5942e7e6"
PHRASE_SHA = "10c1f8ad74ec8c10029d66bec8c6c35358dde12caf49b104393d732a9eac1a4d"
SPLITS = ("dev", "test")
ARMS = ("backoff", "nearest", "bag", "context_only", "frequency", "original")
check = native.check


def inventory():
    check(native.file_hash(fit.RECEIPT) == FIT_SHA, "Changed isolated FIT preparation")
    forms, signs = set(), set()
    nrows = nwords = 0
    for row in fit.records(fit.checked("fit.jsonl.gz")):
        nrows += 1
        for word in row["source"]:
            if word:
                forms.add(tuple(word))
                signs.update(word)
                nwords += 1
    check((nrows, nwords) == (12549, 64522), "Different training population")
    return forms, signs


def reserve_line(line, forms, signs):
    words = []
    start = 0
    with Image.open(BytesIO(line.png)) as image:
        for slot, keys in enumerate(native.read(line.png)):
            end = start + len(keys)
            if keys:
                focal = image.crop((32 * start, 0, 32 * end, 32))
                buf = BytesIO()
                focal.save(buf, format="PNG")
                raw = buf.getvalue()
                check(native.read(raw) == (keys,), "Crop does not reproduce word")
                words.append(dict(id=f"{line.id}/word/{slot}", position=len(words),
                                  word=slot, start=start, end=end,
                                  form_sha256=native.H(native.dump(keys)), focal_png=native.H(raw),
                                  oov=keys not in forms, unseen_sign_cells=sum(s not in signs for s in keys)))
            start = end + 1
    return dict(id=line.id, component=line.component, source=native.H(line.png), words=words)


def run():
    check(native.file_hash(PROTOCOL) == PROTOCOL_SHA, "Changed assessment protocol")
    check(native.file_hash(phrase.RECEIPT) == PHRASE_SHA, "Changed phrase sources")
    forms, signs = inventory()
    payloads, counts = {}, {}
    all_ids, components, pictures = set(), set(), set()
    for split, expected in zip(SPLITS, (253, 269)):
        rows = [reserve_line(line, forms, signs) for line in phrase.inputs(split)]
        ids = {r["id"] for r in rows}
        comps = {r["component"] for r in rows}
        pngs = {r["source"] for r in rows}
        check(len(rows) == len(ids) == len(pngs) == expected, "Changed population")
        check(not (all_ids & ids or components & comps or pictures & pngs), "Cohort collision")
        all_ids.update(ids)
        components.update(comps)
        pictures.update(pngs)
        unseen = [w for r in rows for w in r["words"] if w["oov"]]
        counts[split] = dict(lines=len(rows), components=len(comps), words=sum(len(r["words"]) for r in rows),
                             oov=len(unseen), distinct_oov=len({w["form_sha256"] for w in unseen}),
                             oov_components=len({r["component"] for r in rows if any(w["oov"] for w in r["words"])}),
                             oov_with_new_sign=sum(w["unseen_sign_cells"] > 0 for w in unseen))
        data = b"".join(native.dump(r) + b"\n" for r in rows)
        payloads[split + ".sources.jsonl.gz"] = gzip.compress(data, mtime=0)
    result = dict(protocol_sha256=PROTOCOL_SHA, script_sha256=native.file_hash(__file__),
                  fit_sha256=FIT_SHA, phrase_sha256=PHRASE_SHA, fit_forms=len(forms), fit_signs=len(signs),
                  counts=counts, files={k: native.H(v) for k, v in payloads.items()})
    payloads["reservation.json"] = native.dump(result) + b"\n"
    if OUT.exists():
        for key, data in payloads.items():
            check((OUT / key).read_bytes() == data, "Existing reservation differs")
    else:
        with TemporaryDirectory(dir=OUT.parent) as tmp:
            stage = Path(tmp) / "enrollment"
            stage.mkdir()
            for key, data in payloads.items():
                (stage / key).write_bytes(data)
            stage.rename(OUT)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    run()
