"""Validate the independent component roster and project only the indicated training labels."""

from collections import Counter, defaultdict
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

from PIL import Image
from scripts.etym import tla_word_reading_data as d
from scripts.etym import tla_translation_data as previous
from scripts.etym import tla_lexical_supervision as lexical
from scripts.etym.prepare_tla_translation import gz, ledger, write

ASMT = d.ROOT / "references/evidence/tla_word_reading_assessment"
PINS = {
    ASMT
    / "reservation.json": "87682d5921f91e1caa76048b6218aa8b86c1ed4c528640a39090bf0ce1627f95",
    ASMT
    / "fit.ids.jsonl.gz": "f981f4ac0a9201612b0399a1972dd84b7a4ee75bcb7aa87c36d8d5b44f487661",
    ASMT
    / "held.sources.jsonl.gz": "275f6f2e7372c8dfb6e5364dafd76d610d4e9bcc1d39d1758618834331977a9f",
    lexical.OUT
    / "receipt.json": "dff2e113eb2772b02f8436d5c508b29917d4e27331759beee7c1f1d2ebbfc3c7",
    previous.RECEIPT: "2883f3371338c789ce30497181e3f1f7035085493c9ab197177e2de2acf9d109",
    d.PROTOCOL: "96dadc1d82d4161326f8bd38d6775d1c4efcc52590b2403bb8c971e44cdb22d0",
}

GRAMMAR = re.compile(
    r"pron|negat|kopula|satz|artikel|partikel|interjek|auxiliar|tempus|genitiv|bildungselement|demonstr|infinitiv|konjunkt|verbform|präposition|gramm",
    re.I,
)


def dictionary_record(row):
    entries = row["entries"]
    edition = row["chosen"]
    wording = []
    reasons = []
    if edition:
        for entry in entries[edition]:
            wording.extend(
                s
                for s, ok in zip(entry["senses"], entry["lexical_wording"], strict=True)
                if ok
            )
        alternatives = [
            piece
            for s in wording
            for piece in lexical.remaining_wording(s).split(";")
            if any(c.isalpha() for c in piece)
        ]
        if len(alternatives) > 1:
            reasons.append("multiple_wordings")
        if len(row["qualified"]) > 1:
            fields = [
                set(
                    e["senses"][i]
                    for e in entries[key]
                    for i, ok in enumerate(e["lexical_wording"])
                    if ok
                )
                for key in row["qualified"]
            ]
            if any(f != fields[0] for f in fields[1:]):
                reasons.append("edition_disagreement")
        status = "ambiguous" if reasons else "german"
    else:
        raw = [s for es in entries.values() for e in es for s in e["senses"]]
        if not raw:
            status = "missing"
        elif any(
            "uncertain" in e["sense_status"] for es in entries.values() for e in es
        ):
            status = "uncertain"
        elif any(GRAMMAR.search(s) for s in raw):
            status = "grammar"
        else:
            status = "editorial"
    return dict(
        lemma_id=row["lemma_id"],
        status=status,
        edition=edition,
        wording=wording,
        reasons=reasons,
        entries=entries,
    )


def prepare():
    for path, h in PINS.items():
        assert d.file_hash(path) == h, path.name
    info = json.loads((lexical.OUT / "receipt.json").read_bytes())
    fit_ids = list(d.records(ASMT / "fit.ids.jsonl.gz"))
    endpoints = list(d.records(ASMT / "held.sources.jsonl.gz"))
    prev = list(previous.train())
    components = Counter(r.component for r in prev)
    largest = min(components, key=lambda c: (-components[c], c))
    ordered = sorted(
        set(components) - {largest},
        key=lambda c: (d.H(previous.dump(["tla-word-reading-held-v1", c])), c),
    )
    held = set(ordered[:24])
    assert [
        dict(id=r.id, component=r.component) for r in prev if r.component not in held
    ] == fit_ids
    assert [r.id for r in prev if r.component in held] == [r["id"] for r in endpoints]
    exposure = {s: defaultdict(set) for s in ("fit", "held")}
    by_id = {r["id"]: r for r in endpoints}
    occ = iter(lexical.occurrences())
    train_keys = {previous.H(previous.WHITE)}
    fit_lemmas = set()
    palette = previous.train_palette()
    fit = []
    sources = []
    refs = []
    count = Counter()
    d.PUBLIC.mkdir(parents=True, exist_ok=True)
    d.PRIVATE.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=d.PRIVATE) as tmp:
        stage = Path(tmp)
        with ZipFile(stage / "held.sources.zip", "w") as archive:
            archived = set()
            for r in prev:
                split = "held" if r.component in held else "fit"
                png = d.pack(r.source, palette)
                assert d.read(png) == r.source
                src_hash = d.H(previous.dump(r.source))
                for kind, v in (
                    ("component", r.component),
                    ("source", src_hash),
                    ("source_png", d.H(png)),
                    ("german", d.H(previous.dump(r.target))),
                ):
                    exposure[split][kind].add(v)
                spans = []
                labels = []
                offset = 0
                for j, w in enumerate(r.source):
                    if w:
                        o = next(occ)
                        assert (
                            o["id"],
                            o["component"],
                            o["word"],
                            o["position"],
                            o["start"],
                            o["end"],
                            o["form"],
                        ) == (
                            r.id,
                            r.component,
                            j,
                            len(spans),
                            offset,
                            offset + len(w),
                            d.H(previous.dump(w)),
                        )
                        ident = f"{r.id}/word/{j}"
                        spans.append(
                            dict(
                                id=ident,
                                word=j,
                                position=len(spans),
                                start=offset,
                                end=offset + len(w),
                                form_sha256=o["form"],
                            )
                        )
                        labels.append(dict(id=ident, **{k: o[k] for k in d.LABELS}))
                        if split == "fit":
                            fit_lemmas.add(o["lemma_id"])
                            train_keys.update(w)
                        count[split + "_words"] += 1
                    offset += len(w) + 1
                entry = dict(
                    id=r.id,
                    component=r.component,
                    source=r.source,
                    source_sha256=src_hash,
                    png_sha256=d.H(png),
                    words=spans,
                )
                if split == "fit":
                    fit.append(dict(entry, labels=labels))
                else:
                    reserved = by_id[r.id]
                    assert all(
                        entry[k] == reserved[k]
                        for k in ("component", "source_sha256", "png_sha256")
                    )
                    assert all(
                        all(w[k] == v[k] for k in w)
                        for w, v in zip(spans, reserved["words"], strict=True)
                    )
                    with Image.open(BytesIO(png)) as im:
                        for w in spans:
                            tile = im.crop((32 * w["start"], 0, 32 * w["end"], 32))
                            b = BytesIO()
                            tile.save(b, format="PNG")
                            assert d.read(b.getvalue()) == (r.source[w["word"]],)
                    if entry["png_sha256"] not in archived:
                        archive.writestr(ZipInfo(entry["png_sha256"] + ".png"), png)
                        archived.add(entry["png_sha256"])
                    sources.append(entry)
                    refs.append(dict(id=r.id, labels=labels))
        assert next(occ, None) is None
        intersection = {
            k: len(v & exposure["held"][k]) for k, v in exposure["fit"].items()
        }
        assert not any(intersection.values())
        path = lexical.OUT / "lexicon.jsonl.gz"
        assert d.file_hash(path) == info["files"][path.name]
        glossary = {
            r["lemma_id"]: dictionary_record(r)
            for r in d.records(path)
            if r["lemma_id"] in fit_lemmas
        }
        assert set(glossary) == fit_lemmas
        gz(stage / "fit.dictionary.json.gz", [previous.dump(glossary)])
        gz(stage / "fit.ink.gz", (palette[k] for k in sorted(train_keys)))
        for name, rs in (
            ("fit", fit),
            ("held.sources", sources),
            ("held.labels", refs),
        ):
            ledger(stage / (name + ".jsonl.gz"), rs)
        pins = {p.name: d.file_hash(p) for p in sorted(stage.iterdir())}
        receipt = dict(
            protocol_sha256=d.file_hash(d.PROTOCOL),
            reservation_sha256=PINS[ASMT / "reservation.json"],
            api_sha256=d.file_hash(d.__file__),
            builder_sha256=d.file_hash(__file__),
            original_bindings={str(p.relative_to(d.ROOT)): h for p, h in PINS.items()},
            native_codec_sha256=d.file_hash(previous.__file__),
            lexical_code_sha256=d.file_hash(lexical.__file__),
            fit_lines=len(fit),
            held_lines=len(sources),
            fit_components=len(components) - len(held),
            held_components=len(held),
            fit_tiles=len(train_keys),
            fit_lemma_ids=len(fit_lemmas),
            fit_dictionary_status=Counter(r["status"] for r in glossary.values()),
            intersections=intersection,
            **count,
            files=pins,
        )
        write(stage / "preparation.json", receipt)
        for p in sorted(stage.iterdir(), key=lambda p: p.name == "preparation.json"):
            dest = (
                d.PRIVATE if p.name == "held.labels.jsonl.gz" else d.PUBLIC
            ) / p.name
            if dest.exists():
                assert d.file_hash(dest) == d.file_hash(p), p.name
            else:
                p.rename(dest)
    print(d.file_hash(d.RECEIPT), count, intersection, flush=True)


if __name__ == "__main__":
    prepare()
