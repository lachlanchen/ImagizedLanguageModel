"""Build the visual lemma index using only published dictionary and fitted model files."""

import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from ilm.tla_contextual_reader import encoded, file_sha, form_key
from ilm.tla_dictionary_reader import DictionaryReader
from scripts.etym import (
    tla_dictionary_spelling as old,
    tla_lemma_spellings_2025 as recent,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "models/tla_dictionary_reader"
BASE = OUT.parent / "tla_open_spelling_reader" / "fit.json"
PINS = {
    BASE: "49a83535daab60e293403c3e4f2db2f96a48aba2c5600c9a9652bf4e8cfb75ef",
    old.PUBLIC
    / "preparation.json": "ecdc51396a5a6af38d054b41d085f8320a7bad1bb16dbb77d8d71aac065edfed",
    recent.PUBLIC
    / "preparation.json": "edb2d389312f18bbc314dd80c4d14f862ef4e006645f52605ba9c46f07951a9c",
}


def entries():
    for edition, rows in (("TLA2018", old.entries()), ("TLA2025", recent.spellings())):
        for r in rows:
            keys = r["keys"]
            if not keys or form_key(keys) != r["form_sha256"] or not r["lemma_id"]:
                raise ValueError("Invalid dictionary coordinates")
            entry = dict(edition=edition, row=r["row"], lemma_id=r["lemma_id"])
            if edition == "TLA2018":
                entry.update(
                    spelling=r["unicode"],
                    name=r["name"],
                    word_index=r["word_index"],
                    word_id=r["word_id"],
                    order_kind=r["order_kind"],
                    raw_codes=r["raw_codes"],
                    german=[
                        t["value"]
                        for t in r["translations"]
                        if t.get("lang") == "de" and t.get("value")
                    ],
                )
            else:
                entry.update(
                    spelling=r["hieroglyphs"],
                    name=r["raw"]["transliterationLUT"],
                    wikidata_id=r["wikidata_id"],
                    german=[r["german"]] if r["german"] else [],
                )
            yield dict(keys=keys, entry=entry)


def build():
    for path, pin in PINS.items():
        if file_sha(path) != pin:
            raise ValueError(f"Changed input {path.name}")
    paths = [
        *PINS,
        Path(__file__),
        ROOT / "ilm/tla_dictionary_reader.py",
        ROOT / "references/tla_dictionary_reader_protocol.md",
        ROOT / "scripts/etym/tla_dictionary_spelling.py",
        ROOT / "scripts/etym/tla_lemma_spellings_2025.py",
    ]
    bindings = {str(p.relative_to(ROOT)): file_sha(p) for p in paths}
    if OUT.exists():
        r = json.loads((OUT / "fit.json").read_bytes())
        if bindings != r["bindings"] or any(
            file_sha(OUT / k) != v for k, v in r["files"].items()
        ):
            raise ValueError("Existing index differs")
        return r
    start = perf_counter()
    records = list(entries())
    reader = DictionaryReader(None, records)
    banks = [old.palette(), recent.palette()]
    tiles = {}
    for bank in banks:
        for k, raw in bank.items():
            if tiles.setdefault(k, raw) != raw:
                raise ValueError("Conflicting optical tile content")
    keys = sorted(reader.signs)
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        stage = Path(tmp) / "index"
        stage.mkdir()
        (stage / "dictionary.json.gz").write_bytes(
            gzip.compress(encoded(records), mtime=0)
        )
        (stage / "tiles.bin.gz").write_bytes(
            gzip.compress(b"".join(tiles[k] for k in keys), mtime=0)
        )
        info = dict(
            format="tla-dictionary-lemma-v1",
            bindings=bindings,
            baseline_sha256=PINS[BASE],
            entries=len(records),
            forms=len(reader.surface_forms),
            lemmas=len(reader.permutation),
            ambiguous_forms=sum(len(x) > 1 for x in reader.form_lemmas),
            tiles=len(keys),
            build_seconds=perf_counter() - start,
            files={p.name: file_sha(p) for p in sorted(stage.iterdir())},
        )
        (stage / "fit.json").write_bytes(encoded(info) + b"\n")
        stage.rename(OUT)
    return info


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False))
