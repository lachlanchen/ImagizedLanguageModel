"""Independent native crop, attribution and loader-access audit of the sealed inner folds."""

from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

from PIL import Image, ImageOps

from scripts.etym import tla_word_reading_data as data
from scripts.etym import tla_translation_data as previous
from scripts.etym.prepare_tla_translation import original

SEAL = "9466bbdb227b04f5994ee58ad0483ec57300a173a04bdb953e3d880e5942e7e6"
RESERVATION = data.PUBLIC.parent / "tla_word_reading_assessment"
LEXICON = data.PUBLIC.parent / "tla_lexical_supervision"


def digest(seq):
    return sha256(
        json.dumps(seq, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


@contextmanager
def observe_reads(allowed):
    """Restrict all project data-file opens while consuming one production loader."""
    seen = set()
    active = True

    def check(event, args):
        if active and event == "open" and isinstance(args[0], str):
            path = Path(args[0]).absolute()
            if path.is_relative_to(data.ROOT) and path.relative_to(data.ROOT).parts[
                0
            ] in {"data", "datasets", "references", "artifacts", "models"}:
                if path not in allowed:
                    raise ValueError(f"Unexpected data-file read: {path.name}")
                seen.add(path)

    sys.addaudithook(check)
    try:
        yield
    finally:
        active = False
    assert seen == allowed


def check_pixels(line):
    """Scan successive 32x32 cells and compare each actual contiguous word crop."""
    with Image.open(BytesIO(line.png)) as strip:
        assert sha256(line.png).hexdigest() == line.png_sha256
        assert strip.format == "PNG" and strip.mode == "L" and strip.height == 32
        assert strip.width % 32 == 0
        slots = [[]]
        starts = [0]
        for n in range(strip.width // 32):
            cell = strip.crop((32 * n, 0, 32 * n + 32, 32))
            if cell.getextrema() == (255, 255):
                slots.append([])
                starts.append(n + 1)
            else:
                slots[-1].append(sha256(ImageOps.invert(cell).tobytes()).hexdigest())
        assert tuple(map(tuple, slots)) == line.source
        assert digest(slots) == line.source_sha256
        material = (
            (i, start, cells)
            for i, (start, cells) in enumerate(zip(starts, slots))
            if cells
        )
        for position, (w, (slot, start, keys)) in enumerate(
            zip(line.words, material, strict=True)
        ):
            end = start + len(keys)
            assert (w.id, w.position, w.word, w.start, w.end) == (
                f"{line.id}/word/{slot}",
                position,
                slot,
                start,
                end,
            )
            assert tuple(keys) == w.keys and digest(keys) == w.form_sha256
            chip = strip.crop((32 * start, 0, 32 * end, 32))
            with Image.open(BytesIO(w.png)) as image:
                assert (
                    image.mode == "L"
                    and image.size == chip.size
                    and image.tobytes() == chip.tobytes()
                )


def original_fit_labels(fit_ids, original_hashes):
    result = {}
    for corpus, checksum in original_hashes.items():
        path = original("tla_" + corpus + ".jsonl")
        assert data.file_hash(path) == checksum
        with path.open("rb") as stream:
            for n, raw in enumerate(stream):
                id_ = f"tla:{corpus}:{n}"
                if id_ in fit_ids:
                    fields = json.loads(raw)
                    result[id_] = tuple(
                        zip(
                            *(
                                fields[k].split()
                                for k in (
                                    "lemmatization",
                                    "transliteration",
                                    "UPOS",
                                    "glossing",
                                )
                            ),
                            strict=True,
                        )
                    )
    assert set(result) == fit_ids
    return result


def recount():
    assert data.file_hash(data.RECEIPT) == SEAL
    info = json.loads(data.RECEIPT.read_bytes())
    for path, pin in info["original_bindings"].items():
        assert data.file_hash(data.ROOT / path) == pin
    fit = {
        r["id"]: r["component"] for r in data.records(RESERVATION / "fit.ids.jsonl.gz")
    }
    held = {
        r["id"]: r["component"]
        for r in data.records(RESERVATION / "held.sources.jsonl.gz")
    }
    assert not fit.keys() & held.keys()
    assert not set(fit.values()) & set(held.values())
    original_src = {}
    german = {"fit": set(), "held": set()}
    for r in previous.train():
        cohort = "fit" if r.id in fit else "held"
        assert r.component == (fit if cohort == "fit" else held)[r.id]
        german[cohort].add(digest(r.target))
        original_src[r.id] = digest(r.source)
    assert original_src.keys() == (fit.keys() | held.keys())
    assert german["fit"].isdisjoint(german["held"])
    labels = original_fit_labels(
        set(fit), json.loads(previous.RECEIPT.read_bytes())["originals"]
    )
    data_files = {
        "fit": {"fit.jsonl.gz", "fit.ink.gz", "fit.dictionary.json.gz"},
        "held": {"held.sources.jsonl.gz", "held.sources.zip"},
    }
    counts = Counter()
    source_keys = {}
    source_pngs = {}
    fit_ids = set()
    fit_tiles = {sha256(bytes(1024)).hexdigest()}
    for name, roster, loader in (("fit", fit, data.train), ("held", held, data.inputs)):
        source_keys[name] = set()
        source_pngs[name] = set()
        allowed = {data.RECEIPT, data.PROTOCOL} | {
            data.PUBLIC / f for f in data_files[name]
        }
        with observe_reads(allowed):
            for line, (id_, component) in zip(loader(), roster.items(), strict=True):
                assert (line.id, line.component, line.source_sha256) == (
                    id_,
                    component,
                    original_src[id_],
                )
                check_pixels(line)
                source_keys[name].add(line.source_sha256)
                source_pngs[name].add(line.png_sha256)
                counts[name + "_lines"] += 1
                counts[name + "_words"] += len(line.words)
                if name == "fit":
                    for w, raw in zip(line.words, labels[id_], strict=True):
                        assert (
                            w.lemma_id + "|" + w.lemma_form,
                            w.transliteration,
                            w.upos,
                            w.grammatical_gloss,
                        ) == raw
                        fit_ids.add(w.lemma_id)
                        fit_tiles.update(w.keys)
                else:
                    assert all(type(w) is data.Focal for w in line.words)
            if name == "fit":
                dictionary = data.dictionary()
                assert (
                    dictionary.keys() == fit_ids
                    and data.train_palette().keys() == fit_tiles
                )
    assert source_keys["fit"].isdisjoint(source_keys["held"])
    assert source_pngs["fit"].isdisjoint(source_pngs["held"])
    for k, v in counts.items():
        assert v == info[k]
    upstream = json.loads((LEXICON / "receipt.json").read_bytes())
    lexicon = LEXICON / "lexicon.jsonl.gz"
    assert data.file_hash(lexicon) == upstream["files"][lexicon.name]
    checked = set()
    for entry in data.records(lexicon):
        lemma = entry["lemma_id"]
        if lemma in fit_ids:
            rec = dictionary[lemma]
            assert rec["lemma_id"] == lemma and rec["entries"] == entry["entries"]
            assert rec["edition"] == entry["chosen"]
            wording = [
                s
                for e in rec["entries"].get(rec["edition"], [])
                for s, ok in zip(e["senses"], e["lexical_wording"], strict=True)
                if ok
            ]
            assert wording == rec["wording"]
            checked.add(lemma)
    assert checked == fit_ids
    return dict(
        preparation_sha256=SEAL,
        recount_code_sha256=data.file_hash(__file__),
        raw_png_and_focal_crop_checks=counts,
        raw_fit_annotation_bundles=counts["fit_words"],
        distinct_lines_by_png={k: len(v) for k, v in source_pngs.items()},
        intersections=dict(
            full_source_keys=0, full_source_png=0, full_german_keys=0, component=0
        ),
        fit_dictionary_ids_verified=len(checked),
        fit_palette_tiles_verified=len(fit_tiles),
        prior_dictionary_raw_address_recount_sha256=data.file_hash(
            LEXICON.parent / "tla_lexical_supervision_recount.json"
        ),
        data_files_opened_during_each_reader={
            k: sorted(v | {"preparation.json", data.PROTOCOL.name})
            for k, v in data_files.items()
        },
        private_held_labels_opened=False,
    )


if __name__ == "__main__":
    result = recount()
    dest = data.PUBLIC / "independent_recount.json"
    payload = (json.dumps(result, indent=2, ensure_ascii=False) + "\n").encode()
    if dest.exists() and dest.read_bytes() != payload:
        raise ValueError("Different prior recount")
    dest.write_bytes(payload)
    print(data.file_hash(dest))
