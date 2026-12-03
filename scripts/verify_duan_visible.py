"""Recount released answer ink and export the registered examples in source order."""

from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from math import isclose
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

from scripts import run_duan_visible as trial, write_duan_visible as cli
from scripts import run_duan_glyph_writer as old, score_duan_glyph_writer as original

data = old.data


def unpack(raw):
    with Image.open(BytesIO(raw)) as im:
        if im.size == (32, 32) and im.getextrema() == (255, 255):
            return ()
        return old.page.read_note(im)[0]


def readbacks():
    if old.digest(data.SOURCE) != data.SOURCE_HASH:
        raise ValueError("Edition changed")
    bank = data._palette()[0]
    raw = {f"duan/{r['id']}": r for r in data.read_rows(data.SOURCE)}
    chars = defaultdict(set)
    for split in ("train", "test"):
        for row in data.read_rows(data._bound(split + ".sources.jsonl.gz")):
            entries = raw[row["id"]]["notes"]
            strings = [
                (seq, entries[i]["text"])
                for seq, i in zip(row["clauses"], row["clause_ordinals"], strict=True)
            ]
            strings.extend(
                (n["query"], entries[int(n["id"].split("/")[-1])]["note"])
                for n in row["notes"]
            )
            for indices, text in strings:
                for i, c in zip(indices, data.normalize(text), strict=True):
                    chars[bank[i]].add(c)
    return {
        k: next(iter(v)) if len(v) == 1 else "〔" + "／".join(sorted(v)) + "〕"
        for k, v in chars.items()
    }


def main():
    dest = trial.DEST
    score = json.loads((dest / "score.json").read_bytes())
    if old.digest(dest / "freeze.json") != score["freeze"]:
        raise ValueError("Score and freeze mismatch")
    rows = json.loads((dest / "emissions.json").read_bytes())
    parents = trial.read_parent()
    links = original.gold()
    model = cli.restore()
    readings = readbacks()
    counts = Counter()
    checks = Counter()
    seen_new = set()
    bits = defaultdict(Counter)
    totals = defaultdict(Counter)
    for rec in data.read_rows(dest / "notes.jsonl.gz"):
        a, head = rec["arm"], rec["clause"].split("/clause/")[0]
        bits[a][head] += sum(rec["bits"].values())
        totals[a][head] += sum(rec["counts"].values())
    # The corpus contains one unique headword per held entry.
    if len(bits["full"]) != score["heads"]:
        raise ValueError("Headword recount requires unique heads")
    for a in bits:
        if not isclose(
            bits[a].total() / totals[a].total(),
            score["arms"][a]["bits_per_event"],
            abs_tol=1e-9,
        ) or not isclose(
            mean(x / totals[a][h] for h, x in bits[a].items()),
            score["arms"][a]["macro"],
            abs_tol=1e-9,
        ):
            raise ValueError("Recounted note rates differ")
    examples = {}
    with ZipFile(old.PUBLIC / "pixels.zip") as src, ZipFile(
        dest / "pixels.zip"
    ) as output, ZipFile(
        dest / "specimens.zip", "w", compression=ZIP_DEFLATED
    ) as archive:
        pictures = {}
        for name in output.namelist():
            raw = output.read(name)
            if name != sha256(raw).hexdigest() + ".png":
                raise ValueError("PNG hash mismatch")
            pictures[name[:-4]] = unpack(raw)
        for row, parent in zip(rows, parents, strict=True):
            source = src.read(row["source"] + ".png")
            keys = unpack(source)
            full = row["arms"]["full"]
            seq = pictures[full["png"]]
            unfamiliar = [k for k in seq if k not in model.writer.index]
            seen_new.update(unfamiliar)
            refs = links[row["id"]]
            for a, v in row["arms"].items():
                candidate = pictures[v["png"]]
                checks[a] += v["stop"] == "eos" and any(
                    candidate == n["query"] for n in refs
                )
            counts["changed_from_no_copy"] += full != row["arms"]["no_copy"]
            counts["changed_from_original_local"] += (
                full["png"] != parent["arms"]["local"]["png"]
                or full["stop"] != parent["arms"]["local"]["stop"]
            )
            counts["equal_to_lemma"] += seq == keys
            counts["whole_output_drawn_from_lemma"] += bool(seq) and set(seq) <= set(
                keys
            )
            counts["novel_source_ink_occurrences"] += len(unfamiliar)
            counts["answers_with_novel_source_ink"] += bool(unfamiliar)
            if unfamiliar and refs:
                counts["referenced_with_novel_source_ink"] += 1
                counts["novel_ink_in_some_attached_note"] += any(
                    k in n["query"] for k in unfamiliar for n in refs
                )
            for name, wanted in score["specimens"].items():
                if row["id"] != wanted["id"]:
                    continue
                with Image.open(BytesIO(source)) as im:
                    answer, trace = cli.write(model, im)
                if (
                    old.cli.png(answer) != output.read(full["png"] + ".png")
                    or trace["stop"] != full["stop"]
                ):
                    raise ValueError("Restored example differs")

                def read(seq):
                    return "".join(readings[k] for k in seq)

                archive.writestr(name + "/lemma.png", source)
                for a, v in row["arms"].items():
                    archive.writestr(
                        name + "/" + a + ".png", output.read(v["png"] + ".png")
                    )
                archive.writestr(
                    name + "/donor.png", src.read(row["donor_source"] + ".png")
                )
                examples[name] = dict(
                    id=row["id"],
                    headword=row["headword"],
                    lemma=read(keys),
                    full=read(seq),
                    stop=full["stop"],
                    no_copy=read(pictures[row["arms"]["no_copy"]["png"]]),
                    notes=[dict(id=n["id"], text=read(n["query"])) for n in refs],
                )
    if (
        any(checks[a] != score["arms"][a]["exact"] for a in trial.ARMS)
        or counts["novel_source_ink_occurrences"]
        != score["arms"]["full"]["unfamiliar_glyphs"]
    ):
        raise ValueError("Generated-ink recount differs")
    old.save(
        dest / "verification.json",
        dict(
            score_sha256=old.digest(dest / "score.json"),
            pngs=len(pictures),
            exact=checks,
            counts=counts,
            distinct_novel_source_ink=len(seen_new),
            specimens=examples,
            specimens_sha256=old.digest(dest / "specimens.zip"),
        ),
    )
    print(dict(counts), "distinct new forms", len(seen_new))


if __name__ == "__main__":
    main()
