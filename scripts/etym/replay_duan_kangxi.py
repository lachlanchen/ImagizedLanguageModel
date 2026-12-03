"""Recount Kangxi witnesses from authenticated XML ranges and actual PNG crops."""

from bisect import bisect_right
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
from zipfile import ZipFile, ZipInfo

from PIL import Image

from scripts.etym import duan_historical_evidence as hist
from scripts.etym import prepare_duan_commentary as data
from scripts.write_duan_glyph import png


@lru_cache(maxsize=36)
def volume(file):
    pin = json.loads(hist.MANIFEST.read_bytes())["files"][file]
    path = hist.CACHE / file
    if data.hashfile(path) != pin["sha256"]:
        raise ValueError("Changed XML")
    lines = path.read_bytes().decode().split("\n")
    states = []
    pages = {}
    entry = {}
    for n, line in enumerate(lines, 1):
        for m in re.finditer(
            r'<pb\s+ed="([^"]+)"\s+id="([^"]+)"\s*/>|<wh\b([^>]*)>([^<>]*)</wh>', line
        ):
            if m[1]:
                pages[m[1]] = m[2]
            else:
                attrs = dict(re.findall(r'(\w+)="([^"]*)"', m[3]))
                entry = dict(
                    headword=m[4], wid=attrs.get("wid"), entry_page=pages.get("twsj")
                )
            states.append(
                (
                    (n, m.end()),
                    dict(entry, twsj=pages.get("twsj"), wyd=pages.get("wyd")),
                )
            )
    return lines, [x for x, _ in states], [v for _, v in states]


def printed_locator(unit):
    """Tongwen Shuju and Wuyingdian page markers, head and printed-entry address."""
    _, addresses, states = volume(unit.file)
    i = bisect_right(addresses, (unit.line, unit.start)) - 1
    return states[i].copy() if i >= 0 else {}


def ink_cells(raw):
    with Image.open(BytesIO(raw)) as im:
        out = []
        for y in range(0, im.height, 32):
            for x in range(0, im.width, 32):
                tile = im.crop((x, y, x + 32, y + 32))
                if tile.getextrema() != (255, 255):
                    out.append(tile.tobytes())
        return out


def main():
    if len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("Use one CPU")
    public = hist.PUBLIC
    cov = json.loads((public / "coverage.json").read_bytes())
    ledger = public / "train.jsonl.gz"
    if data.hashfile(ledger) != cov["ledger_sha256"]:
        raise ValueError("Changed training ledger")
    rows = list(data.read_rows(ledger))
    evidence = hist.Evidence({r["head"] for r in rows})
    palette = data.load_palette()
    links = {
        link["id"]: (link["query"], e["clauses"][link["target"]])
        for e in data.load("train")
        for link in e["notes"]
    }
    first = set(cov["panel_ids"]["positive"][:3])
    out = []
    n = 0
    glyphs = 0
    unit_counts = {"native": 0, "exchanged_native": 0}
    with ZipFile(public / "examples.zip", "w") as z:
        for r in rows:
            for field, h in (("native", r["head"]), ("exchanged_native", r["donor"])):
                w = r[field]
                if not w:
                    continue
                unit = next(u for u in evidence.lookup(h) if u.id == w["unit"])
                line = volume(unit.file)[0][unit.line - 1]
                text, offsets = hist.visible(line[unit.start : unit.end])
                loc = printed_locator(unit)
                if text != unit.text or loc["headword"] != h:
                    raise ValueError("Wrong XML/headword address")
                s, e = w["source"]
                t, f = w["target"]
                assert text[s:e] == w["text"] and e - s == f - t >= 5
                note, lemma = links[r["id"]]
                source_png = png(evidence.render(unit))
                note_png = png(hist.duan_page.pack_note(note, palette))
                assert ink_cells(source_png)[s:e] == ink_cells(note_png)[t:f]
                n += 1
                glyphs += e - s
                unit_counts[field] += 1
                if field == "native" and r["id"] in first:
                    sample = dict(
                        id=r["id"],
                        headword=h,
                        locator=loc,
                        unit=unit.id,
                        witness_xml_columns=[
                            unit.start + offsets[s][0],
                            unit.start + offsets[e - 1][1],
                        ],
                        source=w["source"],
                        target=w["target"],
                        witness=w["text"],
                    )
                    for k, b in (
                        ("source", source_png),
                        ("note", note_png),
                        ("lemma", png(hist.duan_page.pack_reply(lemma, palette))),
                    ):
                        member = r["id"].replace("/", "-") + "-" + k + ".png"
                        z.writestr(ZipInfo(member), b)
                        sample[k + "_png"] = dict(
                            path=member, sha256=sha256(b).hexdigest()
                        )
                    out.append(sample)
    assert unit_counts == {k: cov["counts"][k] for k in unit_counts}
    result = dict(
        checked=n,
        witness_glyphs=glyphs,
        per_condition=unit_counts,
        examples=out,
        examples_sha256=data.hashfile(public / "examples.zip"),
        coverage_sha256=data.hashfile(public / "coverage.json"),
        verifier_sha256=data.hashfile(Path(__file__).resolve()),
    )
    (public / "pixel_replay.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    print(n, glyphs)


if __name__ == "__main__":
    main()
