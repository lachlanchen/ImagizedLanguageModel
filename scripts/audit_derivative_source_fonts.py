"""Source-only two-face readback census, with strict atlas normalization."""

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import resource
from time import perf_counter
from zipfile import ZipFile, ZipInfo

import numpy as np
from rapidfuzz.distance import Levenshtein

from ilm import derivative_ink as ink
from ilm import derivative_source_adapter as opt
from scripts.etym import affix_definition_data as data

PUBLIC = data.PUBLIC.with_name("derivative_source_fonts")
RESERVE = data.PUBLIC.with_name("visual_derivative_assessment") / "reservation.json"
ROSTER_SHA = "ddb3ffb68e66ff37994900fbd69ecd6e7002720f9c9ceee925b6f9c49ad614c4"


def audit():
    clock = perf_counter()
    if data.sha(RESERVE) != ROSTER_SHA:
        raise ValueError("Changed independent source reservation")
    roster = json.loads(RESERVE.read_bytes())
    manifest = data.manifest()
    pins = {}
    for path in (
        Path(__file__),
        Path(ink.__file__),
        Path(opt.__file__),
        RESERVE,
        data.RECEIPT,
        data.ROOT / "scripts/define_derivative.py",
        data.ROOT / "references/derivative_source_font_protocol.md",
    ):
        pins[str(path.relative_to(data.ROOT))] = data.sha(path)
    if pins["ilm/derivative_ink.py"] != manifest["bindings"]["ilm/derivative_ink.py"]:
        raise ValueError("Changed original codec")
    PUBLIC.mkdir(parents=True, exist_ok=True)
    splits = {}
    complete = []
    images = {}
    examples = {}
    for split in data.SPLITS:
        source_roster = RESERVE.parent / (split + ".sources.jsonl.gz")
        pins[str(source_roster.relative_to(data.ROOT))] = data.sha(source_roster)
        if (
            pins[str(source_roster.relative_to(data.ROOT))]
            != roster["bindings"][str(source_roster.relative_to(data.ROOT))]
        ):
            raise ValueError("Changed public source reservation file")
        totals = defaultdict(Counter)
        substitutions = Counter()
        checked = 0
        for r, expected in zip(
            data.inputs(split),
            data.records(source_roster, data.sha(source_roster)),
            strict=True,
        ):
            checked += 1
            fields = {k: r[k] for k in ink.FIELDS}
            pages = {face: ink.source(**fields, face=face) for face in ink.FONTS}
            if not (
                r["id"] == expected["id"]
                and r["source"] == expected["source"] == opt.digest(pages["primary"])
            ):
                raise ValueError("Changed primary page or order")
            row = dict(
                id=r["id"], group=r["group"], split=split, source=r["source"], faces={}
            )
            for face, page in pages.items():
                decoded = ink.read_source(page)
                fixed, known = opt.canonicalize(page, face)
                identical = fixed == pages["primary"]
                pixel_identical = np.array_equal(
                    opt.grid(fixed), opt.grid(pages["primary"])
                )
                if not (identical and pixel_identical and known == fields):
                    raise ValueError(
                        "Exact atlas must reproduce the current canonical source"
                    )
                counts = {}
                grid = opt.grid(page)
                cells = grid.reshape(4, ink.HEIGHT, -1, ink.WIDTH).transpose(0, 2, 1, 3)
                for pos, (k, target) in enumerate(fields.items()):
                    original = "".join(
                        ink.read_glyph(c.tobytes()) for c in cells[pos, : len(target)]
                    )
                    pairs = Counter(
                        (a, b) for a, b in zip(target, original, strict=True) if a != b
                    )
                    substitutions.update(
                        (face, k, a, b) for (a, b), n in pairs.items() for _ in range(n)
                    )
                    value = dict(
                        n=len(target),
                        matching=len(target) - sum(pairs.values()),
                        edits=Levenshtein.distance(target, decoded[k]),
                        exact=int(target == decoded[k]),
                    )
                    totals[face, k].update(value)
                    counts[k] = value
                totals[face, "page"].update(
                    dict(
                        exact=int(decoded == fields),
                        adapted_exact=int(identical),
                        adapted_pixel_exact=int(pixel_identical),
                    )
                )
                row["faces"][face] = dict(
                    png=opt.digest(page),
                    effective=opt.digest(fixed),
                    fields=counts,
                    exact=decoded == fields,
                )
                if decoded != fields and split not in examples:
                    key = split + "/first_raw_failure"
                    examples[split] = dict(
                        id=r["id"],
                        group=r["group"],
                        face=face,
                        fields=fields,
                        decoded=decoded,
                        adapted=known,
                        primary=r["source"],
                        alternate=opt.digest(pages["alternate"]),
                        member=key,
                    )
                    for label, content in pages.items():
                        images[key + "/" + label + ".png"] = content
            complete.append(row)
        splits[split] = dict(
            pages=checked,
            faces={
                face: {k: totals[face, k] for k in (*ink.FIELDS, "page")}
                for face in ink.FONTS
            },
            substitutions=[
                dict(face=f, field=k, source=a, decoded=b, count=n)
                for (f, k, a, b), n in sorted(substitutions.items())
            ],
        )
    rows = "".join(
        json.dumps(r, separators=(",", ":")) + "\n" for r in complete
    ).encode()
    (PUBLIC / "sources.jsonl.gz").write_bytes(gzip.compress(rows, mtime=0))
    (PUBLIC / "specimens.json").write_text(json.dumps(examples, indent=2) + "\n")
    with ZipFile(PUBLIC / "specimens.zip", "w") as z:
        for k, v in images.items():
            z.writestr(ZipInfo(k), v)
    files = {
        n: data.sha(PUBLIC / n)
        for n in ["sources.jsonl.gz", "specimens.json", "specimens.zip"]
    }
    receipt = dict(
        splits=splits,
        files=files,
        bindings=pins,
        fonts={f: data.sha(Path(p)) for f, p in ink.FONTS.items()},
        pixels="16x24 native 8-bit grayscale cells; no targets or model calls",
        wall_s=perf_counter() - clock,
        maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    (PUBLIC / "result.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(data.sha(PUBLIC / "result.json"))


if __name__ == "__main__":
    audit()
