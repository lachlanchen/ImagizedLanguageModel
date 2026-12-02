"""Read the archived routed answer images back against the printed source rows and questions."""

from collections import Counter, defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

from ilm.visual_lm.dictionary_stream import read_strip
from ilm.visual_lm.pictured_cues import PicturedCues
from scripts.train_page_inventory import (
    MODEL,
    OUT,
    WORK,
    KEYS,
    TYPES,
    pixels,
    sha,
    write_json,
)
from scripts.train_sourced_history import STAGES, LABELS, GLOSS, LINE_END, MISSING
from scripts.write_lexical_clause import read_page


def main():
    r = json.loads((OUT / "routing.json").read_text())
    assert r["archive"] == sha(WORK / "routed.zip") and r["records"] == sha(
        WORK / "routed.jsonl.gz"
    )
    router = PicturedCues(MODEL / "pictured_cues.npz")
    prompts = {}
    for bank, qs in r["prompts"].items():
        for p in qs:
            q = p["question"]
            group, _ = router.locate(pixels(q))
            assert group == p["chosen"]
            prompts[bank, p["lang"], p["requested"], p["slot"]] = (group, q)
    keys = {pixels(k).tobytes(): i for i, k in enumerate(KEYS)}
    tally = defaultdict(Counter)
    cases = defaultdict(dict)
    n = 0
    with ZipFile(WORK / "routed.zip") as bank, ZipFile(
        WORK / "development/streams.zip"
    ) as dev, ZipFile(WORK / "replication/streams.zip") as replication, gzip.open(
        WORK / "routed.jsonl.gz", "rt"
    ) as log:
        archives = {"development": dev, "replication": replication}

        @lru_cache(270)
        def page(c, p):
            _, labels, vals = read_page(BytesIO(archives[c].read(p)))
            return {
                keys[k.tobytes()]: v.tobytes()
                for k, v in zip(labels, vals, strict=True)
            }

        @lru_cache(512)
        def target(c, p, lang, kind):
            fields = page(c, p)
            l = int(lang == "zh")
            stages = [
                s
                for s in range(3)
                if s in fields and (kind not in STAGES or STAGES[s] == kind)
            ]
            if not stages:
                return pixels(MISSING[l]).tobytes()
            if kind == "reverse":
                stages.reverse()
            note = kind == "full" and 3 in fields
            blocks = []
            for i, s in enumerate(stages):
                punctuation = LINE_END[l] if l or i + 1 < len(stages) or note else "."
                blocks.extend(
                    (
                        pixels(LABELS[l][s]).tobytes(),
                        fields[s],
                        pixels(punctuation).tobytes(),
                    )
                )
            if note:
                blocks.extend((pixels(GLOSS[l]).tobytes(), fields[3]))
            return b"".join(blocks)

        @lru_cache(512)
        def written(member):
            if not member:
                return b""
            blob = bank.read(member)
            assert sha256(blob).hexdigest() + ".png" == member
            return read_strip(BytesIO(blob)).tobytes()

        for line in log:
            a = json.loads(line)
            c, b, l, k, v, pg = (
                a[s] for s in ("cohort", "bank", "lang", "kind", "version", "page")
            )
            g, q = prompts[b, l, k, a["slot"]]
            if a["mode"] == "fragment":
                assert a["chosen"] == g
            if a["mode"] == "intended":
                assert a["chosen"] == 6 * int(l == "zh") + TYPES.index(k)
            ok = a["stopped"] and target(c, pg, l, k) == written(a["member"])
            assert ok == a["exact"]
            pre = "/".join((c, b, a["arm"], a["mode"], l))
            names = [pre + "/" + k + "/" + v]
            if k in STAGES:
                names.append(
                    pre
                    + "/single/"
                    + ("present" if STAGES.index(k) in page(c, pg) else "absent")
                )
            for name in names:
                tally[name].update(n=1, exact=int(ok), stopped=int(a["stopped"]))
            if k == "full":
                cases[pre, a["index"], a["slot"]][v] = ok
            n += 1
    edits = defaultdict(Counter)
    for (pre, _, _), g in cases.items():
        if len(g) > 1:
            assert len(g) == 6
            edits[pre].update(n=1, exact=int(all(g.values())))
    assert edits == r["edits"] and tally == r["scores"]
    write_json(
        OUT / "routing_audit.json",
        dict(
            readings=n,
            groups=len(tally),
            edit_groups=len(edits),
            result=sha(OUT / "routing.json"),
            stopping="Original writer decisions. Pixel comparisons independently repeated.",
        ),
    )


if __name__ == "__main__":
    main()
