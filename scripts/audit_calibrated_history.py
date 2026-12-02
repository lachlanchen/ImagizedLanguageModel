"""Recount the answers and the training-only cue selection from their archived measurements."""

from collections import Counter, defaultdict
from functools import lru_cache
from io import BytesIO
import gzip
import json
from zipfile import ZipFile

import numpy as np
from ilm.visual_lm.dictionary_stream import read_strip
from scripts.audit_history_routes import ink_reference
from scripts.train_page_inventory import OUT, WORK, KEYS, sha, write_json, pixels
from scripts.train_sourced_history import STAGES
from scripts.write_lexical_clause import read_page


def main():
    r = json.loads((OUT / "calibrated_results.json").read_text())
    assert (
        sha(WORK / "calibrated_outputs.zip") == r["archive"]
        and sha(WORK / "calibrated_readings.jsonl.gz") == r["receipts"]
    )
    fit = json.loads((OUT / "calibration.json").read_text())
    for a, arm in fit["arms"].items():
        path = OUT / (a + "-calibration.npz")
        assert sha(path) == arm["score_file"]
        with np.load(path) as f:
            for g, choice in enumerate(arm["binding"]["indices"]):
                scores = f["correct"][:, :, f["groups"] == g].sum(0)
                assert (
                    sorted(
                        range(scores.shape[1]),
                        key=lambda j: (
                            -int(scores[:, j].min()),
                            -int(scores[:, j].sum()),
                            j,
                        ),
                    )[0]
                    == choice
                )
    keys = {pixels(k).tobytes(): j for j, k in enumerate(KEYS)}
    stats = defaultdict(Counter)
    trials = defaultdict(dict)
    n = 0
    with ZipFile(WORK / "calibrated_outputs.zip") as z, gzip.open(
        WORK / "calibrated_readings.jsonl.gz", "rt"
    ) as stream:

        @lru_cache(256)
        def page(p):
            _, labels, values = read_page(BytesIO(z.read(p)))
            return {
                keys[k.tobytes()]: v.tobytes()
                for k, v in zip(labels, values, strict=True)
            }

        @lru_cache(256)
        def want(p, l, k):
            return ink_reference(page(p), l, k)

        @lru_cache(256)
        def answer(member):
            return read_strip(BytesIO(z.read(member))).tobytes() if member else b""

        for line in stream:
            s = json.loads(line)
            c, arm, mode, lang, kind, version, p = (
                s[k]
                for k in ("cohort", "arm", "mode", "lang", "kind", "version", "page")
            )
            ok = s["stopped"] and want(p, lang, kind) == answer(s["member"])
            assert ok == s["exact"]
            group = "/".join((c, arm, mode, lang))
            terms = [group + "/" + kind + "/" + version]
            if kind in STAGES:
                terms.append(
                    group
                    + "/single/"
                    + ("present" if STAGES.index(kind) in page(p) else "absent")
                )
            for name in terms:
                stats[name].update(n=1, exact=int(ok), stopped=int(s["stopped"]))
            if kind == "full":
                trials[group, s["index"], s["slot"]][version] = ok
            n += 1
    paired = defaultdict(Counter)
    for (g, _, _), hits in trials.items():
        if len(hits) > 1:
            assert len(hits) == 6
            paired[g].update(n=1, exact=int(all(hits.values())))
    assert paired == r["edits"] and stats == r["groups"] and n == r["readings"]
    sets = {c: {e["family"] for e in rows} for c, rows in r["entries"].items()}
    assert sets["replication"].isdisjoint(sets["confirmation"])
    write_json(
        OUT / "calibrated_audit.json",
        dict(
            readings=n,
            groups=len(stats),
            family_overlap=0,
            raw_archive=r["archive"],
            result=sha(OUT / "calibrated_results.json"),
            stops="Taken from the original decoder receipts",
        ),
    )


if __name__ == "__main__":
    main()
