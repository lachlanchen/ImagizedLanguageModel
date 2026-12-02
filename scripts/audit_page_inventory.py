"""Recover decisions from the actual row images and output pixels on both reserved panels."""

from collections import Counter, defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np
from safetensors.numpy import load_file
from ilm.visual_lm.dictionary_stream import read_strip
from scripts.train_page_inventory import (
    OUT,
    MODEL,
    WORK,
    ROOT,
    KEYS,
    TYPES,
    feature,
    pixels,
    write_json,
    sha,
)
from scripts.train_sourced_history import LABELS, STAGES, target
from scripts.write_lexical_clause import read_page


def inspect_panel(name):
    r = json.loads((OUT / (name + ".json")).read_text())
    work = WORK / name
    assert (
        sha(work / "streams.zip") == r["archive"]
        and sha(work / "predictions.jsonl.gz") == r["receipts"]
    )
    keys = {pixels(k).tobytes(): i for i, k in enumerate(KEYS)}
    weights = {
        arm: (
            ROOT / "models/sourced_history/repeated.safetensors"
            if arm in ("prior", "no-repeat")
            else MODEL / (arm + ".safetensors")
        )
        for arm in r["weights"]
    }
    atlas = {a: load_file(str(p))["atlas"] for a, p in weights.items()}
    assert all(sha(p) == r["weights"][a] for a, p in weights.items())
    groups, sets = defaultdict(Counter), defaultdict(dict)
    page_ids, seen_request, all_cases = {}, set(), {}
    records = 0
    with ZipFile(work / "streams.zip") as z, gzip.open(
        work / "predictions.jsonl.gz", "rt"
    ) as f:

        def blob(member):
            b = z.read(member)
            assert member.split("/")[-1] == sha256(b).hexdigest() + ".png"
            return b

        @lru_cache(128)
        def unpack(page):
            heading, labels, vals = read_page(BytesIO(blob(page)))
            ids = [keys[k.tobytes()] for k in labels]
            return heading, ids, vals

        @lru_cache(512)
        def expected(page, lang, kind):
            _, ids, vals = unpack(page)
            source = dict(zip(ids, vals, strict=True))
            segments = target(
                int(lang == "zh"), TYPES.index(kind), sum(1 << k for k in ids)
            )
            return np.concatenate(
                [source[s] if isinstance(s, int) else pixels(s) for s in segments]
            )

        for line in f:
            a = json.loads(line)
            i, arm, lang, k, j, v = (
                a[s] for s in ("index", "arm", "lang", "kind", "j", "version")
            )
            identity = (i, arm, lang, k, j, v)
            assert identity not in all_cases
            ref = expected(a["page"], lang, k)
            head, ids, vals = unpack(a["page"])
            source = dict(zip(ids, vals, strict=True))
            assert (i, v) not in page_ids or page_ids[i, v] == a["page"]
            page_ids[i, v] = a["page"]
            if a["question"] not in seen_request:
                read_strip(BytesIO(blob(a["question"])))
                seen_request.add(a["question"])
            cells = (
                read_strip(BytesIO(blob(a["answer"])))
                if a["answer"]
                else np.empty((0, 32, 32), np.uint8)
            )
            trace = a["actions"]
            offset = len(atlas[arm]) + 1
            assert all(0 < x < offset + len(vals) for x in trace[:-1])
            assert 0 <= trace[-1] < offset + len(vals)
            traced = [
                vals[x - offset] if x >= offset else atlas[arm][x - 1 : x]
                for x in trace
                if x
            ]
            assert np.array_equal(
                np.concatenate(traced) if traced else np.empty_like(cells), cells
            )
            stop = trace[-1] == 0
            assert stop or len(trace) == 140
            if arm == "no-repeat":
                copied = [x for x in trace if x >= offset]
                assert len(copied) == len(set(copied))
            ok = stop and np.array_equal(cells, ref)
            wrong = 0
            as_bytes = cells.tobytes()
            for idx, label in enumerate(LABELS[lang == "zh"]):
                pref = pixels(label).tobytes()
                start = 0
                while (pos := as_bytes.find(pref, start)) != -1:
                    start = pos + 1
                    end = pos + len(pref)
                    if pos % 1024 or end >= len(as_bytes):
                        continue
                    wrong += int(
                        idx not in source
                        or as_bytes[end : end + 1024] != source[idx].tobytes()
                    )
            assert (ok, stop, wrong) == (
                a["exact"],
                a["stopped"],
                a["unsupported_labels"],
            )
            all_cases[identity] = ok
            records += 1
            if r["entries"][i]["example"]:
                continue
            counts = dict(
                n=1, exact=int(ok), stopped=int(stop), unsupported_labels=wrong
            )
            groups["/".join((arm, lang, k, v))].update(counts)
            if k in STAGES:
                availability = "present" if STAGES.index(k) in ids else "absent"
                assert a["availability"] == availability
                groups["/".join((arm, lang, "single", availability))].update(counts)
            if k == "full" and len(r["entries"][i]["stages"]) == 3:
                sets[arm, lang, i, j][v] = ok
        for (i, version), page in page_ids.items():
            if version == "original":
                continue
            h, ids, values = unpack(page)
            base, left, original = unpack(page_ids[i, "original"])
            assert np.array_equal(h, base)
            if version == "swap-keys":
                assert ids == [1 - k if k in (0, 1) else k for k in left]
                assert all(
                    np.array_equal(x, y) for x, y in zip(values, original, strict=True)
                )
            elif version == "replace":
                assert left == ids and [
                    k
                    for k, x, y in zip(ids, values, original, strict=True)
                    if not np.array_equal(x, y)
                ] == [i % 3]
            else:
                idx = STAGES.index(version.removeprefix("missing-"))
                assert ids == [k for k in left if k != idx]
                assert all(
                    np.array_equal(x, original[left.index(k)])
                    for k, x in zip(ids, values, strict=True)
                )
    complete = defaultdict(Counter)
    delta = defaultdict(Counter)
    for (arm, lang, i, j), out in sets.items():
        assert len(out) == 6
        complete[arm + "/" + lang].update(n=1, exact=int(all(out.values())))
        if arm == "inventory":
            control = all(sets["matched", lang, i, j].values())
            delta[lang].update(
                gain=int(all(out.values()) and not control),
                loss=int(control and not all(out.values())),
            )
    assert r["stats"] == groups and r["complete"] == complete and r["trials"] == records
    return dict(
        trials=records,
        pages=len(page_ids),
        wordings=len(seen_request),
        weight_control_pairs=delta,
        outcome_sha=sha(OUT / (name + ".json")),
    )


def margin():
    raw = np.stack([feature(pixels(k)) for k in KEYS]).astype(np.float64)
    state = load_file(str(MODEL / "inventory.safetensors"))
    subsets = np.array([[(m >> j) & 1 for j in range(4)] for m in range(16)])
    out = {}
    for name, matrix in [
        ("raw", raw),
        ("learned", raw @ state["overview.weight"].astype(np.float64).T),
    ]:
        measurements = subsets @ matrix
        distances = np.linalg.norm(
            measurements[:, None] - measurements[None, :], axis=-1
        )
        np.fill_diagonal(distances, np.inf)
        a, b = np.unravel_index(np.argmin(distances), distances.shape)
        delta = float(distances[a, b])
        out[name] = dict(
            min_l2=delta, strict_noise_radius=delta / 2, closest_masks=[int(a), int(b)]
        )
    return out


if __name__ == "__main__":
    d = {name: inspect_panel(name) for name in ("development", "replication")}
    d["margin"] = margin()
    write_json(OUT / "audit.json", d)
    print(d)
