"""Reserve disjoint components using original FIT sentence addresses and pictured words only."""

from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json

from scripts import assess_visual_usage as a
from scripts.reserve_tla_translation import DATA, ROOT, checked

OUT = ROOT / "references/evidence/tla_word_reading_assessment"
PROTOCOL = ROOT / "references/tla_word_reading_assessment_protocol.md"
PROTOCOL_SHA = "2d9e5d933a81c229ba061b15ab4abc659552516ca52c335564c34d883c4b9cb0"
OLD_SHA = "2883f3371338c789ce30497181e3f1f7035085493c9ab197177e2de2acf9d109"


def packed(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()


def subset(sizes):
    largest = min(sizes, key=lambda c: (-sizes[c], c.encode()))
    rank = lambda c: (sha256(packed(["tla-word-reading-held-v1", c])).digest(), c)
    return largest, sorted((c for c in sizes if c != largest), key=rank)[:24]


def assign(held):
    groups = defaultdict(list)
    for r in held:
        for w in r["words"]:
            groups[w["form_sha256"]].append((r, w))
    for group in groups.values():
        for i, (r, w) in enumerate(group):
            donor = None
            for offset in range(1, len(group)):
                other, v = group[(i + offset) % len(group)]
                if (
                    r["id"] != other["id"]
                    and r["source_sha256"] != other["source_sha256"]
                ):
                    donor = (other, v)
                    break
            w["donor_id"] = donor[1]["id"] if donor else None
            w["donor_component"] = donor[0]["component"] if donor else None
            w["donor_position"] = donor[1]["position"] if donor else None


def run():
    from scripts.etym import tla_translation_data as d

    checked(PROTOCOL, PROTOCOL_SHA)
    prep = json.loads(checked(DATA / "preparation.json", OLD_SHA))
    path = DATA / "train.jsonl.gz"
    a.require(a.hashfile(path) == prep["files"][path.name], "Changed former FIT")
    sources = []
    with gzip.open(path, "rb") as stream:
        for b in stream:
            r = json.loads(b)
            sources.append((r["id"], r["component"], r["source"]))
    sizes = Counter(c for _, c, _ in sources)
    a.require(
        len(sizes) == 87
        and len(sources) == 12712
        and len({r[0] for r in sources}) == 12712,
        "Wrong FIT universe",
    )
    largest, held_components = subset(sizes)
    palette = d.train_palette()
    fit_hashes = set()
    fit = []
    held = []
    for rid, component, seq in sources:
        digest = sha256(packed(seq)).hexdigest()
        if component not in held_components:
            fit_hashes.add(digest)
            fit.append(dict(id=rid, component=component))
            continue
        raw = d.pack(seq, palette)
        a.require(d.read(raw) == tuple(map(tuple, seq)), "Source PNG differs")
        row = dict(
            id=rid,
            component=component,
            source_sha256=digest,
            png_sha256=sha256(raw).hexdigest(),
            words=[],
        )
        start = 0
        for slot, word in enumerate(seq):
            end = start + len(word)
            if word:
                row["words"].append(
                    dict(
                        id=f"{rid}/word/{slot}",
                        position=len(row["words"]),
                        word=slot,
                        start=start,
                        end=end,
                        form_sha256=sha256(packed(word)).hexdigest(),
                    )
                )
            start = end + 1
        a.require(
            row["words"] and digest not in fit_hashes,
            "Unexpected empty or repeated held source in FIT",
        )
        held.append(row)
    a.require(
        fit_hashes.isdisjoint(r["source_sha256"] for r in held),
        "Shared complete optical source",
    )
    assign(held)
    all_words = [(r, w) for r in held for w in r["words"]]
    pins = {}
    for name, rows in (("fit.ids.jsonl.gz", fit), ("held.sources.jsonl.gz", held)):
        p = OUT / name
        a.save(p, gzip.compress(b"".join(packed(r) + b"\n" for r in rows), mtime=0))
        pins[name] = a.hashfile(p)
    receipt = dict(
        protocol_sha256=PROTOCOL_SHA,
        old_preparation_sha256=OLD_SHA,
        old_fit_sha256=prep["files"][path.name],
        script_sha256=a.hashfile(__file__),
        largest_fit_component=largest,
        components_by_size=sizes,
        held_components=held_components,
        fit_components=sorted(set(sizes) - set(held_components)),
        fit_rows=len(fit),
        held_rows=len(held),
        held_positions=len(all_words),
        held_distinct_forms=len({w["form_sha256"] for _, w in all_words}),
        held_unique_sources=len({r["source_sha256"] for r in held}),
        fit_unique_sources=len(fit_hashes),
        exchangeable=sum(w["donor_id"] is not None for _, w in all_words),
        different_component_donors=sum(
            w["donor_id"] is not None and w["donor_component"] != r["component"]
            for r, w in all_words
        ),
        files=pins,
    )
    a.save(OUT / "reservation.json", a.encode(receipt))
    print(
        a.hashfile(OUT / "reservation.json"),
        {
            k: receipt[k]
            for k in (
                "fit_rows",
                "held_rows",
                "held_positions",
                "held_distinct_forms",
                "exchangeable",
                "different_component_donors",
            )
        },
        pins,
    )


if __name__ == "__main__":
    run()
