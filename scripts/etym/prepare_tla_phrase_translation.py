"""Select full component-disjoint cohorts and the pre-specified source-only phrase panels."""

from collections import Counter, defaultdict
import json
import re
from tempfile import TemporaryDirectory
from pathlib import Path

from scripts.etym import tla_phrase_translation_data as data
from scripts.etym import tla_translation_data as native
from scripts.etym import tla_glossary_translation_data as upstream
from scripts.etym.prepare_tla_translation import original, ledger, write
from scripts.etym.audit_tla_translation import native as picture

PREVIOUS = upstream.PUBLIC.parent / "tla_glossary_assessment/reservation.json"
PINS = {
    PREVIOUS: "b849c69aa0a5cadb4c19893c79e24b006f914121665eafa524b17d7633000515",
    upstream.RECEIPT: "50abeeb4d3af7043cdb97671475fc079c3ce1ee7df93378505794a31f58abeef",
    native.RECEIPT: "2883f3371338c789ce30497181e3f1f7035085493c9ab197177e2de2acf9d109",
    native.PUBLIC
    / "train.jsonl.gz": "e678e35fd523b54ba532f5ec406942e74fe56c0f06a412d1c0e3ebd75b29fbba",
    data.PROTOCOL: "a4c1c3941aa9d38a4aa451cd14bdeccb3e16e839494fe8e515c4a8e31e423cb2",
}
FIRST = re.compile(rb'^\s*\{\s*"hieroglyphs"\s*:\s*("(?:[^"\\]|\\.)*")\s*,')


def select(split, rows, excluded, size=24):
    groups = defaultdict(list)
    retained = []
    for r in rows:
        if r["component"] not in excluded:
            groups[r["component"]].append(r["id"])
            retained.append(r)

    def rank(tag, *vals):
        return native.H(native.dump([tag, split, *vals])), vals[-1].encode()

    order = sorted(groups, key=lambda c: rank("tla-phrase-component-v1", c))
    if len(order) < size:
        raise ValueError("Too few eligible components")
    picked = [
        min(groups[c], key=lambda i: rank("tla-phrase-source-v1", c, i))
        for c in order[:size]
    ]
    ranks = {key: i for i, key in enumerate(picked)}
    return [dict(r, panel_rank=ranks.get(r["id"])) for r in retained]


def prepare():
    for p, h in PINS.items():
        assert native.file_hash(p) == h, p
    history = json.loads(upstream.RECEIPT.read_bytes())
    previous = json.loads(PREVIOUS.read_bytes())["cases"]
    excluded = {r["component"] for s in data.SPLITS for r in previous[s]}
    assert len(excluded) == 32
    totals = {}
    indices = {}
    for corpus, expected in history["originals"].items():
        p = original("tla_" + corpus + ".jsonl")
        assert native.file_hash(p) == expected
        with p.open("rb") as f:
            for i, line in enumerate(f):
                m = FIRST.match(line)
                assert m is not None, "First field is not Egyptian"
                indices[f"tla:{corpus}:{i}"] = (len(indices), json.loads(m[1]))
    fit_rows = {r.id: r.source for r in native.train()}
    fit_sources = set(fit_rows.values())
    assert len(fit_rows) == 12712
    old_source = {r.source for s in data.SPLITS for r in native.inputs(s)}
    assert len(old_source) == 128 and not fit_sources & old_source
    data.PUBLIC.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=data.PUBLIC.parent) as tmp:
        stage = Path(tmp)
        for split in data.SPLITS:
            original_rows = list(
                native.records(upstream.checked(split, "sources.jsonl.gz"))
            )
            prior_ids = {r["id"]: r for r in previous[split]}
            old_seen = set()
            for r, src in zip(original_rows, upstream.inputs(split), strict=True):
                assert r["id"] == src.id and src.source_text == indices[src.id][1]
                bank = {}
                assert native.encode(indices[src.id][1], "source", bank) == src.source
                assert picture(src.source, bank) == src.png
                assert src.source not in fit_sources and src.source not in old_source
                if src.id in prior_ids:
                    prior = prior_ids[src.id]
                    assert (prior["component"], prior["source"]) == (
                        src.component,
                        native.H(src.png),
                    )
                    old_seen.add(src.id)
            assert old_seen == prior_ids.keys()
            retained = select(split, original_rows, excluded)
            for r in retained:
                r["prior_structural_dev"] = indices[r["id"]][0] % 5 == 3
                r["archive"] = str(
                    (upstream.PUBLIC / (split + ".sources.zip")).relative_to(data.ROOT)
                )
            panel = [r for r in retained if r["panel_rank"] is not None]
            precomp = {r["component"] for r in original_rows}

            def summary(rs):
                return dict(
                    lines=len(rs),
                    components=len({r["component"] for r in rs}),
                    corpus=Counter(r["corpus"] for r in rs),
                    prior_structural_dev=sum(r["prior_structural_dev"] for r in rs),
                )

            totals[split] = dict(
                original_lines=len(original_rows),
                original_components=len(precomp),
                excluded_components=len(precomp & excluded),
                excluded_lines=len(original_rows) - len(retained),
                full=summary(retained),
                panel=summary(panel),
            )
            ledger(stage / (split + ".sources.jsonl.gz"), retained)
        pins = {p.name: native.file_hash(p) for p in stage.iterdir()}
        write(
            stage / "preparation.json",
            dict(
                protocol_sha256=PINS[data.PROTOCOL],
                api_sha256=native.file_hash(data.__file__),
                builder_sha256=native.file_hash(__file__),
                bindings={str(p.relative_to(data.ROOT)): h for p, h in PINS.items()},
                archive_sha256={
                    s: history["files"][s + ".sources.zip"] for s in data.SPLITS
                },
                source_originals=history["originals"],
                fit_rows=len(fit_rows),
                splits=totals,
                files=pins,
            ),
        )
        for p in sorted(stage.iterdir(), key=lambda p: p.name == "preparation.json"):
            dest = data.PUBLIC / p.name
            if dest.exists():
                assert native.file_hash(p) == native.file_hash(dest)
            else:
                p.rename(dest)
    print(native.file_hash(data.RECEIPT), totals, flush=True)


if __name__ == "__main__":
    prepare()
