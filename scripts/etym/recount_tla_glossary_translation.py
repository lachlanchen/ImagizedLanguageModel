"""Reconstruct the new rosters and both private ledger digests from original edition records."""

from collections import defaultdict
import gzip
from io import BytesIO
import json

from scripts.etym import tla_glossary_translation_data as data
from scripts.etym import tla_translation_data as native
from scripts.etym.audit_tla_translation import physical, native as independent_png
from scripts.etym.prepare_tla_translation import original

SEAL = "50abeeb4d3af7043cdb97671475fc079c3ce1ee7df93378505794a31f58abeef"


def rendered_keys(text, side):
    try:
        return physical(native.encode(text, side))
    except ValueError:
        return None


def recount():
    assert native.file_hash(data.RECEIPT) == SEAL
    seal = json.loads(data.RECEIPT.read_bytes())
    history = {}
    original_order = []
    first = {}
    neighbors = defaultdict(set)
    for corpus, expected in seal["originals"].items():
        source = original("tla_" + corpus + ".jsonl")
        assert native.file_hash(source) == expected
        with source.open("rb") as f:
            for n, line in enumerate(f):
                upstream = json.loads(line)
                id_ = f"tla:{corpus}:{n}"
                block = (corpus, n // 8)
                text = upstream["hieroglyphs"]
                german = upstream["translation"]
                x = rendered_keys(text, "source")
                y = rendered_keys(german, "target")
                for tag, key in (("x", x), ("y", y)):
                    if key is not None:
                        mate = first.setdefault((tag, key), block)
                        neighbors[block].add(mate)
                        neighbors[mate].add(block)
                history[id_] = (block, x, y, text, german)
                original_order.append(id_)
    admitted = {}
    old_surface = set()
    for split in data.SPLITS:
        for previous in native.inputs(split):
            anchor = history[previous.id][0]
            assert anchor not in admitted
            group = {anchor}
            queue = [anchor]
            while queue:
                for related in neighbors[queue.pop()]:
                    if related not in group:
                        group.add(related)
                        queue.append(related)
            assert not (group & admitted.keys())
            admitted.update({block: (split, previous.component) for block in group})
            old_surface.add(physical(previous.source))
    unfit = {
        x
        for _, x, y, _, g in history.values()
        if not y or not any(c.isalpha() for c in g)
    }
    old_german = {y for _, x, y, _, _ in history.values() if x in old_surface}
    fit_x, fit_y = set(), set()
    for row in native.train():
        fit_x.add(physical(row.source))
        fit_y.add(physical(row.target))
    expected = {s: defaultdict(list) for s in data.SPLITS}
    for id_ in original_order:
        block, x, y, _, _ = history[id_]
        if block in admitted and x is not None and x not in unfit:
            expected[admitted[block][0]][x].append(id_)
    protected_x = old_surface | fit_x
    protected_y = old_german | fit_y
    results = {}
    for split, buckets in expected.items():
        candidates = [
            ids
            for x, ids in buckets.items()
            if x not in protected_x
            and all(history[i][2] not in protected_y for i in ids)
        ]
        means = BytesIO()
        addresses = 0
        with gzip.GzipFile(
            fileobj=means, filename="", mtime=0, compresslevel=5, mode="wb"
        ) as refs:
            for query, ids in zip(data.inputs(split), candidates, strict=True):
                block, x, _, text, _ = history[ids[0]]
                assert (
                    query.id == ids[0] and (split, query.component) == admitted[block]
                )
                assert query.source_text == text
                palette = {}
                keys = native.encode(text, "source", palette)
                assert (
                    query.source == keys and independent_png(keys, palette) == query.png
                )
                entries = []
                for id_ in ids:
                    _, corpus, n = id_.split(":")
                    _, source_key, _, surface, german = history[id_]
                    assert source_key == x
                    entries.append(
                        dict(
                            id=id_,
                            corpus=corpus,
                            row=int(n),
                            source_text=surface,
                            target_text=german,
                            target=native.render_known(german),
                        )
                    )
                refs.write(native.dump(dict(id=query.id, entries=entries)) + b"\n")
                addresses += len(entries)
        digest = native.H(means.getvalue())
        assert digest == seal["files"][split + ".references.jsonl.gz"]
        assert (
            native.file_hash(data.PRIVATE / (split + ".references.jsonl.gz")) == digest
        )
        results[split] = dict(
            ordered_native_pngs=len(candidates),
            private_original_links=addresses,
            reconstructed_reference_sha256=digest,
        )
    return dict(
        preparation_sha256=SEAL,
        recount_code_sha256=native.file_hash(__file__),
        original_sentence_records=len(history),
        distinct_protected_inputs=len(protected_x),
        distinct_protected_german_surfaces=len(protected_y),
        split_results=results,
    )


if __name__ == "__main__":
    result = recount()
    path = data.PUBLIC / "independent_recount.json"
    encoded = (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode()
    if path.exists() and path.read_bytes() != encoded:
        raise ValueError("Different previous recount")
    path.write_bytes(encoded)
    print(native.file_hash(path))
