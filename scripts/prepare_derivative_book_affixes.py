"""Qualify addressed private signed-affix wording from the original derivative FIT fold."""

from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import resource
import sqlite3
from tempfile import NamedTemporaryFile
from time import perf_counter

from scripts.audit_derivative_fit_book_overlap import CATALOG, GRAPH, RECORDS
from scripts.etym import affix_definition_data as data
from scripts.etym import derivative_book_affixes as access

ROOT = data.ROOT
OLD = data.PUBLIC.with_name("derivative_fit_book_overlap") / "result.json"
PROTOCOL = ROOT / "references/derivative_book_affix_dictionary_protocol.md"
SHELF = GRAPH.parent.parent
CORPORA = {v: k for k, v in CATALOG.items()}
WHITESPACE = re.compile(r"\S+")
HAN = re.compile(r"[\u3400-\u9fff]")
LETTER = re.compile(r"[A-Za-z]")
WITNESS_SQL = """
WITH cited(assertion_id,evidence_id) AS (
 SELECT a.assertion_id,x.evidence_id FROM relation_assertions a
 JOIN assertion_evidence x USING(assertion_id) WHERE a.basis='book'
 UNION
 SELECT s.assertion_id,x.evidence_id FROM relation_assertion_supports s
 JOIN relation_assertion_support_evidence x USING(support_id)
 WHERE s.basis='book' AND s.status='accepted'
)
SELECT DISTINCT a.source_entity_id, a.relation, a.target_entity_id,
 a.assertion_id, e.evidence_id, e.corpus_id, e.source_entry_id, e.source_hash
FROM cited JOIN relation_assertions a USING(assertion_id)
JOIN evidence_records e USING(evidence_id)
JOIN training_edges t ON t.source_entity_id=a.source_entity_id
 AND t.relation=a.relation AND t.target_entity_id=a.target_entity_id
WHERE a.status='accepted' AND a.relation IN ('has-component','has-meaning')
 AND EXISTS(SELECT 1 FROM relation_assertion_slots x WHERE x.assertion_id=a.assertion_id)
ORDER BY 1,2,3,4,5
"""


def fingerprint(s):
    return sha256(s.encode("utf8")).hexdigest()


def fields_at(addresses):
    """Index only fields at the cited book/entry; retain exact local offsets."""
    fields = defaultdict(list)
    pins = {"ILM/books.jsonl": data.sha(RECORDS)}
    with RECORDS.open() as stream:
        for line, raw in enumerate(stream, 1):
            record = json.loads(raw)
            for s in record["sources"]:
                addr = CATALOG[s["book"]], s.get("entry")
                if addr in addresses:
                    fields[addr].append(
                        (
                            dict(
                                file="ILM/books.jsonl",
                                line=line,
                                record=record["id"],
                                field="text",
                            ),
                            record["text"],
                        )
                    )
    for short in ("affix", "root"):
        corpus = CATALOG[short]
        if all(book != corpus for book, _ in addresses):
            continue
        for path in [
            SHELF / corpus / "json/entries.jsonl",
            SHELF
            / "vocabulary-dictionaries-editorial-polish"
            / f"english-{short}-dictionary-jin"
            / "new-color-editorial-version/output/json/entries-editorial.jsonl",
        ]:
            name = str(path.relative_to(SHELF))
            pins[name] = data.sha(path)
            with path.open() as stream:
                for line, raw in enumerate(stream, 1):
                    record = json.loads(raw)
                    addr = corpus, record["id"]
                    if addr in addresses:
                        for i, cell in enumerate(record["cells"]):
                            fields[addr].append(
                                (
                                    dict(
                                        file=name,
                                        line=line,
                                        field="cells",
                                        cell=i,
                                        page=record["source_page"],
                                    ),
                                    cell,
                                )
                            )
    return fields, pins


def occurrences(text, wording):
    tokens = WHITESPACE.findall(wording)
    if not tokens:
        return
    pattern = r"\s+".join(map(re.escape, tokens))
    for match in re.finditer(pattern, text):
        yield match.start(), match.end(), match.group()


def assemble(rows):
    per_term = defaultdict(dict)
    for row in rows:
        for role in ("head", "base"):
            anchor = per_term[row[role]].setdefault(
                row["id"], dict(id=row["id"], group=row["group"], roles=[])
            )
            anchor["roles"].append(role)
    links = defaultdict(list)
    with sqlite3.connect(GRAPH.as_uri() + "?mode=ro&immutable=1", uri=True) as db:
        for s, r, t, assertion, evidence, book, entry, source_hash in db.execute(
            WITNESS_SQL
        ):
            if book in CORPORA and entry:
                links[s, r, t].append(
                    dict(
                        assertion=assertion,
                        evidence=evidence,
                        book=book,
                        entry=entry,
                        source_hash=source_hash,
                    )
                )
        terms = {
            k: v
            for k, v in db.execute(
                "SELECT entity_id,text FROM terms WHERE language='en'"
            )
            if v in per_term
        }
        morph = {
            r[0]: r[1:]
            for r in db.execute("SELECT entity_id,language,kind,form FROM morphemes")
        }
        sense = {
            r[0]: r[1:]
            for r in db.execute(
                "SELECT entity_id,subject_entity_id,language,definition FROM meanings"
            )
        }
    parts = [edge for edge in links if edge[1] == "has-component" and edge[0] in terms]
    downstream = defaultdict(list)
    for edge in sorted(links):
        if edge[1] == "has-meaning":
            downstream[edge[0]].append(edge)
    roles = Counter()
    senses = {}
    typed_paths = 0
    for parent in sorted(parts):
        term = terms[parent[0]]
        component = parent[2]
        lang, kind, form = morph[component]
        for child in downstream[component]:
            roles[kind] += 1
            subject, tag, wording = sense[child[2]]
            data.check(subject == component, "Meaning belongs to a different entity")
            affix = access.signed(form, kind) if lang == "en" else None
            if not affix:
                continue
            typed_paths += 1
            row = senses.setdefault(
                child,
                dict(
                    affix=affix,
                    kind=kind,
                    form=form,
                    component_id=component,
                    meaning_id=child[2],
                    tag=tag,
                    wording=wording,
                    meaning_witnesses=links[child],
                    paths=[],
                ),
            )
            row["paths"].append(
                dict(
                    term=term,
                    term_id=parent[0],
                    relation=parent[1],
                    witnesses=links[parent],
                    fit=list(per_term[term].values()),
                )
            )
    addresses = {
        (w["book"], w["entry"]) for r in senses.values() for w in r["meaning_witnesses"]
    }
    fields, pins = fields_at(addresses)
    for row in senses.values():
        matches = []
        for book, entry in sorted(
            {(w["book"], w["entry"]) for w in row["meaning_witnesses"]}
        ):
            for loc, text in fields[book, entry]:
                for start, end, surface in occurrences(text, row["wording"]):
                    matches.append(
                        dict(
                            book=book,
                            entry=entry,
                            **loc,
                            start=start,
                            end=end,
                            surface=surface,
                        )
                    )
        row["matches"] = matches
    return (
        list(senses.values()),
        dict(
            first_edges=len(parts),
            paths=sum(roles.values()),
            by_component_role=dict(roles),
            exact_signed_paths=typed_paths,
        ),
        pins,
    )


# Reviewed indices into paired quotation marks in the cited original Jin entry.
# Each positive is a component definition. Two comparative mentions have no
# directly attached English definition of the requested spelling at that address.
REVIEW = {
    "-en": ("p0667-t050-r001", 0),
    "intro-": ("p0480-t052-r001", 1),
    "super-": ("p0479-t032-r001", None),
    "post-": ("p0494-t044-r001", 0),
    "eu-": ("p0473-t050-r001", 0),
    "amphi-": ("p0448-t021-r001", None),
    "-less": ("p0681-t001-r001", 0),
    "-ism": ("p0674-t013-r001", 0),
    "syn-": ("p0500-t001-r001", 0),
    "-ize": ("p0677-t048-r001", 0),
    "apo-": ("p0453-t057-r001", 0),
}


def verify_cues(senses):
    import unicodedata

    data.check(
        set(r["affix"] for r in senses) == REVIEW.keys(), "Review inventory differs"
    )
    addresses = {(CATALOG["affix"], entry) for entry, _ in REVIEW.values()}
    fields, _ = fields_at(addresses)
    public = []
    original = CATALOG["affix"] + "/json/entries.jsonl"
    for rec in senses:
        key = rec["affix"]
        entry, index = REVIEW[key]
        graph_wording = rec.pop("wording")
        witnesses = {(w["book"], w["entry"]) for w in rec["meaning_witnesses"]}
        data.check(witnesses == {(CATALOG["affix"], entry)}, "Different sense witness")
        original_fields = {
            loc["cell"]: (loc, v)
            for loc, v in fields[CATALOG["affix"], entry]
            if loc["file"] == original
        }
        loc, cell = original_fields[1]
        header = unicodedata.normalize("NFKC", original_fields[0][1]).lower().split()
        rec.update(
            graph_wording=graph_wording,
            wording=None,
            verified_component=False,
            english_cue=False,
            book_context_language="en-zh",
            source_locator=None,
            graph_verbatim_on_own_gloss=False,
        )
        if index is None:
            reason = "comparison_to_another_spelling"
        else:
            data.check(key in header, "Signed component absent from original heading")
            matches = list(re.finditer("＂([^＂]*)＂", cell))
            match = matches[index]
            wording = match.group(1)
            data.check(
                bool(LETTER.search(wording)) and not HAN.search(wording),
                "English cue differs",
            )
            start, end = match.span(1)
            rec.update(
                wording=wording,
                verified_component=True,
                english_cue=True,
                source_locator=dict(
                    book=CATALOG["affix"],
                    entry=entry,
                    **loc,
                    start=start,
                    end=end,
                    quotation=index,
                ),
                graph_verbatim_on_own_gloss=(graph_wording == wording),
            )
            if graph_wording == wording:
                reason = "same_wording"
            elif re.findall("[a-z]+", graph_wording.lower()) == re.findall(
                "[a-z]+", wording.lower()
            ):
                reason = "same_english_words_source_punctuation"
            else:
                reason = "other_gloss_in_same_entry"
        rec["decision"] = reason
        public.append(
            dict(
                affix=key,
                meaning_id=rec["meaning_id"],
                component_id=rec["component_id"],
                entry=entry,
                first_edges=len(rec["paths"]),
                decision=reason,
                graph_declared_language=rec["tag"],
                graph_sha256=fingerprint(graph_wording),
                graph_verbatim_anywhere_in_entry=bool(rec["matches"]),
                source_locator=rec["source_locator"],
                original_wording_sha256=fingerprint(rec["wording"])
                if rec["verified_component"]
                else None,
            )
        )
    return sorted(public, key=lambda r: r["affix"])


def coverage(rows, keys):
    hits = [r for r in rows if r["affix"] in keys]
    return dict(
        available_keys=sorted(keys),
        queried_keys=len({r["affix"] for r in hits}),
        rows=len(hits),
        families=len({r["group"] for r in hits}),
        by_affix={k: sum(r["affix"] == k for r in hits) for k in sorted(keys)},
    )


def profile(senses, rows, required_families):
    def supported(path):
        return any(a["group"] in required_families for a in path["fit"])

    eligible = [r for r in senses if any(supported(p) for p in r["paths"])]
    strict = [r for r in eligible if r["graph_verbatim_on_own_gloss"]]
    original = [r for r in eligible if r["verified_component"]]
    keyed = {r["affix"] for r in original}
    attached = {role: set() for role in ("base", "head")}
    for sense in original:
        for path in sense["paths"]:
            for a in path["fit"]:
                if a["group"] in required_families:
                    for role in a["roles"]:
                        attached[role].add((a["id"], sense["affix"]))
    exact_rows = {
        role: {r["id"] for r in rows if (r["id"], r["affix"]) in pairs}
        for role, pairs in attached.items()
    }
    joined = coverage(rows, keyed)
    return dict(
        denominator=len(rows),
        families=len(required_families),
        supplied_affixes=len({r["affix"] for r in rows}),
        graph=coverage(rows, {r["affix"] for r in eligible}),
        strict=coverage(rows, {r["affix"] for r in strict}),
        original=joined,
        prefix=coverage(rows, {k for k in keyed if k.endswith("-")}),
        suffix=coverage(rows, {k for k in keyed if k.startswith("-")}),
        exact_supplied_affix_also_on_head=len(exact_rows["head"]),
        exact_supplied_affix_also_on_base=len(exact_rows["base"]),
        exact_supplied_affix_on_either=len(exact_rows["head"] | exact_rows["base"]),
        qualified=(joined["queried_keys"] >= 12 and joined["rows"] >= 200),
    )


def source_fields(stream):
    return [{k: r[k] for k in ("id", "group", "head", "base", "affix")} for r in stream]


def main():
    from scripts.etym import definition_count_data as inner

    start = perf_counter()
    data.check(len(os.sched_getaffinity(0)) == 1, "Pin the preparation to one CPU")
    old = json.loads(OLD.read_bytes())
    data.check(
        data.sha(GRAPH) == old["graph_sha256"]
        and data.sha(RECORDS) == old["books_sha256"],
        "Shelf changed",
    )
    rows = source_fields(data.train())
    inner_rows = source_fields(inner.train())
    by_id = {r["id"]: r for r in rows}
    data.check(
        all(by_id[r["id"]] == r for r in inner_rows),
        "Inner FIT is not a source-identical subset",
    )
    senses, shape, files = assemble(rows)
    union = old["coverage"]["either"]
    data.check(
        shape["first_edges"] == union["project_book_has-component"]["edges"]
        and shape["paths"] == union["both_edges_project_book"]["paths"],
        "Original graph coverage differs",
    )
    public = verify_cues(senses)
    bank = dict(senses=senses, bases=sorted({r["base"] for r in rows}))
    access.PRIVATE.mkdir(exist_ok=True, parents=True, mode=0o700)
    payload = json.dumps(
        bank, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()
    with NamedTemporaryFile(dir=access.PRIVATE) as stream:
        with gzip.GzipFile(fileobj=stream, filename="", mode="wb", mtime=0) as g:
            g.write(payload)
        stream.flush()
        staged = Path(stream.name + ".ready")
        os.link(stream.name, staged)
        staged.replace(access.BANK)
    outer = profile(senses, rows, {r["group"] for r in rows})
    inner_profile = profile(senses, inner_rows, {r["group"] for r in inner_rows})
    git_paths = [
        PROTOCOL,
        OLD,
        Path(access.__file__),
        Path(__file__).resolve(),
        data.RECEIPT,
        inner.RECEIPT,
        data.PUBLIC / "fit.jsonl.gz",
        inner.PUBLIC / "train.jsonl.gz",
        ROOT / "scripts/audit_derivative_fit_book_overlap.py",
        Path(data.__file__),
        Path(inner.__file__),
    ]
    receipt = dict(
        original_fit=outer,
        writer_fit=inner_profile,
        graph=shape,
        review=public,
        private_bank_sha256=data.sha(access.BANK),
        graph_sha256=old["graph_sha256"],
        shelf_files=files,
        bindings={str(p.relative_to(ROOT)): data.sha(p) for p in git_paths},
        resource=dict(
            affinity=sorted(os.sched_getaffinity(0)),
            seconds=perf_counter() - start,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )
    access.PUBLIC.mkdir(exist_ok=True, parents=True)
    if access.RECEIPT.exists():
        published = json.loads(access.RECEIPT.read_bytes())
        data.check(
            published | {"resource": receipt["resource"]} == receipt,
            "Reconstructed sources or coverage differ from the published receipt",
        )
    else:
        access.RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(data.sha(access.RECEIPT))


if __name__ == "__main__":
    main()
