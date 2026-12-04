"""Audit addressed, accepted LKT relations for terms in the admitted derivation FIT bank."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3

from scripts.etym import affix_definition_data as data

BOOK = Path.home() / "Nutstore Files/Share/LLMRAG/ILM"
GRAPH = BOOK / "knowledge-graph.sqlite3"
RECORDS = BOOK / "books.jsonl"
OUT = data.ROOT / "references/evidence/derivative_fit_book_overlap"
WORD = re.compile(r"[A-Za-z]+")
HAN = re.compile(r"[\u3400-\u9fff]")
CATALOG = {
    "root": "english-root-dictionary-jin-pdf2tex",
    "affix": "english-affix-dictionary-jin-pdf2tex",
    "word-origins": "word-origins",
    "questions": "book-of-questions-stock-card-book",
    "answers": "book-of-answers-paul-card-book",
}


def write(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def scan():
    prep = data.manifest()
    if data.sha(GRAPH) != prep["lkt"]["sha256"]:
        raise ValueError("Private graph checksum mismatch")
    rows = list(data.train())
    words = set(r[k] for r in rows for k in ("base", "head"))
    all_links = {}
    outgoing = defaultdict(list)
    supports = defaultdict(list)
    components = {}
    meanings = {}
    term_matches = defaultdict(list)
    with sqlite3.connect(GRAPH.as_uri() + "?mode=ro&immutable=1", uri=True) as db:
        for sid, rel, tid in db.execute(
            "SELECT source_entity_id,relation,target_entity_id FROM training_edges ORDER BY 1,2,3"
        ):
            address = (sid, rel, tid)
            outgoing[sid].append(address)
            all_links[address] = True
        for sid, term in db.execute(
            "SELECT entity_id,text FROM terms WHERE language='en'"
        ):
            if term in words:
                term_matches[term].append(sid)
        for mid, form, lang, kind in db.execute(
            "SELECT entity_id,form,language,kind FROM morphemes"
        ):
            components[mid] = dict(id=mid, form=form, language=lang, kind=kind)
        for mid, lang, definition in db.execute(
            "SELECT entity_id,language,definition FROM meanings"
        ):
            text = definition or ""
            meanings[mid] = dict(
                language=lang,
                contains_han=bool(HAN.search(text)),
                english_script_proxy=lang == "en"
                and not HAN.search(text)
                and len(WORD.findall(text)) >= 2,
                wording_sha256=sha256(text.encode()).hexdigest(),
            )
        for s, rel, t, aid, eid, corpus, entry in db.execute("""
            WITH supported AS (
                SELECT a.assertion_id, ae.evidence_id FROM relation_assertions a
                JOIN assertion_evidence ae USING(assertion_id) WHERE a.basis='book'
                UNION
                SELECT su.assertion_id, se.evidence_id FROM relation_assertion_supports su
                JOIN relation_assertion_support_evidence se USING(support_id)
                WHERE su.basis='book' AND su.status='accepted')
            SELECT DISTINCT a.source_entity_id,a.relation,a.target_entity_id,a.assertion_id,
                er.evidence_id,er.corpus_id,er.source_entry_id
            FROM supported JOIN relation_assertions a USING(assertion_id)
            JOIN evidence_records er USING(evidence_id)
            WHERE a.status='accepted' AND er.corpus_id<>'' AND er.source_entry_id<>''
                AND EXISTS(SELECT 1 FROM relation_assertion_slots sl WHERE sl.assertion_id=a.assertion_id)
            ORDER BY 1,2,3,4,5"""):
            if (s, rel, t) in all_links:
                supports[s, rel, t].append(
                    dict(assertion=aid, evidence=eid, book=corpus, entry=entry)
                )
    assert all(supports[a] for a in all_links)
    named_books = set(CATALOG.values())
    from_named_book = {
        e for e in all_links if any(s["book"] in named_books for s in supports[e])
    }
    records = defaultdict(list)
    with RECORDS.open() as stream:
        for line_no, line in enumerate(stream, 1):
            r = json.loads(line)
            head = (r.get("headword") or "").strip().lower()
            hits = words.intersection([head] + [a.strip() for a in head.split(",")])
            for head in hits:
                records[head].append(
                    dict(
                        line=line_no,
                        id=r["id"],
                        book=r["book"],
                        role=r["role"],
                        sources=[
                            {k: s.get(k) for k in ("book", "entry", "pages")}
                            for s in r["sources"]
                        ],
                    )
                )

    per_side = {}
    examples = {}
    principals = ("head", "base")
    for side in (*principals, "either"):
        used = defaultdict(set)

        def add(key, r, word, link=None, link2=None, record=None):
            used[key, "rows"].add(r["id"])
            used[key, "families"].add(r["group"])
            used[key, "spellings"].add(word)
            if link:
                used[key, "edges"].add(link)
                used[key, "paths"].add((link, link2))
            if record:
                used[key, "book_records"].add(record["id"])
            if side != "either" and key not in examples.setdefault(side, {}):
                ex = dict(
                    fit_id=r["id"],
                    fit_head=r["head"],
                    fit_base=r["base"],
                    fit_affix=r["affix"],
                    matched=word,
                )
                if link:
                    ex.update(
                        source_id=link[0],
                        predicate=link[1],
                        target_id=link[2],
                        first_book_witness=supports[link][0],
                    )
                    if link[2] in components:
                        ex["target_component"] = components[link[2]]
                if link2:
                    ex.update(second_edge=link2, second_book_witness=supports[link2][0])
                if record:
                    ex["book_record"] = record
                examples[side][key] = ex

        for r in rows:
            for w in dict.fromkeys(
                r[k] for k in (principals if side == "either" else (side,))
            ):
                for rec in records[w]:
                    add("book_index", r, w, record=rec)
                    add("book_index_" + rec["book"], r, w, record=rec)
                for sid in term_matches[w]:
                    add("english_term", r, w)
                    for link in outgoing[sid]:
                        _, rel, tid = link
                        add("outgoing", r, w, link)
                        add(
                            "project_book"
                            if link in from_named_book
                            else "other_lexical_source",
                            r,
                            w,
                            link,
                        )
                        if link in from_named_book:
                            add("project_book_" + rel, r, w, link)
                        add(rel, r, w, link)
                        if rel == "has-meaning":
                            add(
                                "direct_meaning_" + meanings[tid]["language"],
                                r,
                                w,
                                link,
                            )
                            if meanings[tid]["english_script_proxy"]:
                                add("direct_english_wording", r, w, link)
                        if rel != "has-component":
                            continue
                        add("component_" + components[tid]["kind"], r, w, link)
                        for link2 in outgoing[tid]:
                            if link2[1] == "has-meaning":
                                add("component_meaning", r, w, link, link2)
                                if link in from_named_book and link2 in from_named_book:
                                    add("both_edges_project_book", r, w, link, link2)
                                value = meanings[link2[2]]
                                if value["language"] == "en":
                                    add(
                                        "component_meaning_tagged_en", r, w, link, link2
                                    )
                                if value["contains_han"]:
                                    add("component_meaning_with_han", r, w, link, link2)
                                if value["english_script_proxy"]:
                                    add(
                                        "component_english_script_proxy",
                                        r,
                                        w,
                                        link,
                                        link2,
                                    )
        per_side[side] = {
            k: {measure: len(ids) for (kk, measure), ids in used.items() if kk == k}
            for k in sorted({key for key, _ in used})
        }

    matched = Counter()
    match_families = defaultdict(set)
    evidence = {}
    for r in rows:
        local = set()
        for sid in term_matches[r["head"]]:
            parts = [
                (a, components[a[2]]) for a in outgoing[sid] if a[1] == "has-component"
            ]

            def eligible(x, role):
                return x["language"] == "en" and x["kind"] in role

            bases = [
                (a, p)
                for a, p in parts
                if eligible(p, {"base", "free"}) and p["form"] == r["base"]
            ]
            affixes = [
                (a, p)
                for a, p in parts
                if eligible(p, {"suffix", "prefix"})
                and (
                    ("-" + p["form"].strip("-"))
                    if p["kind"] == "suffix"
                    else p["form"].strip("-") + "-"
                )
                == r["affix"]
            ]
            roots = [
                (a, p)
                for a, p in parts
                if eligible(p, {"root"}) and p["form"].strip("-") == r["base"]
            ]
            for key, witnesses in (
                ("typed_base", bases),
                ("typed_affix", affixes),
                ("same_surface_root", roots),
                ("both_at_one_entity", bases + affixes if bases and affixes else []),
                (
                    "exact_two_typed",
                    bases + affixes if bases and affixes and len(parts) == 2 else [],
                ),
            ):
                if witnesses:
                    local.add(key)
                    evidence.setdefault(
                        key,
                        dict(
                            fit_id=r["id"],
                            head=r["head"],
                            base=r["base"],
                            affix=r["affix"],
                            links=[
                                dict(edge=a, target=p, first_witness=supports[a][0])
                                for a, p in witnesses
                            ],
                        ),
                    )
        local.add(
            "affix_only"
            if "typed_affix" in local and "typed_base" not in local
            else "base_only"
            if "typed_base" in local and "typed_affix" not in local
            else "both_somewhere"
            if "typed_base" in local and "typed_affix" in local
            else "neither"
        )
        matched.update(local)
        for key in local:
            match_families[key].add(r["group"])
    OUT.mkdir(exist_ok=True, parents=True)
    write("examples.json", dict(by_field=examples, corroborating=evidence))
    write(
        "result.json",
        dict(
            admissible_fit_rows=len(rows),
            families=len({r["group"] for r in rows}),
            vocabulary=len(words),
            exact_spelling_no_casefold_for_graph=True,
            coverage=per_side,
            corroborated={
                k: dict(rows=matched[k], families=len(match_families[k]))
                for k in [
                    "typed_base",
                    "typed_affix",
                    "same_surface_root",
                    "both_at_one_entity",
                    "exact_two_typed",
                    "affix_only",
                    "base_only",
                    "both_somewhere",
                    "neither",
                ]
            },
            graph_sha256=data.sha(GRAPH),
            books_sha256=data.sha(RECORDS),
            fit_sha256=prep["files"]["fit.jsonl.gz"],
            data_sha256=data.PREPARATION_SHA256,
            examples_sha256=data.sha(OUT / "examples.json"),
            implementation_sha256=data.sha(Path(__file__)),
            protocol_sha256=data.sha(
                data.ROOT / "references/derivative_fit_book_overlap_protocol.md"
            ),
        ),
    )


if __name__ == "__main__":
    scan()
