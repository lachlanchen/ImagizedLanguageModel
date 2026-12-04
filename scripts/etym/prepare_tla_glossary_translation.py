"""Recover old TLA components and seal every further admissible, complete source."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

from scripts.etym import tla_glossary_translation_data as data
from scripts.etym import tla_translation_data as native
from scripts.etym import prepare_tla_translation as old
from scripts.etym.audit_tla_translation import native as independent_png

PRIOR = "2883f3371338c789ce30497181e3f1f7035085493c9ab197177e2de2acf9d109"
REGISTERED = "9929c3ed5c5c3cdf1e43c0ec74221ef4b00936bc82070b2ebd1f19e989c42148"


@dataclass
class Row:
    id: str
    corpus: str
    row: int
    index: int
    source_text: str
    target_text: str
    source: tuple | None
    target: tuple | None
    source_hash: str | None
    target_hash: str | None

    def entry(self):
        return {
            k: getattr(self, k)
            for k in ("id", "corpus", "row", "source_text", "target_text", "target")
        }


def try_encode(text, side, bank):
    try:
        seq = native.encode(text, side, bank)
    except ValueError:
        return None, None
    return seq, old.physical(seq)


def corpus():
    graph = old.Components()
    seen = {}
    rows = []
    inadmissible = set()
    palette = {}
    for i, (r, n) in enumerate(old.joined_inputs()):
        rid = r["id"]
        x, hx = try_encode(r["hieroglyphs"], "source", palette)
        y, hy = try_encode(r["translation_de"], "target", None)
        row = Row(
            rid, r["corpus"], n, i, r["hieroglyphs"], r["translation_de"], x, y, hx, hy
        )
        rows.append(row)
        for k, address in (
            ("block", (row.corpus, n // 8)),
            ("source", hx),
            ("target", hy),
        ):
            if address is not None:
                graph.join(rid, seen.setdefault((k, address), rid))
        if hx and (not hy or not any(c.isalpha() for c in row.target_text)):
            inadmissible.add(hx)
    return rows, graph, palette, inadmissible


def exclude(mates, inputs, targets):
    """A collision on even one attached target disqualifies the entire source."""
    flags = []
    for population in ("fit", "old"):
        if mates[0].source_hash in inputs[population]:
            flags.append(population + "_source")
        if any(r.target_hash in targets[population] for r in mates):
            flags.append(population + "_target")
    return tuple(flags)


def run():
    assert (
        native.file_hash(native.RECEIPT) == PRIOR
        and native.file_hash(data.PROTOCOL) == REGISTERED
    )
    info = json.loads(native.RECEIPT.read_bytes())
    for k, v in (
        (old.CORPUS, info["corpus_sha256"]),
        (old.BASE / "sources.json", info["source_manifest_sha256"]),
        (Path(native.__file__), info["api_sha256"]),
        (Path(old.__file__), info["code_sha256"]),
    ):
        assert native.file_hash(k) == v
    for name, path in native.FONTS.items():
        assert native.file_hash(path) == info["font_sha256"][name]
    for corpus_name, filename in old.CREDIT.items():
        assert (
            native.file_hash(old.original(filename)) == info["originals"][corpus_name]
        )
    rows, graph, bank, blocked = corpus()
    split_by_comp = {}
    grouped = defaultdict(list)
    past = {}
    for split in data.SPLITS:
        past[split] = list(native.inputs(split))
        for q in past[split]:
            assert q.component not in split_by_comp and graph.root(q.id) == q.component
            split_by_comp[q.component] = split
    assert len(split_by_comp) == 128
    fit = {r.id: r for r in native.train()}
    hx = defaultdict(set)
    hy = defaultdict(set)
    text_x = defaultdict(set)
    text_y = defaultdict(set)
    totals = Counter()
    fit_checked = set()
    by_id = {}
    for r in rows:
        c = graph.root(r.id)
        split = split_by_comp.get(c, "fit")
        totals[split + "_total_rows"] += 1
        if not r.source_hash or r.source_hash in blocked:
            totals[split + "_inadmissible_rows"] += 1
            continue
        assert r.target_hash
        totals[split + "_eligible_rows"] += 1
        by_id[r.id] = r
        if split != "fit":
            grouped[r.source_hash].append(r)
        else:
            f = fit[r.id]
            assert (f.component, f.source, f.target, f.target_text) == (
                c,
                r.source,
                r.target,
                r.target_text,
            )
            fit_checked.add(r.id)
            hx["fit"].add(r.source_hash)
            hy["fit"].add(r.target_hash)
            text_x["fit"].add(native.normalized(r.source_text, "source"))
            text_y["fit"].add(native.normalized(r.target_text, "target"))
    assert fit_checked == fit.keys() and len(fit) == info["train_rows"]
    for split in data.SPLITS:
        assert (
            totals[split + "_eligible_rows"]
            == info["panels"][split]["all_eligible_in_components"]
        )
        for q in past[split]:
            r = by_id[q.id]
            assert q.source == r.source and q.png == independent_png(r.source, bank)
            for m in grouped[r.source_hash]:
                hx["old"].add(m.source_hash)
                hy["old"].add(m.target_hash)
                text_x["old"].add(native.normalized(m.source_text, "source"))
                text_y["old"].add(native.normalized(m.target_text, "target"))
    data.PUBLIC.mkdir(exist_ok=True, parents=True)
    data.PRIVATE.mkdir(exist_ok=True, parents=True, mode=0o700)
    reports = {}
    with TemporaryDirectory(dir=data.PRIVATE) as bucket:
        stage = Path(bucket)
        output_names = []
        for split in data.SPLITS:
            # Verify the complete old alternative ledgers from the raw publisher links.
            reconstructed = stage / (split + ".old.gz")
            old.ledger(
                reconstructed,
                (
                    dict(
                        id=q.id,
                        entries=[m.entry() for m in grouped[by_id[q.id].source_hash]],
                    )
                    for q in past[split]
                ),
            )
            assert (
                native.file_hash(reconstructed)
                == info["files"][split + ".references.jsonl.gz"]
            )
            rosters, refs = [], []
            counts = Counter()
            exclusion_groups, exclusion_rows = Counter(), Counter()
            components, editions, sharing = Counter(), Counter(), Counter()
            with ZipFile(stage / (split + ".sources.zip"), "w") as archive:
                for key, mates in grouped.items():
                    rep = mates[0]
                    c = graph.root(rep.id)
                    if split_by_comp[c] != split:
                        continue
                    assert all(graph.root(r.id) == c for r in mates)
                    counts["distinct_eligible_sources"] += 1
                    flags = exclude(mates, hx, hy)
                    if flags:
                        reason = "+".join(flags)
                        exclusion_groups[reason] += 1
                        exclusion_rows[reason] += len(mates)
                        continue
                    xtext = {native.normalized(r.source_text, "source") for r in mates}
                    ytext = {native.normalized(r.target_text, "target") for r in mates}
                    for earlier in ("fit", "old"):
                        assert xtext.isdisjoint(text_x[earlier]) and ytext.isdisjoint(
                            text_y[earlier]
                        )
                    hx[split].add(key)
                    targets = {r.target_hash for r in mates}
                    hy[split].update(targets)
                    sharing.update(targets)
                    text_x[split].update(xtext)
                    text_y[split].update(ytext)
                    raw = native.pack(rep.source, bank)
                    assert independent_png(rep.source, bank) == raw
                    png_sha = native.H(raw)
                    member = png_sha + ".png"
                    archive.writestr(ZipInfo(member), raw)
                    src = dict(
                        id=rep.id,
                        source=rep.source,
                        row=rep.row,
                        corpus=rep.corpus,
                        component=c,
                        source_text=rep.source_text,
                        png_sha256=png_sha,
                        member=member,
                    )
                    rosters.append(src)
                    refs.append(dict(id=rep.id, entries=[r.entry() for r in mates]))
                    components[c] += 1
                    editions[rep.corpus] += 1
                    counts.update(
                        {
                            "source_pngs": 1,
                            "attached_rows": len(mates),
                            "alternatives_per_source_summed": len(targets),
                            "sources_with_multiple_alternatives": int(len(targets) > 1),
                            "representatives_in_previous_structural_dev": int(
                                rep.index % 5 == 3
                            ),
                            "attached_rows_in_previous_structural_dev": sum(
                                m.index % 5 == 3 for m in mates
                            ),
                        }
                    )
            assert len(components) <= 64 and len(rosters) == len(hx[split])
            counts["distinct_german_surfaces"] = len(sharing)
            counts["german_surfaces_shared_across_new_inputs"] = sum(
                n > 1 for n in sharing.values()
            )
            reports[split] = dict(
                counts=counts,
                previous_components_with_new_sources=len(components),
                previous_components_without_new_sources=64 - len(components),
                by_edition=editions,
                exclusions_distinct_sources=exclusion_groups,
                exclusions_rows=exclusion_rows,
                old_references_reconstructed_sha256=native.file_hash(reconstructed),
            )
            for suffix, data_rows in (("references", refs), ("sources", rosters)):
                old.ledger(stage / (split + "." + suffix + ".jsonl.gz"), data_rows)
            output_names.extend(
                split + "." + s
                for s in ("sources.zip", "sources.jsonl.gz", "references.jsonl.gz")
            )
        intersections = {}
        for a, b in (
            ("dev", "test"),
            ("dev", "old"),
            ("test", "old"),
            ("dev", "fit"),
            ("test", "fit"),
        ):
            intersections[a + "_" + b] = {
                k: len(t[a] & t[b])
                for k, t in (
                    ("source_ink", hx),
                    ("german_ink", hy),
                    ("source_normalized", text_x),
                    ("german_normalized", text_y),
                )
            }
            assert not any(intersections[a + "_" + b].values())
        pins = {n: native.file_hash(stage / n) for n in output_names}
        old.write(
            stage / "preparation.json",
            dict(
                prior_preparation_sha256=PRIOR,
                protocol_sha256=REGISTERED,
                api_sha256=native.file_hash(data.__file__),
                code_sha256=native.file_hash(__file__),
                codec_sha256=native.file_hash(native.__file__),
                independent_png_code_sha256=native.file_hash(
                    Path(old.__file__).with_name("audit_tla_translation.py")
                ),
                originals=info["originals"],
                original_manifest_sha256=info["source_manifest_sha256"],
                rows=totals,
                panels=reports,
                intersections=intersections,
                all_raw_rows_prior_structural_screen=len(rows),
                prior_translation_sources=128,
                prior_fit_rows_checked=len(fit),
                files=pins,
            ),
        )
        for n in [*output_names, "preparation.json"]:
            dest = (data.PRIVATE if ".references." in n else data.PUBLIC) / n
            if dest.exists():
                assert native.file_hash(dest) == native.file_hash(stage / n), n
            else:
                (stage / n).replace(dest)
    print(native.file_hash(data.RECEIPT), flush=True)


if __name__ == "__main__":
    run()
