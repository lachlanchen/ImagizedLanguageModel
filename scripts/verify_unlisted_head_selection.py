"""Independently derive the unlisted-head sample from the original formation graph."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re
from zipfile import ZipFile

from ilm import derivative_ink as ink
from scripts.assess_visual_usage import encode, read, require, save
from scripts.audit_derivative_head_exposure import glyph
from scripts.etym import affix_definition_data as data
from scripts.reserve_visual_derivative_assessment import compact, file_sha, sha
from scripts.score_derivative_heads import WORDNET, first_senses

PROTOCOL = Path("references/unlisted_head_cohort_protocol.md")
CENSUS = Path("references/evidence/derivative_novel_gloss/local.json")
SOURCE = Path("references/evidence/unlisted_head_cohort")
OUT = Path("references/evidence/unlisted_head_assessment")
MORPH = Path("datasets/ilm_etym/en/words.jsonl.gz")


def rank(*parts):
    return sha(compact(parts))


def formations():
    links = set()
    graph = defaultdict(set)
    with gzip.open(MORPH, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            terms = row.get("morphemes", [])
            kinds = [t["kind"] for t in terms]
            if kinds == ["prefix", "base"]:
                affix, base = terms[0]["form"], terms[1]["form"]
                mark = re.fullmatch("([a-z]+)-?", affix)
                affix = mark[1] + "-" if mark else None
            elif kinds == ["base", "suffix"]:
                base, affix = terms[0]["form"], terms[1]["form"]
                mark = re.fullmatch("-?([a-z]+)", affix)
                affix = "-" + mark[1] if mark else None
            else:
                continue
            head = row["word"]
            if (
                not affix
                or head == base
                or not all(re.fullmatch("[a-z]+", s) for s in (head, base))
            ):
                continue
            links.add((head, base, affix))
            graph[head].add(base)
            graph[base].add(head)
    membership = {}
    while graph:
        seed = next(iter(graph))
        todo = [seed]
        members = {seed}
        while todo:
            name = todo.pop()
            new = graph.pop(name) - members
            members.update(new)
            todo.extend(new)
        gid = rank("affix-definition-family-v1", min(members))
        membership.update(dict.fromkeys(members, gid))
    return links, membership


def derive():
    census = read(CENSUS)
    require(
        file_sha(CENSUS)
        == "ee9fe7fc7196e148006cf9f58f3d367feb0bc5904ff597961abea7b2fc0fca6b",
        "Wrong original census",
    )
    for name, digest in census["bindings"].items():
        require(file_sha(Path(name)) == digest, "Source changed: " + name)
    triples, groups = formations()
    old = read(Path("artifacts/word_graph_v1/corpus.json"))["triples"]
    previous = {
        r[k] for r in old for k in ("head", "target") if not r[k].startswith("@ink/")
    }
    prior_cells = {tuple(map(glyph, spelling)) for spelling in previous}
    excluded = {
        g
        for w, g in groups.items()
        if w in previous or tuple(map(glyph, w)) in prior_cells
    }
    total = 0
    for split in ("fit", "dev", "test"):
        for r in data.train() if split == "fit" else data.inputs(split):
            require(
                groups[r["head"]] == groups[r["base"]] == r["group"],
                "Prior derivative component mismatch",
            )
            excluded.add(r["group"])
            total += 1
    require(total == 9264, "Wrong size for prior cohort")
    indexed = set()
    with ZipFile(WORDNET) as z:
        for pos in ("noun", "verb", "adj", "adv"):
            with z.open("wordnet/index." + pos) as f:
                indexed.update(
                    line.split(None, 1)[0].decode("ascii")
                    for line in f
                    if not line.startswith(b" ")
                )
    clean = [
        t
        for t in triples
        if groups[t[0]] not in excluded and t[0] not in indexed and t[1] in indexed
    ]
    base_info = first_senses({base for _, base, _ in clean})
    eligible = defaultdict(list)
    for t in clean:
        text = base_info[t[1]]["text"]
        if text and all(32 <= ord(ch) <= 126 for ch in text):
            eligible[groups[t[0]]].append(t)
    counts = dict(
        triples=sum(map(len, eligible.values())),
        heads=len({t[0] for ts in eligible.values() for t in ts}),
        components=len(eligible),
    )
    require(
        counts == dict(triples=51291, heads=51272, components=17426),
        "Failed original census",
    )
    pilot = groups["termagantly"]
    omit = eligible.pop(pilot)
    selected = []
    for i, g in enumerate(
        sorted(eligible, key=lambda v: (rank("unlisted-head-family-v1", v), v))[:48]
    ):
        t = min(eligible[g], key=lambda t: (rank("unlisted-head-row-v1", g, *t), t))
        selected.append(
            (
                dict(
                    id=rank("affix-definition-row-v1", *t),
                    group=g,
                    split=("dev", "test")[i % 2],
                    rank=i,
                    ordinal=i // 2,
                    group_rank_sha256=rank("unlisted-head-family-v1", g),
                    row_rank_sha256=rank("unlisted-head-row-v1", g, *t),
                ),
                t[0],
            )
        )
    return counts, pilot, omit, selected


def verify(pin):
    counts, pilot, omit, derived = derive()
    require(file_sha(SOURCE / "reservation.json") == pin, "Wrong external source seal")
    source = read(SOURCE / "reservation.json")
    require(
        source["protocol_sha256"] == file_sha(PROTOCOL)
        and source["census_sha256"] == file_sha(CENSUS)
        and source["pilot_component"] == pilot
        and source["pilot_triples_excluded"] == len(omit)
        and source["eligible_components_after_pilot"] == counts["components"] - 1
        and file_sha(SOURCE / "sources.zip") == source["pixels_sha256"],
        "Source pedigree differs",
    )
    public = []
    with ZipFile(SOURCE / "sources.zip") as images:
        require(len(images.namelist()) == len(derived) == 48, "Invalid head archive")
        for expected, (actual, head) in zip(source["cases"], derived, strict=True):
            img = ink.answer(head)
            digest = sha(img)
            actual.update(source=digest, member=digest + ".png")
            require(
                expected == actual
                and img == images.read(actual["member"])
                and ink.read_answer(img) == head,
                "Selection or original head bits differ",
            )
            public.append(actual)
    out = dict(
        reservation_sha256=pin,
        source_archive_sha256=source["pixels_sha256"],
        protocol_sha256=file_sha(PROTOCOL),
        census_sha256=file_sha(CENSUS),
        counts_before_pilot=counts,
        pilot_component=pilot,
        pilot_triples=len(omit),
        available_groups=counts["components"] - 1,
        dev=24,
        test=24,
        unique_heads=len({r["source"] for r in public}),
        ordered_cases=public,
        script_sha256=file_sha(Path(__file__)),
    )
    save(OUT / "selection.json", encode(out))
    print(file_sha(OUT / "selection.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reservation_sha256")
    verify(parser.parse_args().reservation_sha256)
