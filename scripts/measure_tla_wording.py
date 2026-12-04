"""Compare frozen TLA answers to every authentic German alternative at glyph and character level."""

import argparse
from collections import Counter
import gzip
import json
from zipfile import ZipFile

from scripts import assess_visual_usage as a
from scripts.etym import tla_translation_data as data
from scripts.reserve_tla_translation import PUB, SPLITS, checked
from scripts.score_tla_translation import ARMS, NATIVE, gzip_jsonl


def chrf2(candidate, reference):
    """Drop whitespace before this function; average clipped precisions/recalls before F2."""
    m = min(6, len(candidate), len(reference))
    if m == 0:
        return 0.0
    p = 0.0
    recall = 0.0
    for n in range(1, m + 1):
        left = Counter(zip(*(candidate[i:] for i in range(n))))
        right = Counter(zip(*(reference[i:] for i in range(n))))
        overlap = (left & right).total()
        p += overlap / (len(candidate) + 1 - n)
        recall += overlap / (len(reference) + 1 - n)
    p /= m
    recall /= m
    return 5 * p * recall / (4 * p + recall) if p and recall else 0.0


def match_span(span, target):
    if not span:
        return None
    return any(
        target[j : j + len(span)] == span for j in range(len(target) - len(span) + 1)
    )


def edit_words(c, images, references):
    v = c["arms"]["learned"]
    if not v["changed"]:
        return None
    before = data.read(images.read(v["base_png"] + ".png"))
    after = data.read(images.read(v["png"] + ".png"))
    i, j = v["trace"]["target_old"]
    start, end = v["trace"]["target_new"]
    old, new = before[i:j], after[start:end]
    a.require(
        start == i and after == before[:i] + new + before[j:],
        "Physical edit differs from trace",
    )
    rows = []
    for target in references:
        common_before = (Counter(before) & Counter(target)).total()
        common_after = (Counter(after) & Counter(target)).total()
        rows.append(
            dict(
                removed_span_in_target=match_span(old, target),
                inserted_span_in_target=match_span(new, target),
                removed_word_matches=(Counter(old) & Counter(target)).total(),
                inserted_word_matches=(Counter(new) & Counter(target)).total(),
                clipped_word_match_change=common_after - common_before,
            )
        )
    return dict(removed=old, inserted=new, word_start=i, alternatives=rows)


def measure():
    exact = a.read(PUB / "exact.json")
    reports = {}
    native_rows = []
    panel_rows = []
    edits = []
    for split, prefix in SPLITS.items():
        ledger = list(
            map(
                json.loads,
                gzip.decompress(
                    checked(PUB / (split + ".exact.jsonl.gz"), exact["ledgers"][split])
                ).splitlines(),
            )
        )
        emitted = a.read(NATIVE / (prefix + "emissions.json"))["cases"]
        with ZipFile(NATIVE / (prefix + "pixels.zip")) as z:
            for r, c in zip(ledger, emitted, strict=True):
                a.require(r["id"] == c["id"], "Source order changed")
                texts = [e["text"] for e in r["references"]]
                keys = [data.render_known(t) for t in texts]
                glyphs = [tuple(k for w in seq for k in w) for seq in keys]
                native = {}
                for arm in ARMS:
                    seq = data.read(z.read(r["arms"][arm]["png"] + ".png"))
                    letters = tuple(k for w in seq for k in w)
                    values = [chrf2(letters, ref) for ref in glyphs]
                    native[arm] = dict(
                        score=max(values),
                        all_scores=values,
                        exact=r["arms"][arm]["exact"],
                    )
                native_rows.append(dict(split=split, id=r["id"], arms=native))
                if r["primary_sample"]:
                    text_values = {}
                    for arm, v in r["arms"].items():
                        letters = "".join(v["text"].split())
                        values = [chrf2(letters, "".join(ref.split())) for ref in texts]
                        text_values[arm] = dict(score=max(values), all_scores=values)
                    panel_rows.append(dict(split=split, id=r["id"], arms=text_values))
                record = edit_words(c, z, keys)
                if record is not None:
                    edits.append(
                        dict(
                            split=split,
                            id=r["id"],
                            base=c["arms"]["learned"]["base_png"],
                            png=c["arms"]["learned"]["png"],
                            **record,
                        )
                    )
        per = {}
        for group, name in ((native_rows, "native"), (panel_rows, "unicode_panel")):
            sub = [v for v in group if v["split"] == split]
            per[name] = dict(
                n=len(sub),
                mean={
                    arm: sum(v["arms"][arm]["score"] for v in sub) / len(sub)
                    for arm in sub[0]["arms"]
                },
            )
        per["changed"] = sum(e["split"] == split for e in edits)
        reports[split] = per
    paths = {}
    for name, data_rows in (
        ("native_chrf2", native_rows),
        ("panel_chrf2", panel_rows),
        ("edit_words", edits),
    ):
        path = PUB / (name + ".jsonl.gz")
        a.save(path, gzip_jsonl(data_rows))
        paths[path.name] = a.hashfile(path)
    a.save(
        PUB / "wording.json",
        a.encode(
            dict(
                primary_exact_sha256=a.hashfile(PUB / "exact.json"),
                means=reports,
                files=paths,
                code_sha256=a.hashfile(__file__),
            )
        ),
    )
    print(json.dumps(reports))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    measure()
