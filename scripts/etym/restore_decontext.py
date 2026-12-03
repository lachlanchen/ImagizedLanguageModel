"""Rebuild exactly the six sealed banks using public locators and the mirrored raw objects alone."""

from pathlib import Path
from tempfile import TemporaryDirectory
import fcntl
import gzip
import json
import os

from scripts.etym import prepare_decontext as data


def restore(stage, receipt):
    blobs = data.acquire()
    data.require(blobs == receipt["raw_objects"], "Raw mirror receipt changed")
    result = {}
    for part in data.SPLITS:
        manifest = data.PUBLIC / f"{part}.manifest.jsonl.gz"
        data.require(
            data.sha(manifest) == receipt["files_sha256"][manifest.name],
            "Manifest binding",
        )
        sources = []
        references = []
        with (data.RAW / f"{part}.jsonl").open("rb") as raw, gzip.open(
            manifest
        ) as index:
            for loc in map(json.loads, index):
                votes = []
                source = None
                for origin in loc["raw"]:
                    raw.seek(origin["offset"])
                    b = raw.read(origin["length"])
                    data.require(
                        data.sha256(b).hexdigest() == origin["row_sha256"],
                        "Raw locator hash",
                    )
                    row = json.loads(b)
                    data.require(
                        origin["example_id"] == row["example_id"]
                        and origin["split"] == data.SPECS[part][0],
                        "Official source ID",
                    )
                    s = dict(
                        id=loc["id"],
                        article_url=row["article_url"],
                        title=row["page_title"],
                        sections=row["section_title"],
                        paragraph=row["paragraph_text"],
                        sentence=row["original_sentence"],
                        span=loc["span"],
                    )
                    a, z = s["span"]
                    data.require(
                        " ".join(s["paragraph"][a:z].split())
                        == " ".join(s["sentence"].split()),
                        "Marked sentence replay",
                    )
                    data.require(
                        data.h(s["sentence"]) == loc["sentence_sha256"]
                        and data.h(s["paragraph"]) == loc["paragraph_sha256"],
                        "Source spelling",
                    )
                    if source is None:
                        source = s
                    else:
                        data.require(
                            all(source[k] == s[k] for k in s if k != "article_url"),
                            "Merged different input",
                        )
                    votes.extend(row["annotations"])
                sources.append(source)
                references.append(
                    dict(
                        id=loc["id"],
                        annotations=votes,
                        targets=data.target_strings(votes),
                    )
                )
        for kind, items in (("sources", sources), ("references", references)):
            p = stage / f"{part}.{kind}.jsonl.gz"
            data.write_lines(p, items)
            data.require(
                data.sha(p) == receipt["files_sha256"][p.name], "Rebuilt bank differs"
            )
            result[p.name] = len(items)
    return result


def main():
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    data.WORK.mkdir(parents=True, exist_ok=True)
    with (data.WORK / "prepare.lock").open("a") as lock, TemporaryDirectory(
        dir=data.WORK
    ) as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stage = Path(tmp)
        result = restore(stage, data.read(data.PUBLIC / "preparation.json"))
        for name in result:
            path = data.WORK / name
            if path.exists():
                data.require(
                    data.sha(path) == data.sha(stage / name), "Installed bank changed"
                )
        for name in result:
            if not (data.WORK / name).exists():
                (stage / name).replace(data.WORK / name)
        print(result, flush=True)


if __name__ == "__main__":
    main()
