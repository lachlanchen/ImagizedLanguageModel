"""Recount the specimen denominator from the primary source and reference PNGs."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

if __name__ == "__main__":
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

from hashlib import sha256

from scripts.audit_visual_splice_support import paths
from scripts.etym.audit_discourse_coverage import read, require, save, sha
from scripts.etym.prepare_clause_splice import originals
from scripts.eval_visual_splice_specimens import FIT_HASH, OUT, PRIMARY, ROOT
from scripts.evaluate_visual_clause_split import groups_from_png
from scripts.natural_reason_data import word


def run():
    receipt = read(OUT / "result.json")
    require(sha(PRIMARY / "fit.json") == FIT_HASH, "Fit receipt changed")
    fit = read(PRIMARY / "fit.json")
    archive, emissions = PRIMARY / "answers.zip", PRIMARY / "emissions.json"
    for f in (archive, emissions):
        require(sha(f) == fit["files"][f.name], f"Changed primary {f.name}")
    classified = {r["id"]: r for r in receipt["exclusions"] + receipt["cases"]}
    examined, reachable, openings, eligible = 0, 0, [], []
    period = word(".")
    with TemporaryDirectory(dir=OUT) as tmp, ZipFile(archive) as z:
        stage = Path(tmp) / "png_recount"
        stage.mkdir()
        for row, (sid, text, _) in zip(read(emissions), originals("test"), strict=True):
            require(row["id"] == sid and sid in classified, "Wrong held source")
            source = z.read(row["source"] + ".png")
            target = z.read(row["reference_image"] + ".png")
            require(sha256(source).hexdigest() == row["source"] and
                    sha256(target).hexdigest() == row["reference_image"], "Archived PNG changed")
            (words,) = map(tuple, groups_from_png(source))
            targets = tuple(map(tuple, groups_from_png(target)))
            plan = min(paths(words, targets, period), key=lambda p: (p[3] - p[2], p[2]), default=None)
            expected = classified[sid]
            require((list(plan) if plan else None) == expected["reference_plan"], "Plan recount differs")
            examined += 1
            if not plan:
                continue
            reachable += 1
            _, _, start, end = plan
            if start == end:
                continue
            candidates, selected = [], None
            for j in range(start, end):
                w = words[j]
                spelling = text.split()[j]
                require(word(spelling) == w, "Printed word differs from release spelling")
                counts = [words.count(w), *(group.count(w) for group in targets)]
                size = len(w) // 1024
                if selected is None and size >= 3 and counts == [1, 1, 1]:
                    selected = j
                candidates.append(dict(position=j, word=spelling, cells=size, counts=counts,
                                       bitmap_sha256=sha256(w).hexdigest()))
            require(selected == expected.get("position"), "Specimen position recount differs")
            if selected is not None:
                eligible.append(sid)
            if not openings:
                (stage / "first_opening_source.png").write_bytes(source)
                (stage / "first_opening_reference.png").write_bytes(target)
            openings.append(dict(id=sid, plan=plan, source=row["source"], reference=row["reference_image"],
                                 candidates=candidates, selected_position=selected))
        require(examined == len(classified) == 256 and eligible == [c["id"] for c in receipt["cases"]],
                "Selected roster differs")
        audit = dict(examined=examined, reachable=reachable, nonempty_openings=len(openings), eligible=eligible,
                     counts_order=["source", "reference_first", "reference_second"], openings=openings,
                     evaluation_receipt_sha256=sha(OUT / "result.json"), answers_zip_sha256=sha(archive),
                     cpu_affinity=sorted(os.sched_getaffinity(0)), code_sha256={
                         p: sha(ROOT / p) for p in ("scripts/audit_visual_splice_specimen_eligibility.py",
                                                    "scripts/audit_visual_splice_support.py",
                                                    "scripts/evaluate_visual_clause_split.py")})
        save(stage / "audit.json", audit)
        stage.rename(OUT / stage.name)
    print([(r["id"], r["candidates"]) for r in openings])


if __name__ == "__main__":
    run()
