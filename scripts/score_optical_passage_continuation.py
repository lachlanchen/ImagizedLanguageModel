"""Compare frozen readers on the original answer spans and time the PNG interface."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from scripts.answer_optical_passage_qa import RELEASE, answer, load, read_image, sha, write_strip
from scripts.continue_optical_passage import MODEL, OUT, SEED
from scripts.evaluate_optical_passage_qa import metrics, save_page
from scripts.train_optical_passage_qa import Face, FACES, PUB, corpus


def load_records(folder):
    return json.loads(gzip.decompress((folder / "decisions.json.gz").read_bytes()))


def timing(rows, pages):
    models = {"original": load(), "continued": load(folder=MODEL)}
    face = Face(FACES[0])
    observations = []
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        paths = (folder/"page.png", folder/"question.png", folder/"answer.png")
        for i, (old, new) in enumerate(rows[:32]):
            save_page(pages[old["page"]], paths[0], face)
            save_page(old["question"], paths[1], face)
            item = {"id": old["id"], "times": defaultdict(list), "matched": {}}
            for rep in range(-1 if i == 0 else 0, 3):
                order = ("original", "continued") if (i+rep)%2 == 0 else ("continued", "original")
                for name in order:
                    start = perf_counter()
                    cells, bounds = answer(*models[name], read_image(paths[0],None), read_image(paths[1],None))
                    write_strip(cells, paths[2])
                    elapsed = perf_counter() - start
                    if rep >= 0:
                        item["times"][name].append(elapsed)
                    expected = old if name == "original" else new
                    item["matched"][name] = list(bounds) == expected["bounds"]
            observations.append(item)
    return observations


def main():
    torch.set_num_threads(1)
    data = corpus()
    baseline = {r["id"]:r for r in load_records(PUB)}
    continued = load_records(OUT)
    pairs = [(baseline[r["id"]],r) for r in continued]
    for old,new in pairs:
        assert all(old[k]==new[k] for k in ("page","question","title","answers","group"))
        for row in (old,new):
            text = data["pages"][row["page"]][slice(*row["bounds"])]
            assert text == row["prediction"] and metrics(text,row["answers"]) == (row["exact"],row["f1"])
    excluded = set()
    for name in ("visual_page_reuse/questions.json","visual_reader_fallback/answers.json"):
        excluded.update(r["page"] for r in json.loads((PUB.parent/name).read_text()))
    dev = [(a,b) for a,b in pairs if a["group"]=="dev"]
    primary = [(a,b) for a,b in dev if a["page"] not in excluded]
    result = {}
    for name,rows in (("primary",primary),("dev",dev),("reserved",[(a,b) for a,b in pairs if a["group"]=="reserved"])):
        by_article = defaultdict(list)
        for a,b in rows:
            by_article[a["title"]].append((1,int(b["exact"])-int(a["exact"]),b["f1"]-a["f1"]))
        stats = np.array([np.sum(v,axis=0) for v in by_article.values()])
        draw = np.random.default_rng(SEED).integers(len(stats),size=(10000,len(stats)))
        n,exact,f1 = stats[draw].sum(axis=1).T
        result[name] = dict(questions=len(rows),articles=len(stats),
                            exact=[sum(r[i]["exact"] for r in rows) for i in (0,1)],
                            f1=[np.mean([r[i]["f1"] for r in rows]) for i in (0,1)],
                            exact_ci=np.quantile(exact/n,[.025,.975]).tolist(),
                            f1_ci=np.quantile(f1/n,[.025,.975]).tolist())
    result["qualified"] = min(result["primary"][k][0] for k in ("exact_ci","f1_ci")) > 0
    times = timing(primary,data["pages"])
    (OUT/"cpu.json").write_text(json.dumps(times,indent=2)+"\n")
    result["cpu_median_ms"] = {m:1000*float(np.median([np.median(t["times"][m]) for t in times]))
                               for m in ("original","continued")}
    result["cpu_reproduced"] = {m:sum(t["matched"][m] for t in times) for m in ("original","continued")}
    for name,sign in (("first_gain",1),("first_loss",-1)):
        for a,b in primary:
            if int(b["exact"])-int(a["exact"])==sign:
                result[name] = dict(id=a["id"],question=a["question"],old=a["prediction"],new=b["prediction"],references=b["answers"])
                break
    result["decisions_sha256"] = sha(OUT/"decisions.json.gz")
    (OUT/"result.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
