"""Measure leave-spelling-out support in the original inner-FIT annotations only."""

from collections import Counter, defaultdict
import json
from pathlib import Path

from ilm.tla_contextual_reader import FIELDS, file_sha, form_key
from scripts.etym import tla_word_reading_data as data

ROOT = data.ROOT
OUTPUT = ROOT / "references/evidence/tla_open_spelling/qualification.json"
PROTOCOL = ROOT / "references/tla_open_spelling_protocol.md"
PROTOCOL_SHA = "82546e35f1513b232cba82c1ac6d40d296c077849d2e6adf3a3978890b62e7db"
DATA_SHA = "9466bbdb227b04f5994ee58ad0483ec57300a173a04bdb953e3d880e5942e7e6"


def runs(keys, width):
    return (
        {keys[i : i + width] for i in range(len(keys) - width + 1)} if width else {()}
    )


def support(groups, keys):
    result = {}
    for width in range(4):
        names = ("different_form", "different_form_and_component")
        covered = {k: Counter() for k in names}
        forms = {k: set() for k in names}
        for label, occ in groups.items():
            pair_views = {}
            by_view = defaultdict(Counter)
            per_component = Counter()
            total_pairs = Counter()
            for f, c in occ:
                if f not in pair_views:
                    pair_views[f] = runs(keys[f], width)
                for view in pair_views[f]:
                    by_view[view][f] += 1
                    per_component[view, c] += 1
                    total_pairs[view] += 1
            for (f, c), multiplicity in occ.items():
                for name, present in zip(
                    names,
                    (
                        any(len(by_view[v]) > 1 for v in pair_views[f]),
                        any(
                            total_pairs[v] - by_view[v][f] - per_component[v, c] + 1 > 0
                            for v in pair_views[f]
                        ),
                    ),
                ):
                    if present:
                        covered[name][label] += multiplicity
                        forms[name].add(f)
        result[str(width)] = {
            name: dict(
                occurrences=sum(counts.values()),
                labels=len(counts),
                focal_forms=len(forms[name]),
            )
            for name, counts in covered.items()
        }
    return result


def qualify():
    if file_sha(PROTOCOL) != PROTOCOL_SHA or file_sha(data.RECEIPT) != DATA_SHA:
        raise ValueError("Qualification registration or original FIT source changed")
    fit = data.checked("fit.jsonl.gz")
    keys = {}
    labels = {"lemma": defaultdict(Counter), "analysis": defaultdict(Counter)}
    components = set()
    lines = occurrences = 0
    for row in data.records(fit):
        lines += 1
        comp = row["component"]
        components.add(comp)
        for word, a in zip(row["words"], row["labels"], strict=True):
            f = word["form_sha256"]
            value = tuple(row["source"][word["word"]])
            if (
                not value
                or form_key(value) != f
                or a["id"] != word["id"]
                or keys.setdefault(f, value) != value
            ):
                raise ValueError("Invalid physical FIT occurrence")
            labels["lemma"][a["lemma_id"]][f, comp] += 1
            labels["analysis"][tuple(a[k] for k in FIELDS)][f, comp] += 1
            occurrences += 1
    if (lines, occurrences, len(components)) != (12549, 64522, 63):
        raise ValueError("FIT census differs")
    views = {name: support(groups, keys) for name, groups in labels.items()}
    passed = all(
        t["1"]["different_form"]["occurrences"] >= 1000
        and t["1"]["different_form"]["labels"] >= 100
        for t in views.values()
    )
    return dict(
        protocol_sha256=PROTOCOL_SHA,
        data_sha256=DATA_SHA,
        fit_sha256=file_sha(fit),
        auditor_sha256=file_sha(Path(__file__)),
        fit_lines=lines,
        word_occurrences=occurrences,
        forms=len(keys),
        components=len(components),
        lemmas=len(labels["lemma"]),
        analyses=len(labels["analysis"]),
        support=views,
        qualified=passed,
    )


if __name__ == "__main__":
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    result = qualify()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(file_sha(OUTPUT), result["qualified"])
