"""Evaluate complete replies on the pictured lexical development panels and exchanged source facts."""

from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import json
import re
import numpy as np
import torch
from ilm.visual_lm.dictionary_stream import strip
from ilm.visual_lm.lexical_clause import STOP, SUBJECT, VALUE, FIRST_LITERAL
from scripts.etym.dictionary_parts import sha
from scripts.etym.word_graph import PROMPTS, ROOT, WORK
from scripts.evaluate_lexical_request import predictors
from scripts.lexical_clause_data import EVIDENCE, MODELS, RUN, CLAUSES
from scripts.lexical_request_data import NAMES, PRIVATE, PUBLIC, card_rows
from scripts.train_dictionary_parts import write_json
from scripts.write_dictionary_stream import rendered
from scripts.write_lexical_clause import load, pack_page, read_page


@torch.inference_mode()
def measure():
    dest = EVIDENCE / "score.json"
    if dest.exists():
        raise FileExistsError(dest)
    torch.set_num_threads(2)
    RUN.mkdir(parents=True, exist_ok=True)
    with gzip.open(PRIVATE / "predictions.jsonl.gz", "rt") as f:
        cases = [
            r
            for line in f
            if (r := json.loads(line))["arm"] == "paired"
            and r["panel"] in ("direct", "scope")
        ]
    independent = ROOT / "references/evidence/word_graph_requests_v1"
    development = [
        r
        for r in json.loads((independent / "requests.json").read_text())["requests"]
        if r["split"] == "development"
    ]
    texts = sorted(
        {q for r in cases for q in r["ask"]} | {r["text"] for r in development}
    )
    idx = {q: i for i, q in enumerate(texts)}
    models = {
        arm: load(MODELS / (arm + ".safetensors")) for arm in ("localized", "unaided")
    }
    inks = [rendered(PROMPTS[k][0]) for k in NAMES]
    scores = {
        k: v
        for k, v in predictors(texts).items()
        if k in ("paired", "direct", "expanded")
    }
    plans = {}
    for arm, net in models.items():
        keys = torch.stack([net.read_images([image])[0] for image in inks])
        q = torch.stack([net.read_images([rendered(t)])[0] for t in texts])
        scores[arm] = (q @ keys.T).numpy()
        plans[arm] = {k: net.program(z) for k, z in zip(NAMES, keys)}
    cards = card_rows("development")
    cards.update(
        {
            ("fresh", k): v
            for k, v in json.loads((PRIVATE / "fresh-cards.json").read_text()).items()
        }
    )
    with np.load(WORK / "historic.npz") as archive:
        historic = dict(zip(archive["keys"], archive["ink"]))

    @lru_cache(maxsize=8192)
    def pixels(text):
        return historic[text][None] if text.startswith("@ink/") else rendered(text)

    atlas = []
    ids = {}

    def physical(cells):
        seq = []
        if cells.ndim != 3 or cells.shape[1:] != (32, 32):
            raise ValueError(f"Expected physical cells, got {cells.shape}")
        for cell in cells:
            b = cell.tobytes()
            if b not in ids:
                ids[b] = len(atlas)
                atlas.append(cell.copy())
            seq.append(ids[b])
        return tuple(seq)

    @lru_cache(None)
    def cells(text):
        return physical(pixels(text))

    # Independently render the reference prose. Never construct a prediction from that prose.
    refs = {
        k: [
            p if p in ("{H}", "{V}") else cells(p)
            for p in re.split(r"(\{[HV]\})", t)
            if p
        ]
        for k, t in CLAUSES.items()
    }

    def reference(k, h, v):
        return tuple(
            x for p in refs[k] for x in (h if p == "{H}" else v if p == "{V}" else p)
        )

    literal = {arm: physical(net.atlas.cpu().numpy()) for arm, net in models.items()}
    for arm in scores:
        if arm not in plans:
            plans[arm] = plans["localized"]
            literal[arm] = literal["localized"]

    def compose(arm, k, head, value):
        out = []
        actions = plans[arm][k]
        for a in actions:
            if a == STOP:
                break
            out.extend(
                head
                if a == SUBJECT
                else value
                if a == VALUE
                else (literal[arm][a - FIRST_LITERAL],)
            )
        return tuple(out), actions[-1] == STOP

    def top(arm, q, ks):
        return ks[np.argmax(scores[arm][idx[q], [NAMES.index(k) for k in ks]])]

    # Each fixed predicate below occurs in its corresponding reference sentence.
    witnesses = dict(
        ancestor="recorded",
        language="origin",
        root="recorded",
        root_gloss="means",
        oracle="寫法",
        bronze="寫作",
        seal="寫作",
        sense="entry",
        sound="記為",
    )

    def contains(seq, part):
        return any(
            seq[i : i + len(part)] == part for i in range(len(seq) - len(part) + 1)
        )

    bank = {}

    def store(seq):
        if seq not in bank:
            bank[seq] = len(bank)
        return bank[seq]

    sums = defaultdict(Counter)
    examples = {}
    with gzip.open(RUN / "trials.jsonl.gz", "wt") as out:
        for case in cases:
            src, h, ks, asks, rels = (
                case[k] for k in ("source", "word", "keys", "ask", "relations")
            )
            card = cards[src, h]
            head = cells(h)
            donor = case["donor"]
            change = (
                None
                if donor is None
                else dict(card, **{k: cards[src, donor][k] for k in rels})
            )
            printed = (
                [head]
                + [cells(PROMPTS[k][0]) for k in ks]
                + [cells(v) for v in card.values()]
            )
            absent = {
                r: cells(witnesses[r])
                for r in rels
                if r in witnesses
                and not any(contains(row, cells(witnesses[r])) for row in printed)
            }
            for arm in scores:
                choices = [top(arm, t, ks) for t in asks]
                count = Counter(
                    n=1,
                    stops=0,
                    selected=sum(k == j for k, j in zip(choices, rels)),
                    swappable=int(change is not None),
                )
                snapshots = []
                for version, entry in enumerate((card, change)):
                    if entry is None:
                        continue
                    hits = []
                    record = []
                    for k, r in zip(choices, rels):
                        result, stopped = compose(arm, k, head, cells(entry[k]))
                        wanted = reference(r, head, cells(entry[r]))
                        good = result == wanted and stopped
                        hits.append(good)
                        record.append([store(result), store(wanted), stopped])
                        if not version:
                            if r in absent:
                                count["absent_predicate_opportunities"] += 1
                                count["complete_with_absent_predicate"] += int(
                                    good and contains(result, absent[r])
                                )
                            act = plans[arm][k]
                            given = tuple(
                                literal[arm][a - FIRST_LITERAL]
                                for a in act
                                if a >= FIRST_LITERAL
                            )
                            gold = tuple(
                                x for p in refs[r] if isinstance(p, tuple) for x in p
                            )
                            count.update(
                                stops=int(stopped),
                                correct=int(good),
                                literal=int(given == gold),
                                copies_subject=int(SUBJECT in act),
                                copies_target_value=int(
                                    VALUE in act and cells(entry[k]) == cells(entry[r])
                                ),
                            )
                    snapshots.append(record)
                    if version == 0:
                        count["both"] = int(all(hits))
                    else:
                        count["both_pages"] = int(all(hits) and count["both"])
                for suffix in ("all", src):
                    sums[case["panel"] + "/" + arm + "/" + suffix].update(count)
                out.write(
                    json.dumps(
                        [
                            src,
                            h,
                            case["panel"],
                            rels,
                            case["form"],
                            arm,
                            choices,
                            donor,
                            snapshots,
                        ],
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                if arm == "localized":
                    # First successes and failures in the committed order; public examples use open English entries.
                    role = (
                        ("fresh-" + case["panel"] + "-" + str(count["both"]))
                        if src == "fresh"
                        else None
                    )
                    if (
                        src == "hanziyuan"
                        and rels == ["oracle", "bronze"]
                        and case["panel"] == "scope"
                    ):
                        role = "historical-scope-" + str(count["both"])
                    if role and role not in examples:
                        folder = MODELS / "examples" / role
                        folder.mkdir(exist_ok=True, parents=True)
                        pack_page(
                            pixels(h),
                            [pixels(PROMPTS[j][0]) for j in ks],
                            [pixels(card[j]) for j in ks],
                        ).save(folder / "page.png")
                        ph, pk, pv = read_page(folder / "page.png")
                        for j, t in enumerate(asks):
                            q = pixels(t)
                            y, row, acts = models[arm].answer(ph, q, pk, pv)
                            assert (store(physical(y)), ks[row], acts[-1] == STOP) == (
                                snapshots[0][j][0],
                                choices[j],
                                snapshots[0][j][2],
                            )
                            strip(q).save(folder / f"q{j}.png")
                            strip(y).save(folder / f"actual{j}.png")
                            strip(
                                np.stack(
                                    [
                                        atlas[z]
                                        for z in reference(
                                            rels[j], head, cells(card[rels[j]])
                                        )
                                    ]
                                )
                            ).save(folder / f"reference{j}.png")
                        examples[role] = dict(
                            head=h,
                            asks=asks,
                            keys=ks,
                            values=[card[k] for k in ks],
                            chosen=choices,
                            target=rels,
                        )
    np.savez_compressed(RUN / "physical_cells.npz", ink=np.stack(atlas))
    with gzip.open(RUN / "emissions.jsonl.gz", "wt") as fp:
        for seq in bank:
            fp.write(json.dumps(seq) + "\n")

    scope = json.loads((PUBLIC / "scope_frames.json").read_text())["rows"]
    margins = {}
    for arm in scores:
        ok = 0
        for group in scope:
            a, b = group["relations"]
            for pair in group["pairs"]:
                i, j = NAMES.index(a), NAMES.index(b)
                s, t = scores[arm][idx[pair["a"]]], scores[arm][idx[pair["b"]]]
                ok += int(s[i] > s[j] and t[j] > t[i])
        margins[arm] = ok
    second = {}
    for arm in scores:
        summary = Counter()
        sets = defaultdict(list)
        for r in development:
            if r["part"] == "held":
                summary["single"] += int(top(arm, r["text"], NAMES) == r["relation"])
            elif r["part"] == "matched":
                sets[r["set"]].append(r)
        for group in sets.values():
            allowed = sorted({r["relation"] for r in group})
            summary[group[0]["tier"]] += int(
                all(top(arm, r["text"], allowed) == r["relation"] for r in group)
            )
        second[arm] = dict(summary)

    def score(panel, arm):
        return sums[f"{panel}/{arm}/all"]["both_pages"]

    passed = (
        score("scope", "localized")
        > max(score("scope", a) for a in scores if a != "localized")
        and margins["localized"] > 5
        and sums["direct/localized/all"]["both"]
        >= 0.9 * sums["direct/unaided/all"]["both"]
    )
    write_json(
        dest,
        dict(
            counts=dict(sums),
            distinct_reciprocal_scope=margins,
            claude_development=second,
            test_scored=False,
            passed=passed,
            example_cases=examples,
            source=sha(PRIVATE / "predictions.jsonl.gz"),
            distinct_emissions_and_references=len(bank),
            physical_cells=len(atlas),
            components=plans,
            archive={
                s: sha(RUN / s)
                for s in ("physical_cells.npz", "trials.jsonl.gz", "emissions.jsonl.gz")
            },
        ),
    )
    for k, v in sums.items():
        if k.endswith("/all"):
            print(k, v)
    print("reciprocal", margins, "second", second, "passed", passed)


if __name__ == "__main__":
    measure()
