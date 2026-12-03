"""Read only the frozen history-scope evidence. No reader, normalizer or writer is loaded."""

from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "references/evidence/history_scope_transfer"
REG = ROOT / "references/history_scope_failure_protocol.md"
DEST = ROOT / "references/evidence/history_scope_failure/decomposition.json"
PAGES = ("yan", "yuan", "missing_seal")
ARMS = ("normalized_fragments", "normalized_shared")
ALL = ("fragments", "normalized_fragments", "shared", "normalized_shared")
TYPES = ("full", "list", "reverse", "oracle", "bronze", "seal")
FACES = {"en": ("native", "serif", "mono"), "zh": ("native", "ukai", "uming")}
STAGES = ("success", "common_cue_different_targets", "wrong_cue_on_failed_request", "intended_cue_physical")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def physical_key_map():
    # Match shape and actual grayscale bytes; different PNG encodings can be equal.
    keys = {None: None}
    by_pixels = {}
    with ZipFile(DATA / "images.zip") as archive:
        for name in archive.namelist():
            blob = archive.read(name)
            require(name == sha256(blob).hexdigest() + ".png" and name not in keys, "invalid PNG identity")
            with Image.open(BytesIO(blob)) as im:
                require(im.mode == "L", "unexpected image mode")
                keys[name] = by_pixels.setdefault((im.size, im.tobytes()), name)
    return keys


def load_panel():
    require(sha256(REG.read_bytes()).hexdigest() == "66f1fddd861082136d8086a50cfffda265ae2dfbae4538b40334e37c1fadcfa9",
            "registered analysis differs from bd609f07")
    reg = REG.read_text()
    hashes = {}
    for name in ("predictions.json", "scores.json", "result.json", "bindings.json", "images.zip"):
        hashes[name] = sha256((DATA / name).read_bytes()).hexdigest()
        require(f"| {name} | {hashes[name]} |" in reg, f"binding differs for {name}")
    pred, scores, official = (json.loads((DATA / name).read_bytes())
                              for name in ("predictions.json", "scores.json", "result.json"))
    keys = physical_key_map()
    require(official["images_sha256"] == hashes["images.zip"] and
            official["prediction_sha256"] == hashes["predictions.json"] and
            official["unique_images"] == len(keys)-1, "original binding differs")
    by_row = {(s["index"], s["face"], s["page"]): s for s in scores}
    require(len(by_row) == len(scores), "duplicate score row")
    meta = {}
    grouped = defaultdict(list)
    response = {}
    scope_targets = {}
    excluded = []
    for entry in pred:
        i, face, lang, pair = (entry[k] for k in ("index", "face", "lang", "pair"))
        require(meta.setdefault(i, (lang, pair)) == (lang, pair), "inconsistent roster index")
        group = grouped[lang, pair, face]
        if "missing" in entry:
            excluded.append(entry)
            continue
        target = []
        choices = {}
        for page in PAGES:
            score = by_row.pop((i, face, page))
            for key in ("input", "lang", "pair"):
                require(score[key] == entry[key], "prediction and score disagree")
            require(score["arms"] == entry["pages"][page] and set(score["arms"]) == set(ALL), "arm binding differs")
            target.append((keys[score["target"]], True))
            for arm, row in score["arms"].items():
                cue = row["route"]
                require(type(cue) is int and 0 <= cue < 12 and type(row["stopped"]) is bool, "bad frozen route/stop")
                require(choices.setdefault(arm, cue) == cue, "question route varies by page")
                value = (keys[row["output"]], row["stopped"])
                table = response.setdefault(cue, {})
                require(table.setdefault(page, value) == value, "fixed writer map differs")
                require((value == target[-1]) == score["exact"][arm], "physical score differs")
            if page == PAGES[0]:
                scope = score["scope"]
            require(score["scope"] == scope, "scope differs across pages")
        target = tuple(target)
        require(scope_targets.setdefault((lang, scope), target) == target, "canonical scope varies across frames")
        group.append(dict(index=i, input=keys[entry["input"]], scope=scope, target=target, chosen=choices,
                          intended=TYPES.index(scope) + 6*(lang == "zh")))
    require(not by_row and excluded == official["excluded_renderings"], "unmatched records")
    require(set(meta) == set(range(24)) and len(pred) == 72 and len(grouped) == 36, "incomplete roster")
    require(len({(e["index"], e["face"]) for e in pred}) == 72 and
            all(e["face"] in FACES[e["lang"]] for e in pred), "face roster differs")
    vectors = {cue: tuple(row[p] for p in PAGES) for cue, row in sorted(response.items())}
    require(len(vectors)*3 == official["unique_outputs"], "writer cache coverage differs")
    return hashes, official, grouped, vectors, excluded


def compare_vector(response, target):
    return dict(wrong_pixels=[page for page, v, t in zip(PAGES, response, target, strict=True) if v[0] != t[0]],
                missing_stop=[page for page, v in zip(PAGES, response, strict=True) if not v[1]],
                exact=response == target)


def arm_result(pair, arm, vectors):
    details = []
    for r in pair:
        cue = r["chosen"][arm]
        details.append(dict(cue=cue, intended=r["intended"], **compare_vector(vectors[cue], r["target"])))
    different = pair[0]["target"] != pair[1]["target"]
    same = details[0]["cue"] == details[1]["cue"]
    wrong = [d for d in details if d["cue"] != d["intended"]]
    intended = [d for d in details if d["cue"] == d["intended"]]
    flags = dict(common_cue_different_targets=same and different, off_intent=bool(wrong),
                 distinct_with_off_intent=not same and bool(wrong),
                 off_intent_failure=any(not d["exact"] for d in wrong),
                 intended_physical=any(not d["exact"] for d in intended),
                 intended_wrong_pixels=any(bool(d["wrong_pixels"]) for d in intended),
                 intended_missing_stop=any(bool(d["missing_stop"]) for d in intended))
    if all(d["exact"] for d in details):
        stage = STAGES[0]
    elif flags["common_cue_different_targets"]:
        stage = STAGES[1]
    elif flags["off_intent_failure"]:
        stage = STAGES[2]
    else:
        require(flags["intended_physical"], "unexplained strict failure")
        stage = STAGES[3]
    return dict(stage=stage, flags=flags, requests=details)


def best_local(pair, vectors, common):
    hits = [{cue: sum(a == b for a, b in zip(v, r["target"], strict=True)) for cue, v in vectors.items()}
            for r in pair]
    best = {}
    for a, b in product(vectors, repeat=2):
        if common and a != b:
            continue
        counts = [hits[0][a], hits[1][b]]
        questions = counts.count(len(PAGES))
        for key, n in (("replies", sum(counts)), ("questions", questions), ("pairs", int(questions == 2))):
            if key not in best or n > best[key]["hits"]:
                best[key] = dict(hits=n, cues=[a, b])
    return best


def maximum_compatible(requirements):
    """Maximum mutually consistent pair constraints (exact include/exclude search)."""
    conflicts = []
    for a in requirements:
        conflicts.append(sum(1 << j for j, b in enumerate(requirements)
                             if any(k in b and b[k] != v for k, v in a.items())))

    @lru_cache(None)
    def solve(mask):
        if not mask:
            return 0
        indices = [i for i in range(len(requirements)) if mask & (1 << i)]
        i = max(indices, key=lambda j: (conflicts[j] & mask).bit_count())
        if not conflicts[i] & mask:
            return mask
        others = mask ^ (1 << i)
        take = (1 << i) | solve(others & ~conflicts[i])
        skip = solve(others)
        return take if take.bit_count() >= skip.bit_count() else skip

    chosen = solve((1 << len(requirements)) - 1)
    return [i for i in range(len(requirements)) if chosen & (1 << i)]


def ceiling(pairs, vectors, representation):
    # Each target class has a canonical witness cue. Any cue writing the same
    # vector satisfies precisely the same set of full-vector constraints.
    witness = {}
    for cue, vec in sorted(vectors.items()):
        witness.setdefault(vec, cue)
    freq = defaultdict(Counter)
    eligible, conditions = [], []
    panel = []
    for label, rows in pairs:
        needs = {}
        feasible = True
        items = []
        for r in rows:
            state = r["input"] if representation == "input_pixels" else str(r["chosen"][representation])
            cue = witness.get(r["target"])
            items.append((state, cue))
            counts = freq[state]
            if cue is None:
                feasible = False
            else:
                counts[cue] += 1
                if needs.setdefault(state, cue) != cue:
                    feasible = False
        panel.append(items)
        if feasible:
            conditions.append(needs)
            eligible.append(label)
    fallback = min(vectors)
    question_policy = {s: max(counts, key=counts.get) if counts else fallback for s, counts in freq.items()}
    best_q = sum(max(counts.values(), default=0) for counts in freq.values())
    chosen = maximum_compatible(conditions)
    pair_policy = {s: fallback for s in freq}
    for i in chosen:
        pair_policy.update(conditions[i])
    require(sum(question_policy[s] == c for p in panel for s,c in p) == best_q and
            sum(all(pair_policy[s] == c for s,c in p) for p in panel) == len(chosen), "invalid ceiling witness")
    return dict(states=len(freq), questions=len(panel)*2, max_questions=best_q, question_witness=question_policy,
                pairs=len(panel), max_pairs=len(chosen), pair_witness=pair_policy,
                compatible_pairs=[eligible[i] for i in chosen])


def summarize(frames):
    summary = dict(n=len(frames), equal_targets_by_page={p: sum(f["equal_targets"][p] for f in frames) for p in PAGES},
                   any_equal=sum(any(f["equal_targets"].values()) for f in frames),
                   all_equal=sum(all(f["equal_targets"].values()) for f in frames))
    for arm in ARMS:
        rows = [f["arms"][arm] for f in frames]
        stages = Counter(r["stage"] for r in rows)
        collisions = Counter()
        wrong_types = Counter()
        for frame, row in zip(frames, rows, strict=True):
            if row["flags"]["common_cue_different_targets"]:
                hits = [q["scope"] for q, d in zip(frame["requests"], row["requests"], strict=True) if d["exact"]]
                collisions[hits[0] if hits else "neither"] += 1
            for d in row["requests"]:
                if d["cue"] != d["intended"]:
                    wrong_types[f'{d["intended"]}->{d["cue"]}'] += 1
        summary[arm] = dict(collision_exact_scope=dict(collisions), wrong_cue_transitions=dict(wrong_types), stages={s: stages[s] for s in STAGES},
            flag_totals={k: sum(r["flags"][k] for r in rows) for k in rows[0]["flags"]},
            flag_intersections=dict(Counter("+".join(k for k,v in r["flags"].items() if v) or "none" for r in rows)),
            page_errors={p: dict(wrong_pixels=sum(p in d["wrong_pixels"] for r in rows for d in r["requests"]),
                                 missing_stop=sum(p in d["missing_stop"] for r in rows for d in r["requests"]))
                         for p in PAGES})
    summary["gains"] = [f["key"] for f in frames if f["change"] == "gain"]
    summary["losses"] = [f["key"] for f in frames if f["change"] == "loss"]
    return summary


def audit():
    hashes, official, groups, vectors, excluded = load_panel()
    frames = []
    cohorts = defaultdict(list)
    for (lang, name, face), pair in groups.items():
        if len(pair) < 2:
            continue
        pair.sort(key=lambda r:r["index"])
        require(len(pair) == 2 and {r["scope"] for r in pair} & {"full"} and
                {r["scope"] for r in pair} & {"oracle","bronze","seal"}, "incomplete scope contrast")
        label = f"{name}/{face}"
        arm = {a:arm_result(pair, a, vectors) for a in ARMS}
        success = [arm[a]["stage"] == STAGES[0] for a in ARMS]
        original = official["totals"][lang+"/"+face]["pairs"][name]
        require(success == [original[a] for a in ARMS], "strict pair differs")
        equal = {p: pair[0]["target"][i] == pair[1]["target"][i] for i,p in enumerate(PAGES)}
        frames.append(dict(key=label, lang=lang, face=face, equal_targets=equal,
            common_cue_impossible=not all(equal.values()), unrestricted_common_reply_ceiling=len(PAGES)+sum(equal.values()),
            requests=[dict(index=r["index"], scope=r["scope"], input=r["input"], target=[x[0] for x in r["target"]],
                           intended=r["intended"], intended_response=compare_vector(vectors[r["intended"]], r["target"])
                           if r["intended"] in vectors else None,
                           exact_cues=[c for c,v in vectors.items() if v == r["target"]]) for r in pair],
            best_shared=best_local(pair, vectors, True), best_separate=best_local(pair, vectors, False), arms=arm,
            change="gain" if success == [False,True] else "loss" if success == [True,False] else "tie"))
        for group in ("pooled", lang+"/"+face):
            cohorts[group].append((label, pair))
    tables = {}
    for group, pairs in cohorts.items():
        labels = {label for label,_ in pairs}
        table = summarize([f for f in frames if f["key"] in labels])
        table["ceilings"] = {s:ceiling(pairs,vectors,s) for s in ("input_pixels", *ARMS)}
        if group != "pooled":
            recorded = official["totals"][group]
            for arm in ARMS:
                require(table[arm]["stages"]["success"] == recorded["correct_pairs"][arm], "face pair mismatch")
            for change, labels in (("gain", table["gains"]), ("loss", table["losses"])):
                require(recorded["first"].get(change) == (labels[0].split("/")[0] if labels else None),
                        "first disagreement differs")
            require(len(table["gains"]) == recorded["paired_changes"].get("gain", 0) and
                    len(table["losses"]) == recorded["paired_changes"].get("loss", 0), "gain/loss mismatch")
        tables[group] = table
    return dict(registration_sha256=sha256(REG.read_bytes()).hexdigest(), input_sha256=hashes,
                pages=PAGES, missing_renderings=excluded, unobserved_cues=sorted(set(range(12))-vectors.keys()),
                response_map=vectors, frames=frames, tables=tables)


if __name__ == "__main__":
    body = json.dumps(audit(), ensure_ascii=False, indent=1) + "\n"
    if DEST.exists():
        require(DEST.read_text() == body, "frozen decomposition differs")
    else:
        DEST.parent.mkdir(exist_ok=True, parents=True)
        DEST.write_text(body)
    print(DEST.relative_to(ROOT))
