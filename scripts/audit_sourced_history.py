"""Read the archived answer pixels and independently assemble the labelled reference rows."""

from collections import Counter, defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np
from PIL import Image

from scripts.train_dictionary_parts import write_json
from scripts.train_sourced_history import MODEL, OUT, WORK, STAGES, rows, pixels
from scripts.etym.dictionary_parts import sha
from scripts.evaluate_sourced_history import prepare_pages


def physical_reference(lang, kind, stages, note):
    names = {
        "en": ("Oracle ", "Bronze ", "Small seal "),
        "zh": ("甲骨文作", "金文作", "小篆作"),
    }[lang]
    parts = []
    order = [s for s in STAGES if s in stages and (kind not in STAGES or s == kind)]
    if kind == "reverse":
        order.reverse()
    for i, s in enumerate(order):
        parts.extend([pixels(names[STAGES.index(s)]), stages[s]])
        more = i + 1 < len(order) or kind == "full" and note
        parts.append(pixels("。" if lang == "zh" else ". " if more else "."))
    if not order:
        parts.append(
            pixels("本頁未收此字形。" if lang == "zh" else "No specimen is shown.")
        )
    elif kind == "full" and note:
        parts.extend(
            [
                pixels("條目所載的釋義為：" if lang == "zh" else "The entry gives: "),
                pixels(note),
            ]
        )
    return np.concatenate(parts), order


def main():
    scored = json.loads((OUT / "result.json").read_text())
    assert sha(WORK / "outputs.zip") == scored["archive"]
    assert sha(WORK / "answers.jsonl.gz") == scored["trials_sha256"]
    train = rows("train")
    panel = prepare_pages(train, rows("development"))
    assert [r["entry"] for r in panel] == [r["entry"] for r in scored["pages"]]
    panel.append(next(r for r in train if r["head"] == "言"))

    @lru_cache(None)
    def sources(i, version):
        record = panel[i]
        forms = record["forms"].copy()
        if version != "original":
            which = STAGES[i % 3]
            if version == "remove":
                del forms[which]
            else:
                assert version == "replace"
                forms[which] = next(
                    r["forms"][which]
                    for r in panel[:-1]
                    if r["family"] != record["family"]
                    and which in r["forms"]
                    and r["forms"][which].tobytes()
                    not in {cell.tobytes() for cell in record["forms"].values()}
                )
        return forms, record["gloss"]

    @lru_cache(None)
    def ref(i, version, lang, kind):
        return physical_reference(lang, kind, *sources(i, version))

    stats, edits = defaultdict(Counter), defaultdict(dict)
    seen = set()
    trials = 0
    with ZipFile(WORK / "outputs.zip") as z, gzip.open(
        WORK / "answers.jsonl.gz", "rt"
    ) as lines:
        for line in lines:
            r = json.loads(line)
            i, ver, lan, kind = (r[k] for k in ("index", "version", "lang", "kind"))
            assert panel[i]["head"] == r["head"]
            y = np.empty((0, 32, 32), dtype=np.uint8)
            if r["member"]:
                assert r["member"] not in seen
                seen.add(r["member"])
                with Image.open(BytesIO(z.read(r["member"]))) as im:
                    gray = np.asarray(im.convert("L"))
                    assert gray.shape == (32, 32 * r["cells"])
                    y = (255 - gray).reshape(32, -1, 32).transpose(1, 0, 2)
            assert sha256(y.tobytes()).hexdigest() == r["sha256"]
            forms, note = sources(i, ver)
            want, order = ref(i, ver, lan, kind)
            ink_to_stage = {v.tobytes(): k for k, v in forms.items()}
            cells = [v.tobytes() for v in y]
            printed = [ink_to_stage[v] for v in cells if v in ink_to_stage]
            note_cells = [v.tobytes() for v in pixels(note)] if note else []
            has_note = bool(note_cells) and any(
                cells[j : j + len(note_cells)] == note_cells
                for j in range(len(cells) - len(note_cells) + 1)
            )
            stop = r["stopped"]
            ok = stop and np.array_equal(y, want)
            assert (ok, len(y), printed, order, has_note) == (
                r["exact"],
                r["cells"],
                r["stages"],
                r["requested"],
                r["note_present"],
            )
            trials += 1
            if i == len(panel) - 1:
                continue
            group = "/".join(r[k] for k in ("arm", "bank", "lang", "kind", "version"))
            stats[group].update(
                n=1,
                exact=int(ok),
                sequence=int(stop and printed == order),
                stopped=int(stop),
                meaning=int(has_note),
                source_note=int(bool(note)),
            )
            if len(panel[i]["forms"]) == 3 and r["bank"] == "new" and kind == "full":
                edits[r["arm"], lan, i, r["j"]][ver] = ok
        assert len(seen) == len(z.namelist())
        for role, rec in scored["examples"].items():
            assert (MODEL / "examples" / role / "answer.png").read_bytes() == z.read(
                rec["member"]
            )
    complete = defaultdict(Counter)
    for (arm, lan, _, _), family in edits.items():
        assert set(family) == {"original", "remove", "replace"}
        complete[arm + "/" + lan].update(n=1, exact=int(all(family.values())))
    assert complete == scored["edits"] and stats == scored["stats"]
    write_json(
        OUT / "audit.json",
        dict(
            trials=trials,
            unique_pngs=len(seen),
            score_groups=len(stats),
            edit_groups=sum(v["n"] for v in complete.values()),
            public_images=len(scored["examples"]),
            source=sha(OUT / "result.json"),
            stopped="Taken from original decoder receipt",
        ),
    )
    print(trials, len(seen), len(stats))


if __name__ == "__main__":
    main()
