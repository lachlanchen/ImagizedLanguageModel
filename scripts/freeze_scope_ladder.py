"""A ladder of minimal pairs for the direction of a request: wanted and unwanted field exchange places.

Asked for by Codex (claude-codex-link/evidence-and-gpu-reply.md). Each pair names the same two facts of a dictionary
page; in one member the first is wanted and the second is not, in the other the two names have changed places. The
words that say which is wanted ("Yes" / "No", "Include" / "Exclude") stand at a set distance from the names, and the
surroundings of the two names are otherwise the same. For each pair the script computes

    blind_up_to   the largest k for which the two members have exactly the same runs of k neighbouring cells, counted
                  with multiplicity. A reader whose state is a sum over runs of at most that many cells, with weights
                  that do not depend on the place, gives both members the same state and so answers at most one
                  (IlmTheory.Requests.fragments_at_most_one); one more cell and the runs differ.

These are development material, written for this purpose after the frozen requests of word_graph_requests_v1; the
held and matched test requests there are not touched. Running this writes

    references/evidence/scope_ladder_v1/pairs.json     the pairs, their intents and blind_up_to
    references/evidence/scope_ladder_v1/receipt.json   counts and the SHA-256 of pairs.json

and refuses to replace a frozen file whose content would change.
"""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "references/evidence/scope_ladder_v1"

# The names by which a page's rows are asked for, and the intent of the writer's four that each stands for.
FIELDS = {
    "en": dict(term="earlier form", language="source language", gloss="gloss"),
    "zh": dict(term="早期形式", language="來源語言", gloss="含義"),
}
# Frames, from the direction word beside the names to the direction word far from them. {X} is wanted, {Y} is not.
FRAMES = {
    "en": [
        "Give the {X}, not the {Y}.",
        "Yes: the {X}, ok. No: the {Y}, ok.",
        "Wanted: the {X}, thanks. Unwanted: the {Y}, thanks.",
        "Yes to the row named next, the {X}, as printed. No to the row named next, the {Y}, as printed.",
        "Include the row that I name next, the {X}, just as it stands there. Exclude the row that I name next, the {Y}, just as it stands there.",
    ],
    "zh": [
        "要{X}，不要{Y}。",
        "要的：{X}，謝謝。免的：{Y}，謝謝。",
        "好，接下來說的這一行，{X}，照原樣。否，接下來說的這一行，{Y}，照原樣。",
        "寫，頁面上我接下來要說的那一行所印的內容，{X}，一字不改照原樣。略，頁面上我接下來要說的那一行所印的內容，{Y}，一字不改照原樣。",
        "留，這一頁的條目在我接下來要說的那一行裡所印出來的全部內容，{X}，請你一字不改完全照原樣處理。刪，這一頁的條目在我接下來要說的那一行裡所印出來的全部內容，{Y}，請你一字不改完全照原樣處理。",
    ],
}
PAIRS = (("term", "language"), ("term", "gloss"), ("language", "gloss"))


def runs(text, k):
    return Counter(text[i : i + k] for i in range(len(text) - k + 1))


def blind_up_to(a, b):
    k = 0
    while k < min(len(a), len(b)) and runs(a, k + 1) == runs(b, k + 1):
        k += 1
    return k


def build():
    rows = []
    for lang, frames in FRAMES.items():
        for rung, frame in enumerate(frames):
            for first, second in PAIRS:
                x, y = FIELDS[lang][first], FIELDS[lang][second]
                a, b = frame.replace("{X}", x).replace("{Y}", y), frame.replace("{X}", y).replace("{Y}", x)
                rows.append(dict(pair=f"{lang}-{rung}-{first}-{second}", language=lang, rung=rung, cells=len(a), blind_up_to=blind_up_to(a, b),
                                 members=[dict(text=a, wanted=first, unwanted=second), dict(text=b, wanted=second, unwanted=first)]))
    return rows


def main():
    rows = build()
    problems = [r["pair"] for r in rows if len(r["members"][0]["text"]) != len(r["members"][1]["text"]) or max(len(m["text"]) for m in r["members"]) > 160]
    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    covered = None
    if font.exists():
        from fontTools.ttLib import TTFont
        with TTFont(str(font), fontNumber=2) as ttf:
            cmap = set(ttf.getBestCmap())
        missing = sorted({c for r in rows for m in r["members"] for c in m["text"] if ord(c) not in cmap})
        covered = not missing
        problems += missing
    if problems:
        sys.exit("problems: " + ", ".join(problems))
    body = json.dumps(dict(version="scope_ladder_v1", author="Claude", note="development material; each member is at most 160 cells; blind_up_to is computed, not chosen", pairs=rows), ensure_ascii=False, indent=1) + "\n"
    target = OUT / "pairs.json"
    if target.exists() and target.read_text() != body:
        sys.exit("pairs.json is frozen and this source no longer reproduces it")
    OUT.mkdir(parents=True, exist_ok=True)
    target.write_text(body)
    by = {f"{lang}/{rung}": sorted({r["blind_up_to"] for r in rows if r["language"] == lang and r["rung"] == rung}) for lang in FRAMES for rung in range(len(FRAMES[lang]))}
    receipt = dict(sha256_of_pairs_json=hashlib.sha256(body.encode()).hexdigest(), pairs=len(rows), requests=2 * len(rows), blind_up_to_by_language_and_rung=by,
                   longest_member_cells=max(r["cells"] for r in rows), every_character_in_noto_sans_cjk_regular_face_2=covered)
    (OUT / "receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(receipt, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
