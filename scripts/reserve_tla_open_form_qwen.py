"""Reserve OOV pictured words from distinct components without opening analyses."""

from collections import defaultdict
from pathlib import Path

from scripts.etym import tla_open_form_data as d
from scripts.etym import tla_translation_data as n
from scripts.etym.prepare_tla_translation import write

PUBLIC = d.PUBLIC.parent / "tla_open_form_qwen"
PROTOCOL = d.ROOT / "references/tla_open_form_qwen_protocol.md"
DATA_SHA = "cd393c229a1e52a17036e8acdc2c1ca931c0ecedd5f4a39b6acb5f403e14dc24"
ASSESS_SHA = "c3cc75436cd1a465150d302e292885260d7414fd1c373df291683a3549977a0d"


def rank(*items):
    return n.H(n.dump(items))


def reserve():
    n.check(
        n.file_hash(d.RECEIPT) == DATA_SHA and n.file_hash(d.RESERVATION) == ASSESS_SHA,
        "Wrong enrollment",
    )
    result = dict(
        data_sha256=DATA_SHA,
        assessor_sha256=ASSESS_SHA,
        protocol_sha256=n.file_hash(PROTOCOL),
        code_sha256=n.file_hash(Path(__file__)),
        cases={},
    )
    for split in d.SPLITS:
        candidates = defaultdict(list)
        for row in d.roster(split):
            for w in row["words"]:
                if w["oov"]:
                    candidates[row["component"]].append(
                        dict(
                            id=w["id"],
                            line_id=row["id"],
                            component=row["component"],
                            position=w["position"],
                            word=w["word"],
                            source=row["png_sha256"],
                            focal_png=w["focal_png"],
                        )
                    )
        comps = sorted(
            candidates,
            key=lambda c: (rank("tla-open-lemma-components-v1", split, c), c),
        )
        result["cases"][split] = [
            min(
                candidates[c],
                key=lambda r: (
                    rank("tla-open-lemma-words-v1", split, c, r["id"]),
                    r["id"],
                ),
            )
            for c in comps[:24]
        ]
    PUBLIC.mkdir(parents=True, exist_ok=True)
    write(PUBLIC / "reservation.json", result)


if __name__ == "__main__":
    reserve()
