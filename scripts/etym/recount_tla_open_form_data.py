"""Cross-check every source-only occurrence against the independently reserved word crops."""

from collections import Counter
import json

from scripts.etym import tla_open_form_data as data
from scripts.etym import tla_translation_data as n
from scripts.etym.prepare_tla_translation import write

ASSESSOR_SHA = "c3cc75436cd1a465150d302e292885260d7414fd1c373df291683a3549977a0d"


def recount():
    n.check(
        n.file_hash(data.RESERVATION) == ASSESSOR_SHA,
        "Independent reservation checksum",
    )
    reservation = json.loads(data.RESERVATION.read_bytes())
    counts = {}
    for split in data.SPLITS:
        p = data.RESERVATION.parent / (split + ".sources.jsonl.gz")
        n.check(
            n.file_hash(p) == reservation["files"][p.name],
            "Independent roster checksum",
        )
        stat = Counter()
        for line, row in zip(data.inputs(split), n.records(p), strict=True):
            n.check(
                (line.id, line.component, n.H(line.png))
                == (row["id"], row["component"], row["source"]),
                "Source address or real source PNG differs",
            )
            stat["lines"] += 1
            for word, reserved in zip(line.words, row["words"], strict=True):
                for k in (
                    "id",
                    "position",
                    "word",
                    "start",
                    "end",
                    "form_sha256",
                    "oov",
                    "unseen_sign_cells",
                ):
                    n.check(
                        getattr(word, k) == reserved[k],
                        "Independent word mismatch " + k,
                    )
                n.check(
                    n.H(word.png) == reserved["focal_png"]
                    and n.read(word.png) == (word.keys,),
                    "Independent crop differs",
                )
                stat["words"] += 1
                stat["oov"] += word.oov
        counts[split] = stat
    result = dict(
        preparation_sha256=n.file_hash(data.RECEIPT),
        assessor_sha256=ASSESSOR_SHA,
        recount_code_sha256=n.file_hash(__file__),
        identical=counts,
    )
    write(data.PUBLIC / "source_replay.json", result)
    return result


if __name__ == "__main__":
    print(json.dumps(recount()))
