"""Project only Chinese fields, then identify and re-render the 32 prebound source readings."""

import json
import subprocess
from zipfile import ZipFile

from scripts.etym import visual_translation_partition as data

corpus, H, require = data.corpus, data.H, data.require
RES = (
    corpus.ROOT
    / "references/evidence/visual_sentence_translation_assessment/reservation.json"
)
RES_SHA = "bf63b0e50113bcfb9a8d0de9dcd9321b0ef0366dd7d5907c4f2fb51d25c59b92"
OUT = data.PUBLIC / "review_source_readings.json"


def run():
    require(H(RES) == RES_SHA, "Wrong pre-fit review reservation")
    binding = json.loads(RES.read_bytes())
    require(
        H(data.RECEIPT) == binding["partition_sha256"]
        and H(data.PUBLIC / "sources.zip") == binding["source_archive_sha256"],
        "Source binding differs",
    )
    panel = binding["panel"]
    selected = {(r["domain"], r["zh_ink"]) for r in panel}
    require(len(selected) == len(panel) == 32, "Invalid panel")
    corpus.auth(("tatoeba", "kaikki"))
    prep = corpus.OUT / "preparation.json"
    require(H(prep) == data.cache.PREPARATION_SHA256, "Wrong upstream locator binding")
    files = json.loads(prep.read_bytes())["files"]
    require(
        H(corpus.OUT / "train.jsonl.gz") == files["train.jsonl.gz"],
        "Wrong locator file",
    )
    address = {}
    for r in data.native.read_rows(corpus.OUT / "train.jsonl.gz"):
        k = (r["domain"], r["zh_ink"])
        if k in selected:
            address.setdefault(k, r["id"])

    # The parent process receives only the native source field and its original identifier.
    t = subprocess.check_output(
        [
            "jq",
            "--stream",
            "-c",
            'select(length == 2 and .[0][1] == "text" and .[0][2] == 1) | [.[0][0], .[1]]',
            str(corpus.SOURCE["tatoeba"]),
        ]
    )
    with subprocess.Popen(
        ["gzip", "-dc", str(corpus.SOURCE["kaikki"])], stdout=subprocess.PIPE
    ) as g:
        k = subprocess.check_output(["jq", "-c", "[.id,.example]"], stdin=g.stdout)
        require(g.wait() == 0, "Source projection incomplete")
    wanted = set(address.values())
    source = {}
    for domain, raw in (("tatoeba", t), ("kaikki", k)):
        for line in raw.splitlines():
            ident, zh = json.loads(line)
            row_id = f"{domain}/{ident}"
            if row_id in wanted:
                source[row_id] = corpus.data.clean(zh)
    require(set(source) == wanted, "Missing Chinese source address")
    require(H(data.native.FONT) == data.native.FONT_HASH, "Font changed")
    chars, ink, _ = corpus.data.charset_bank(
        {c for text in source.values() for c in text}
    )
    result = {}
    with ZipFile(data.PUBLIC / "sources.zip") as pages:
        for r in panel:
            zh = source[address[(r["domain"], r["zh_ink"])]]
            keys = [chars[c] for c in zh]
            png = data.png(keys, ink)
            require(
                png == pages.read(r["member"])
                and corpus.digest(png) == r["png_sha256"]
                and corpus.digest(bytes.fromhex("".join(keys))) == r["zh_ink"],
                "Source re-render differs",
            )
            result[r["id"]] = {"png_sha256": r["png_sha256"], "zh": zh}
    if OUT.exists():
        require(json.loads(OUT.read_bytes()) == result, "Conflicting source projection")
    else:
        corpus.dump(OUT, result)
    print(len(result), H(OUT))


if __name__ == "__main__":
    run()
