"""Family-disjoint Xu opening clauses from original CODH crops."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

from ilm.seal_gloss import canonical_sha, short_gloss
from scripts.etym import shuowen_codh_source as codh

ROOT = codh.ROOT
PUBLIC = ROOT / "references/evidence/shuowen_seal_gloss_data"
PRIVATE = ROOT / "artifacts/shuowen_seal_gloss_data"
RECEIPT = PUBLIC / "preparation.json"
PROTOCOL = ROOT / "references/shuowen_seal_gloss_assessment_protocol.md"
READER_PROTOCOL = ROOT / "references/seal_gloss_reader_protocol.md"
jpeg = codh.jpeg
crop_archive = codh.crop_archive
hash_file = codh.file_hash
NATIVE = ROOT / "references/evidence/shuowen_seal_gloss"
MODEL = ROOT / "models/seal_gloss_reader/fit.json"
SPLITS = ("fit", "dev", "test")
ARMS = {f"{book}_{method}" for book in ("open", "closed")
        for method in ("learned", "optical", "pixel", "shuffled")} | {"frequency"}


def require(value, message):
    if not value:
        raise ValueError(message)


def write_jsonl(path, rows):
    raw = b"".join(codh.dump(row) + b"\n" for row in rows)
    path.write_bytes(gzip.compress(raw, mtime=0))


def read_jsonl(path):
    with gzip.open(path, "rb") as stream:
        return list(map(json.loads, stream))


class Families:
    def __init__(self):
        self.parent = {}

    def key(self, item):
        parent = self.parent.setdefault(item, item)
        if parent != item:
            self.parent[item] = self.key(parent)
        return self.parent[item]

    def connect(self, left, right):
        a, b = sorted((self.key(left), self.key(right)))
        self.parent[b] = a


def derive():
    rows = list(codh.sources())
    entries = {r["id"]: r for r in codh.xu_entries()}
    reviews = json.loads((codh.PUBLIC / "review_ids.json").read_bytes())
    require(reviews == codh.candidate_sample(rows), "Page sample changed")
    families = Families()
    for entry in entries.values():
        families.key(entry["char"])
        for variant in entry.get("variants", []):
            if variant.get("char"):
                families.connect(entry["char"], variant["char"])
    seen = {"native": {}, "canonical": {}}
    exposed = {"丕"}
    with codh.crop_archive() as load:
        for row in rows:
            head = row["head"]
            row["canonical_sha256"] = canonical_sha(load(row["member"]))
            for field, value in (("native", row["pixel_sha256"]), ("canonical", row["canonical_sha256"])):
                families.connect(head, seen[field].setdefault(value, head))
            if row["id"] in reviews:
                exposed.add(head)
    forced = {families.key(h) for h in exposed}
    output = {split: [] for split in SPLITS}
    truth = {split: [] for split in SPLITS}
    eligible = Counter()
    for row in rows:
        if row["tier"] != "primary_candidate":
            continue
        entry = entries[row["xu_ids"][0]]
        require(entry["char"] == row["head"], "Wrong primary entry")
        clause = short_gloss(entry["text"])
        if clause is None:
            continue
        root = families.key(row["head"])
        family = sha256(("shuowen-seal-gloss-v1|" + root).encode()).hexdigest()
        residue = int(family[:8], 16) % 10
        split = "fit" if root in forced or residue >= 2 else ("dev", "test")[residue]
        item = dict(id=row["id"], member=row["member"], source=row["jpeg_sha256"],
                    group=family, family=family, split=split, native_sha256=row["pixel_sha256"],
                    canonical_sha256=row["canonical_sha256"])
        label = dict(id=item["id"], head=entry["char"], xu_id=entry["id"], gloss=clause,
                     text=entry["text"], radical=entry["radical"])
        truth[split].append(label)
        output[split].append(item | label if split == "fit" else item)
        eligible["forced_fit"] += root in forced
        eligible["overridden_to_fit"] += root in forced and residue < 2
    stats = dict(original_crops=len(rows), xu_records=len(entries), page_sample=len(reviews),
                 forced_families=len(forced), native_hashes=len(seen["native"]),
                 canonical_hashes=len(seen["canonical"]), all_graph_vertices=len(families.parent),
                 all_graph_components=len({families.key(k) for k in families.parent}),
                 **eligible, splits={s: {"heads": len(rs), "families": len({r["group"] for r in rs})}
                                     for s, rs in output.items()})
    for key in ("id", "group", "native_sha256", "canonical_sha256"):
        sets = [{r[key] for r in output[s]} for s in SPLITS]
        require(sum(map(len, sets)) == len(set.union(*sets)), "Cross-fold " + key)
    return output, truth, stats


def prepare(qualification, qualification_sha):
    require(hash_file(qualification) == qualification_sha, "Wrong source qualification")
    audit = json.loads(qualification.read_bytes())
    enrolled = json.loads((codh.PUBLIC / "review_ids.json").read_bytes())
    require(audit["qualified"] and audit["preparation_sha256"] == hash_file(codh.RECEIPT)
            and audit["sample_sha256"] == hash_file(codh.PUBLIC / "review_ids.json")
            and [r["id"] for r in audit["cases"]] == enrolled
            and len(enrolled) == 24 and sum(r["confirmed"] is True for r in audit["cases"]) >= 20,
            "Printed-page qualification failed")
    output, truth, stats = derive()
    PUBLIC.mkdir(parents=True, exist_ok=True)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    public_files, references_files = {}, {}
    for split in SPLITS:
        name = "fit.jsonl.gz" if split == "fit" else f"{split}.sources.jsonl.gz"
        write_jsonl(PUBLIC / name, output[split])
        public_files[name] = hash_file(PUBLIC / name)
        if split != "fit":
            name = f"{split}.references.jsonl.gz"
            write_jsonl(PRIVATE / name, truth[split])
            references_files[name] = hash_file(PRIVATE / name)
    paths = [PROTOCOL, READER_PROTOCOL, qualification, codh.RECEIPT, codh.PUBLIC / "review_ids.json",
             Path(__file__).resolve(), ROOT / "ilm/seal_gloss.py", Path(codh.__file__)]
    receipt = dict(counts=stats, files=public_files, private=references_files,
                   bindings={str(p.relative_to(ROOT)): hash_file(p) for p in paths})
    RECEIPT.write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    return receipt


def inputs(split):
    require(split in ("dev", "test"), "Unknown held split")
    return _public_rows(f"{split}.sources.jsonl.gz")


def train():
    return _public_rows("fit.jsonl.gz")


def _public_rows(name):
    expected = json.loads(RECEIPT.read_bytes())["files"][name]
    require(hash_file(PUBLIC / name) == expected, "Roster changed")
    return iter(read_jsonl(PUBLIC / name))


def verify_release(path, expected, required_files, required_bindings):
    path = Path(path).resolve()
    require(hash_file(path) == expected, "Wrong external release SHA")
    rec = json.loads(path.read_bytes())
    require(required_files <= set(rec["files"]), "Missing release artifacts")
    bindings = rec["bindings"]
    for name in required_bindings:
        require(str(name.relative_to(ROOT)) in bindings, f"Missing binding for {name}")
    for directory, files in ((ROOT, bindings), (path.parent, rec["files"])):
        for name, signed in files.items():
            item = (directory / name).resolve()
            require(item.is_relative_to(directory) and hash_file(item) == signed, f"Broken binding {name}")
    return rec


def references(split, *, freeze_path, freeze_sha256, supplemental_path, supplemental_sha256):
    require(split in ("dev", "test"), "Unknown held split")
    required = {f"{s}.{kind}" for s in ("dev", "test") for kind in ("emissions.jsonl.gz", "pixels.zip")}
    verify_release(freeze_path, freeze_sha256, required, [RECEIPT, MODEL])
    verify_release(supplemental_path, supplemental_sha256, {"plan.json", "responses.json", "raw.zip", "cost.json"},
                   [Path(freeze_path).resolve()])
    for s in ("dev", "test"):
        ledger = read_jsonl(Path(freeze_path).parent / f"{s}.emissions.jsonl.gz")
        for source, emitted in zip(inputs(s), ledger, strict=True):
            require(all(source[k] == emitted[k] for k in ("id", "source", "group"))
                    and set(emitted["arms"]) == ARMS, "Incomplete joint release")
    name = f"{split}.references.jsonl.gz"
    require(hash_file(PRIVATE / name) == json.loads(RECEIPT.read_bytes())["private"][name],
            "Changed private targets")
    return iter(read_jsonl(PRIVATE / name))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qualification", type=Path, required=True)
    parser.add_argument("--qualification-sha", required=True)
    args = parser.parse_args()
    result = prepare(args.qualification.resolve(), args.qualification_sha)
    print(json.dumps(result["counts"]), hash_file(RECEIPT))
