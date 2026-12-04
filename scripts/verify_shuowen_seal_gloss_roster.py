"""Rebuild all three rosters from publisher CSV and Xu records with a graph traversal."""
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
from struct import pack
from zipfile import ZipFile

from PIL import Image

from ilm.seal_gloss import canonical
from scripts.etym import shuowen_seal_gloss_data as d


def digest(raw):
    return sha256(raw).hexdigest()


def compact_gloss(text):
    prefix, stop, _ = text.partition("。")
    if not stop or not 2 <= len(prefix) <= 5 or prefix[-1] != "也":
        return None
    for ch in prefix[:-1]:
        k = ord(ch)
        if not (k == 0x3007 or 0x3400 <= k <= 0x4DBF or 0x4E00 <= k <= 0x9FFF or 0x20000 <= k <= 0x323AF):
            return None
    return prefix


def run():
    receipt = json.loads(d.RECEIPT.read_bytes())
    edges, heads, aliases = defaultdict(set), defaultdict(list), defaultdict(set)
    with gzip.open(d.codh.XU, "rt") as f:
        for x in map(json.loads, f):
            h = x["char"]
            heads[h].append(x)
            for v in x.get("variants", []):
                ch = v.get("char")
                if ch:
                    edges[h].add(ch)
                    edges[ch].add(h)
                    aliases[ch].add(x["id"])
    images, sizes, labels = [], Counter(), Counter()
    duplicate_nodes = defaultdict(list)
    with ZipFile(d.codh.ARCHIVE) as z:
        coords = csv.DictReader(StringIO(z.read(d.codh.COORD).decode("utf-8-sig")))
        for row in coords:
            code = row["Unicode"]
            h = chr(int(code[2:], 16))
            member = "TE00039/characters/{}/{}_{}_X{:04d}_Y{:04d}.jpg".format(code, code, row["Image"], int(row["X"]), int(row["Y"]))
            raw = z.read(member)
            with Image.open(BytesIO(raw)) as im:
                native = digest(pack(">II", *im.size) + im.convert("RGB").tobytes())
                model_ink = digest(canonical(im).tobytes())
            for k in (("raw", native), ("ink", model_ink)):
                for other in duplicate_nodes[k][:1]:
                    edges[h].add(other)
                    edges[other].add(h)
                duplicate_nodes[k].append(h)
            labels[h] += 1
            images.append((h, member, digest(raw), native, model_ink))
    roots = {}
    for seed in set(heads) | set(labels) | set(edges):
        if seed in roots:
            continue
        stack, group = [seed], {seed}
        while stack:
            for new in edges[stack.pop()] - group:
                group.add(new)
                stack.append(new)
        root = min(group)
        roots.update(dict.fromkeys(group, root))
    audits = set(json.loads((d.codh.PUBLIC / "review_ids.json").read_bytes()))
    forced = {roots[h] for h, member, *_ in images if member in audits} | {roots["丕"]}
    truth = defaultdict(list)
    sources = defaultdict(list)
    for h, member, src, native, ink in images:
        if labels[h] != 1 or h == "〓" or len(heads[h]) != 1:
            continue
        x = heads[h][0]
        if aliases[h] - {x["id"]}:
            continue
        clause = compact_gloss(x["text"])
        if clause is None:
            continue
        family = digest(("shuowen-seal-gloss-v1|" + roots[h]).encode())
        n = int.from_bytes(bytes.fromhex(family[:8]), "big") % 10
        split = ("dev", "test")[n] if n < 2 and roots[h] not in forced else "fit"
        row = dict(id=member,member=member,source=src,group=family,family=family,split=split,
                   native_sha256=native,canonical_sha256=ink)
        label = dict(id=member,head=h,xu_id=x["id"],gloss=clause,text=x["text"],radical=x["radical"])
        sources[split].append(row | label if split == "fit" else row)
        truth[split].append(label)
        sizes[split] += 1
    for s, rows in sources.items():
        path = "fit.jsonl.gz" if s == "fit" else f"{s}.sources.jsonl.gz"
        d.require(d.hash_file(d.PUBLIC / path) == receipt["files"][path]
                  and d.read_jsonl(d.PUBLIC / path) == rows, f"Roster differs: {s}")
        if s != "fit":
            payload = b"".join((json.dumps(x,ensure_ascii=False,separators=(",",":"))+"\n").encode() for x in truth[s])
            d.require(digest(gzip.compress(payload,mtime=0)) == receipt["private"][f"{s}.references.jsonl.gz"],
                      f"Presealed target bytes differ: {s}")
    out = dict(preparation_sha256=d.hash_file(d.RECEIPT), source_rows=len(images),
               graph_vertices=len(roots), graph_components=len(set(roots.values())), folds=dict(sizes),
               reviewed_ids=len(audits), forced_families=len(forced), exact_ordered_sources=True,
               exact_private_payload_hashes=True, script_sha256=d.hash_file(Path(__file__)))
    (d.PUBLIC / "recount.json").write_text(json.dumps(out,sort_keys=True,indent=2)+"\n")
    print(out)


if __name__ == "__main__":
    run()
