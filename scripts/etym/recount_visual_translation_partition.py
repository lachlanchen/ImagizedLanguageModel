"""Reconstruct connected components by traversal, then replay the isolated translation loaders."""

from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps

from scripts.etym import prepare_visual_translation_partition as prep
from scripts.etym import visual_translation_partition as data

PARTITION = "8a4607bbca31370e74cb2432198a1a64da6b5bcb0e807f49af6d8e5d47d91ff0"
native, corpus, require, H = data.native, data.corpus, data.require, data.H


def graph_partition(rows):
    edges = defaultdict(list)
    labels = []
    for i, r in enumerate(rows):
        fields = (
            (r["domain"], r["component"]),
            ("zh", r["zh_ink"]),
            ("en", r["en_ink"]),
        )
        for field in fields:
            edges[field].append(i)
        labels.append(fields)
    seen = set()
    groups = {}
    for i in range(len(rows)):
        if i in seen:
            continue
        todo = [i]
        members = []
        while todo:
            j = todo.pop()
            if j not in seen:
                seen.add(j)
                members.append(j)
                for field in labels[j]:
                    todo.extend(edges.pop(field, ()))
        members.sort()
        groups[min(rows[j]["id"] for j in members)] = [rows[j] for j in members]
    return groups


def hashed(s):
    return sha256(s.encode()).hexdigest()


def optical_fingerprint(png):
    with Image.open(BytesIO(png)) as im:
        require(
            im.mode == "L" and im.height == 32 and im.width % 32 == 0,
            "Invalid native strip",
        )
        ink = ImageOps.invert(im)
        keys = [
            sha256(ink.crop((i, 0, i + 32, 32)).tobytes()).digest()
            for i in range(0, im.width, 32)
        ]
        return sha256(b"".join(keys)).hexdigest()


def recount():
    require(H(data.RECEIPT) == PARTITION, "Wrong partition")
    info = json.loads(data.RECEIPT.read_bytes())
    rows = prep.upstream_rows()
    groups = graph_partition(rows)
    chosen = {}
    expected = []
    alt = []
    source_ids = []
    for domain in ("tatoeba", "kaikki"):
        ranked = sorted(
            (hashed(f"visual-translation-component-v1|{domain}|{c}"), c)
            for c, members in groups.items()
            if c not in chosen and any(r["domain"] == domain for r in members)
        )
        for _, c in ranked[:128]:
            _, zh = min(
                (
                    hashed(f"visual-translation-source-v1|{domain}|{c}|{r['zh_ink']}"),
                    r["zh_ink"],
                )
                for r in groups[c]
                if r["domain"] == domain
            )
            qid = "vt-" + hashed("visual-translation-query-v1|" + zh)
            expected.append((qid, domain, c, zh))
            chosen[c] = zh
            links = [r for r in groups[c] if r["zh_ink"] == zh]
            alt.append(links)
            source_ids.append(next(r["id"] for r in links if r["domain"] == domain))
    source_count = 0
    for src, (qid, domain, c, zh) in zip(data.inputs(), expected, strict=True):
        require(
            (src.id, src.domain, src.component, optical_fingerprint(src.png))
            == (qid, domain, c, zh),
            "Source loader or selection differs",
        )
        source_count += 1
    by_id = {r["id"]: c for c, members in groups.items() for r in members}
    fit = [r for r in rows if by_id[r["id"]] not in chosen]
    reserved = [r for r in rows if by_id[r["id"]] in chosen]
    originals = [r for rs in alt for r in rs]
    weights = Counter(r["zh_ink"] for r in fit)
    bank = data.palette()
    targets = data.fit_targets()
    index_file = data.cache.DEFAULT / "translation/vector_index.jsonl.gz"
    prior_receipt = corpus.OUT / "cache_result/lookup_replay.json"
    require(
        H(prior_receipt)
        == "61bf52cdf4b450d59488ad7dc1d31b91c471a640067436b60ffa1296410de824"
        and H(index_file)
        == json.loads(prior_receipt.read_bytes())["private_vector_index_sha256"],
        "Wrong prior vector index",
    )
    vector_hashes = [r["vector_sha256"] for r in native.read_rows(index_file)]
    teacher = {
        r["id"]: r["index"]
        for r in native.read_rows(corpus.OUT / "cache_plan/rows.jsonl.gz")
    }
    tiles = set()
    sample_replays = {}
    for p, r in zip(data.train(), fit, strict=True):
        require(
            (p.id, p.domain, p.component, p.weight, p.teacher_index)
            == (
                r["id"],
                r["domain"],
                by_id[r["id"]],
                1 / weights[r["zh_ink"]],
                teacher[r["id"]],
            ),
            "Wrong fit row",
        )
        for cells, name in [(p.zh, "zh_ink"), (p.en, "en_ink")]:
            require(
                sha256(bytes.fromhex("".join(cells))).hexdigest() == r[name],
                "Wrong pictured fit side",
            )
            tiles.update(cells)
        require(
            sha256(targets[p.id].tobytes()).hexdigest()
            == vector_hashes[p.teacher_index],
            "Wrong fit target vector",
        )
        if p.domain not in sample_replays:
            for cells, name in [(p.zh, "zh_ink"), (p.en, "en_ink")]:
                require(
                    optical_fingerprint(data.png(cells, bank)) == r[name],
                    "Fit PNG changed",
                )
            sample_replays[p.domain] = p.id
    require(tiles == set(bank), "Fit palette includes unseen ink or lacks seen ink")
    for r in reserved:
        try:
            targets[r["id"]]
        except KeyError:
            continue
        raise ValueError("Fit targets accepted a reserved ID")

    # Recreate the sealed attachment bytes from TRAIN originals. The scorer API stays closed.
    source = prep.originals(originals)
    chars = json.loads((corpus.OUT / "characters.json").read_bytes())
    refs = []
    for (qid, _, _, _), links, sid in zip(expected, alt, source_ids, strict=True):
        ids = [r["id"] for r in links]
        eng = [source[r][1] for r in ids]
        refs.append(
            dict(
                id=qid,
                source_text=source[sid][0],
                translations=eng,
                target_keys=[[chars[ch] for ch in s] for s in eng],
                original_ids=ids,
                credits=[source[r][2] for r in ids],
                teacher_indices=[teacher[r] for r in ids],
            )
        )
    with TemporaryDirectory(dir=data.PRIVATE) as tmp:
        reproduction = Path(tmp) / "ref.gz"
        corpus.json_rows(reproduction, refs)
        require(
            H(reproduction) == info["files"]["references.jsonl.gz"],
            "Reference seal differs",
        )

    def overlap(field):
        f = {r[field] for r in fit}
        return dict(
            distinct_keys_all_reserved=len(f & {r[field] for r in reserved}),
            reserved_rows=sum(r[field] in f for r in reserved),
            queries=sum(any(r[field] in f for r in group) for group in alt),
        )

    count = dict(
        partition_sha256=PARTITION,
        implementation_sha256=H(Path(__file__)),
        components=len(groups),
        source_order_ids_and_pngs_replayed=source_count,
        original_fit_rows_checked=len(fit),
        fit_cache_vectors_checked=len(fit),
        fit_tiles_checked=len(tiles),
        fit_native_png_pair_replays=sample_replays,
        reserved_rows_refused_by_fit_targets=len(reserved),
        reference_rows_reconstructed=len(originals),
        reference_file_sha256=info["files"]["references.jsonl.gz"],
        fit_reserved_teacher_indices=len(
            {teacher[r["id"]] for r in fit} & {teacher[r["id"]] for r in reserved}
        ),
        fit_overlap={
            k: overlap(k)
            for k in (
                "component",
                "zh_ink",
                "en_ink",
                "zh_norm",
                "en_norm",
                "source_family",
            )
        },
    )
    corpus.dump(data.PUBLIC / "recount.json", count)
    print(json.dumps(count, indent=2), H(data.PUBLIC / "recount.json"))


if __name__ == "__main__":
    recount()
