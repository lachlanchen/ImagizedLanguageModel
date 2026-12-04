"""Nominate new Huadong groups using only retained, non-calendrical graphs."""

from collections import Counter, defaultdict
from contextlib import ExitStack
from fractions import Fraction
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo

from PIL import Image, ImageDraw
import pyarrow.parquet as pq
from scripts.etym import (
    prepare_hyz_accounts as src,
    hyz_accounts as previous,
    oracle_account_data as reader,
)

ROOT = src.ROOT
OUT = ROOT / "references/evidence/hyz_noncalendar"
WORK = ROOT / "artifacts/hyz_noncalendar"
PINS = previous.PUBLIC / "reader_replay.json"
PROTOCOL = ROOT / "references/hyz_noncalendar_source_protocol.md"
STEMS_BRANCHES = set("甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉戌亥")
BOILER = set("日月旬今翌翼夕旦朝明來来往朔望晦年歲歳時时月朢卜貞贞")
H = src.H
require = src.require


def excluded_shapes(book):
    groups = [
        set(options)
        for accounts in book.values()
        for account in accounts
        for options in account["tokens"]
        if len(options) > 1
    ]
    mask = set(STEMS_BRANCHES)
    while True:
        expanded = mask.union(*(g for g in groups if g & mask))
        if expanded == mask:
            return mask | BOILER
        mask = expanded


def retain(options, mask):
    return [
        (i, tuple(seq))
        for i, seq in enumerate(options)
        if seq
        and all(src.graph(c) and not 0xE000 <= ord(c) <= 0xF8FF for c in seq)
        and not mask.intersection(seq)
    ]


def score(source, edition):
    if not source or not edition:
        return Fraction(0), []
    return src.align([seq[0] for _, seq in source], [seq for _, seq in edition])


def bound_old():
    require(
        H(PINS.read_bytes())
        == "5769af40152e35f32ca574516f4301fd183a1652729a0f44bcb4d4ce6b71181a",
        "Different prior physical release",
    )
    meta = json.loads(PINS.read_bytes())
    inventory = PINS.with_name("reader.inputs.jsonl.gz")
    require(H(inventory.read_bytes()) == meta["ledger_sha256"], "Different old records")
    records = src.rows(inventory)
    pieces = {r["reader_id"].split("/")[0] for r in records}
    require(len(pieces) == 52 and len(records) == 95, "Old exclusion changed")
    return pieces, {v for r in records for v in r["reader_png_sha256"].values()}


def rank_rows(records):
    grouped = defaultdict(list)
    for r in records:
        grouped[r["piece"]].append(r)
    pieces = sorted(
        grouped, key=lambda p: (H(("hyz-noncalendar-piece-v1|" + p).encode()), p)
    )
    for g in grouped.values():
        g.sort(
            key=lambda r: (
                H(("hyz-noncalendar-review-v1|" + r["reader_id"]).encode()),
                r["reader_id"],
            )
        )
    return [
        grouped[p][i]
        for i in range(max(map(len, grouped.values()), default=0))
        for p in pieces
        if i < len(grouped[p])
    ]


def nominate():
    book = src.book_accounts()
    mask = excluded_shapes(book)
    pieces, old_images = bound_old()
    optical = {r["id"]: r for r in reader.roster("huadong")}
    close_old = {
        r["account"]
        for r in json.loads((previous.PUBLIC / "manual.json").read_bytes())
        if not r["verified"]
    }
    rows = []
    details = {}
    skipped = 0
    for pi, piece, raw, gs in src.group_rows():
        if piece in pieces:
            skipped += len(gs)
            continue
        n = int(piece[2:])
        accounts = book[n]
        gseq = [retain([(c,) if c else () for c in g["chars"]], mask) for g in gs]
        aseq = [retain(a["tokens"], mask) for a in accounts]
        grid = [[score(g, a) for a in aseq] for g in gseq]
        for i, g in enumerate(gs):
            num = g["ordinal"]
            key = f"{piece}/{g['j']}"
            row = dict(
                piece=piece,
                reader_id=key,
                account=f"{n}.{num}",
                piece_index=pi,
                group_index=g["j"],
                group_ordinal=num,
                carrier_groups=len(gs),
                carrier_accounts=len(accounts),
                retained_source=len(gseq[i]),
                prior_close_sample=f"{n}.{num}" in close_old,
            )
            rows.append(row)
            indices = [j for j, a in enumerate(accounts) if a["number"] == num]
            if not indices:
                row["flags"] = ["no_numbered_account"]
                continue
            j = max(indices, key=lambda x: grid[i][x][0])
            a = accounts[j]
            f = max(
                (k for k in range(len(accounts)) if k != j),
                key=lambda k: grid[i][k][0],
                default=None,
            )
            b = max(
                (k for k in range(len(gs)) if k != i),
                key=lambda k: grid[k][j][0],
                default=None,
            )
            similarity, path = grid[i][j]
            matched = [
                gseq[i][k][1][0]
                for op, u, v, _, _ in path
                if op in ("match", "swap")
                for k in range(u, v)
            ]
            row.update(
                score=float(similarity),
                matched=len(matched),
                distinct=len(set(matched)),
                retained_edition=len(aseq[j]),
                runner_account=None if f is None else f"{n}.{accounts[f]['number']}",
                runner_account_score=None if f is None else float(grid[i][f][0]),
                runner_group=None if b is None else gs[b]["j"],
                runner_group_score=None if b is None else float(grid[b][j][0]),
                page=a["page"],
                bbox=a["bbox"],
            )
            o = optical.get(key)
            orders = [s["order"] for s in g["slots"]]
            checks = [
                (
                    len(indices) != 1 or sum(h["ordinal"] == num for h in gs) != 1,
                    "duplicate_ordinal",
                ),
                (not a["direct"], "compound_heading"),
                (similarity < Fraction(4, 5), "score"),
                (len(matched) < 4 or len(set(matched)) < 3, "anchors"),
                (
                    f is not None and similarity - grid[i][f][0] < Fraction(15, 100),
                    "account_margin",
                ),
                (
                    b is not None and similarity - grid[b][j][0] < Fraction(15, 100),
                    "group_margin",
                ),
                (not a["parse_ok"], "unresolved_layout"),
                (not a["english"], "no_rendering"),
                (len(set(orders)) != len(orders), "duplicate_order"),
                (
                    not o
                    or any(not c[v] for c in o["cells"] for v in reader.VIEWS)
                    or any(s["placeholder"] or not s["glyph_id"] for s in g["slots"]),
                    "unpictured",
                ),
                (
                    o and any(h in old_images for h in o["sources"].values()),
                    "duplicate_old_strip",
                ),
            ]
            row["flags"] = [reason for bad, reason in checks if bad]
            details[key] = dict(
                g=g,
                a=a,
                archive={v: raw[v.title()] for v in reader.VIEWS},
                o=o,
                gs=gseq[i],
                bs=aseq[j],
                fs=aseq[f] if f is not None else [],
                rs=gseq[b] if b is not None else [],
                path=path,
            )
    eligible = [r for r in rows if not r["flags"]]
    by_surface = defaultdict(set)
    for r in eligible:
        for h in details[r["reader_id"]]["o"]["sources"].values():
            by_surface[h].add(r["reader_id"])
    for r in eligible:
        if any(
            len(by_surface[h]) > 1
            for h in details[r["reader_id"]]["o"]["sources"].values()
        ):
            r["flags"].append("duplicate_new_strip")
    return rows, details, skipped, mask


def draw_board(row, item, photos):
    """Private board of surviving non-calendar positions; no English in nomination."""
    gs = item["g"]["slots"]
    board = Image.new("RGB", (780, 455), "white")
    for i, (kind, (original, _, _)) in enumerate(photos.items()):
        marked = original.convert("RGB")
        draw = ImageDraw.Draw(marked)
        used = {k for k, _ in item["gs"]}
        for k, s in enumerate(gs):
            x, y, w, h = s["xywh"]
            if min(w, h) <= 0:
                continue
            if k not in used:
                draw.rectangle((x, y, x + w - 1, y + h - 1), fill="gray")
                continue
            draw.rectangle((x, y, x + w - 1, y + h - 1), outline="red", width=4)
        marked.thumbnail((380, 255))
        board.paste(marked, (390 * i, 200))
        for ix, (k, _) in enumerate(item["gs"]):
            x, y, w, h = gs[k]["xywh"]
            if min(w, h) <= 0:
                continue
            tile = original.crop((x, y, x + w, y + h))
            tile.thumbnail((min(68, 770 // max(1, len(used))), 90))
            board.paste(tile, (ix * min(70, 770 // max(1, len(used))), i * 95))
    board.save(WORK / (row["account"] + ".png"))
    names = ["gs", "bs", "fs", "rs"]
    (WORK / (row["account"] + ".source.json")).write_text(
        json.dumps(
            {k: [list(tokens) for _, tokens in item[k]] for k in names},
            ensure_ascii=False,
        )
    )


def reserve():
    OUT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    rows, d, skipped, mask = nominate()
    possible = [r for r in rows if not r["flags"]]
    keys = {s["glyph_id"] for r in possible for s in d[r["reader_id"]]["g"]["slots"]}
    lookup = defaultdict(set)
    for batch in pq.ParquetFile(src.BITS).iter_batches(
        columns=["glyph_id", "bits", "x", "y", "w", "h"],
        batch_size=4096,
        use_threads=False,
    ):
        for r in batch.to_pylist():
            if r["glyph_id"] in keys:
                lookup[tuple(r[k] for k in ("glyph_id", "x", "y", "w", "h"))].add(
                    H(r["bits"])
                )
    close = rank_rows(
        [
            r
            for r in rows
            if r["flags"] and r["flags"][0] in ("account_margin", "group_margin")
        ]
    )[:4]
    pngs = {}
    images = {}
    addresses = {}
    with ExitStack() as stack:
        archives = {
            v: stack.enter_context(src.photo_archive(v))
            for v in ("rubbing", "facsimile")
        }
        for row in possible + close:
            it = d[row["reader_id"]]
            photos = {}
            for v, z in archives.items():
                name = it["archive"][v]
                raw = z.read(name)
                photos[v] = (
                    Image.open(BytesIO(raw)).convert("L"),
                    H(raw),
                    f"{z.getinfo(name).CRC:08x}",
                )
            if not row["flags"]:
                result, reason = src.selected_pixels(row, it, photos, lookup)
                if reason:
                    row["flags"].append(reason)
                    continue
                record, payloads = result
                images[row["reader_id"]] = record
                pngs.update(payloads)
                addresses[row["reader_id"]] = dict(
                    english=it["a"]["english"], chinese=it["a"]["chinese"]
                )
            draw_board(row, it, photos)
    review = rank_rows([r for r in rows if not r["flags"]])[:32]
    selection = []
    for r in review:
        key = r["reader_id"]
        selection.append(
            dict(
                **r,
                source=images[key],
                canonical=d[key]["o"]["sources"],
                **addresses[key],
            )
        )
    src.dump(OUT / "sources.jsonl.gz", selection)
    src.dump(OUT / "decisions.jsonl.gz", rows)
    with ZipFile(OUT / "pixels.zip", "w") as bank:
        for h in sorted(
            {v["png_sha256"] for r in selection for v in r["source"].values()}
        ):
            bank.writestr(ZipInfo(h + ".png"), pngs[h])
    stats = dict(
        excluded_pieces=52,
        excluded_groups=skipped,
        remaining_pieces=len({r["piece"] for r in rows}),
        remaining_groups=len(rows),
        numbered_accounts=sum(
            {r["piece"]: r["carrier_accounts"] for r in rows}.values()
        ),
        eligible=sum(not r["flags"] for r in rows),
        review=len(review),
        review_pieces=len({r["piece"] for r in review}),
        near_miss_ids=[r["reader_id"] for r in close],
        near_miss_accounts=[r["account"] for r in close],
        prior_review_seen=sum(r["prior_close_sample"] for r in rows),
        reasons=Counter(r["flags"][0] if r["flags"] else "eligible" for r in rows),
        denied_graph_count=len(mask),
    )
    inputs = [
        PINS,
        PROTOCOL,
        Path(__file__),
        src.CORPUS,
        src.BITS,
        Path(src.__file__),
        reader.PUBLIC / "huadong.sources.jsonl.gz",
    ]
    receipt = dict(
        stats=stats,
        bindings={str(p.relative_to(ROOT)): H(p.read_bytes()) for p in inputs},
        files={
            n: H((OUT / n).read_bytes())
            for n in ("sources.jsonl.gz", "decisions.jsonl.gz", "pixels.zip")
        },
    )
    (OUT / "reservation.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(stats))


if __name__ == "__main__":
    reserve()
