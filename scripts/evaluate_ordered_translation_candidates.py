"""Evaluate counted native English block proposals on a component-excluded FIT subset."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import gzip
import json
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import monotonic, process_time
from zipfile import ZipFile

import numpy as np
import torch

from ilm.visual_lm.ordered_block_translation import BlockTranslator, DIM, LIMIT
from scripts.etym import visual_translation_partition as partition
from scripts.freeze_visual_usage import digest
from scripts.write_visual_usage import ROOT, motor, png

MODEL = ROOT / "models/visual_block_translation"
DEST = ROOT / "references/evidence/ordered_translation_candidates"
PROTO = ROOT / "references/ordered_translation_candidates_protocol.md"
ARMS = ("neural", "joined", "counts")
FALLBACK = 0.25


@dataclass(frozen=True, slots=True)
class Row:
    id: str
    domain: str
    component: str
    zh: tuple
    en: bytes


def split_rows(rt):
    rows = [
        Row(
            r.id,
            r.domain,
            r.component,
            rt.inventory.ids_of(r.zh),
            bytes(rt.index[k] for k in r.en),
        )
        for r in partition.train()
    ]
    if len(rows) != 59898 or len({r.id for r in rows}) != len(rows):
        raise ValueError("Incomplete original FIT roster")
    queries = []
    components = set()
    for domain in ("tatoeba", "kaikki"):
        indices = sorted(
            (i for i, r in enumerate(rows) if r.domain == domain),
            key=lambda i: (
                sha256(("ordered-candidate-fit-v1|" + rows[i].id).encode()).digest(),
                i,
            ),
        )
        kept = 0
        for i in indices:
            if rows[i].component not in components:
                queries.append(i)
                components.add(rows[i].component)
                kept += 1
                if kept == 32:
                    break
        if kept != 32:
            raise ValueError("Insufficient distinct FIT components")
    chosen = [rows[i] for i in sorted(queries)]
    src = {r.zh for r in chosen}
    target = {r.en for r in chosen}
    reasons = Counter()
    support = []
    for r in rows:
        why = [
            k
            for k, yes in (
                ("component", r.component in components),
                ("source", r.zh in src),
                ("target", r.en in target),
            )
            if yes
        ]
        reasons["+".join(why) or "retained"] += 1
        if not why:
            support.append(r.en)
    if len(components) != 64 or any(t in target for t in support):
        raise ValueError("Count holdout failed")
    return chosen, support, reasons


def chunks(word):
    ended = word + b"\x00"
    return [ended[j : j + 4] for j in range(0, len(ended), 4)]


class Counts:
    def __init__(self, support, classes):
        self.by_context = defaultdict(Counter)
        events = np.ones(classes, np.int64)
        n = 0
        for word in support:
            events += np.bincount(
                np.frombuffer(word + b"\x00", dtype=np.uint8), minlength=classes
            )
            for j, path in enumerate(chunks(word)):
                start = j * 4
                self.by_context[b""][path] += 1
                for size in (1, 2, 4):
                    if start >= size:
                        self.by_context[word[start - size : start]][path] += 1
                n += 1
        self.prior = np.broadcast_to(events / events.sum(), (4, classes))
        self.info = dict(
            rows=len(support),
            blocks=n,
            contexts=len(self.by_context),
            context_path_entries=sum(map(len, self.by_context.values())),
            paths=len(self.by_context[b""]),
            valid_events=int(events.sum()) - classes,
        )

    @lru_cache(maxsize=8192)
    def lookup(self, suffix):
        for size in (4, 2, 1, 0):
            if len(suffix) < size:
                continue
            context = suffix[-size:] if size else b""
            freq = self.by_context.get(context)
            if freq:
                pairs = sorted(freq.items(), key=lambda pair: (-pair[1], pair[0]))[:64]
                paths, weights = zip(*pairs)
                counts = np.array(weights, np.int64)
                return size, paths, counts
        raise ValueError("Empty count support")


def path_prob(prob, path):
    return float(np.prod([prob[j, k] for j, k in enumerate(path)]))


class Law:
    def __init__(self, fallback, paths=(), weights=(), share=1.0):
        self.base = fallback
        self.paths = paths
        self.weights = np.asarray(weights, np.float64)
        self.share = share

    def mass(self, path):
        return self.share * path_prob(self.base, path) + sum(
            w for p, w in zip(self.paths, self.weights) if p == path
        )

    def greedy(self):
        """Marginalize every canonical completion of this prefix to the next event."""
        prefix = b""
        tail = self.share
        for j, slot in enumerate(self.base):
            scores = tail * slot
            for p, w in zip(self.paths, self.weights):
                if len(p) > j and p.startswith(prefix):
                    scores[p[j]] += w
            choice = int(scores.argmax())
            prefix += bytes([choice])
            if choice == 0:
                break
            tail *= slot[choice]
        return prefix


def laws(paths, counts, base, prior):
    weight = counts / counts.sum()
    joint = weight * np.array([path_prob(base, p) for p in paths])
    return dict(
        neural=Law(base),
        joined=Law(base, paths, (1 - FALLBACK) * joint / joint.sum(), FALLBACK),
        counts=Law(prior, paths, (1 - FALLBACK) * weight, FALLBACK),
    )


class History:
    def __init__(self, rt, state):
        self.rt = rt
        self.state = state
        self.codes = rt.features.new_empty((1, 0, DIM))
        self.drawn = b""

    def probabilities(self):
        code = self.rt._next(self.state, self.codes)
        logits = self.rt.codec.logits(code).numpy().astype(np.float64)
        weights = np.exp(logits - logits.max(-1, keepdims=True))
        return weights / weights.sum(-1, keepdims=True)

    def append(self, path):
        if len(path) != 4 or 0 in path:
            raise ValueError("Only a complete nonterminal block can enter history")
        ids = torch.as_tensor(list(path))
        vector = self.rt.codec.codes(self.rt.features, ids)
        self.codes = torch.cat((self.codes, vector.reshape(1, 1, DIM)), 1)
        self.drawn += path


def gold_pass(rt, state, table, word):
    hist = History(rt, state)
    blocks = []
    for target in chunks(word):
        size, paths, counts = table.lookup(hist.drawn[-4:])
        base = hist.probabilities()
        arms = laws(paths, counts, base, table.prior)
        blocks.append(
            dict(
                target=list(target),
                suffix_length=size,
                candidates=len(paths),
                shortlist_occurrences=int(counts.sum()),
                reachable=target in paths,
                target_support_count=int(counts[paths.index(target)])
                if target in paths
                else 0,
                arms={
                    k: dict(
                        probability=float(law.mass(target)), choice=list(law.greedy())
                    )
                    for k, law in arms.items()
                },
            )
        )
        if target[-1] != 0:
            hist.append(target)
    return blocks


def free(rt, state, table, arm):
    history = History(rt, state)
    while True:
        _, paths, counts = table.lookup(history.drawn[-4:])
        if arm == "counts":
            choice = Law(
                table.prior, paths, (1 - FALLBACK) * counts / counts.sum(), FALLBACK
            ).greedy()
        elif arm == "neural":
            choice = Law(history.probabilities()).greedy()
        else:
            choice = laws(paths, counts, history.probabilities(), table.prior)[
                arm
            ].greedy()
        if len(history.drawn) == LIMIT:
            return history.drawn, "eos" if choice[0] == 0 else "cap"
        if choice[-1] == 0:
            return history.drawn + choice[:-1], "eos"
        history.append(choice)


def aggregate(blocks):
    n = len(blocks)
    events = sum(len(b["target"]) for b in blocks)
    r = dict(
        blocks=n, events=events, reachable=sum(b["reachable"] for b in blocks), arms={}
    )
    for arm in ARMS:
        loss = sum(-np.log(b["arms"][arm]["probability"]) for b in blocks)
        r["arms"][arm] = dict(
            exact=sum(b["arms"][arm]["choice"] == b["target"] for b in blocks),
            nats_per_block=float(loss / n),
            nats_per_event=float(loss / events),
        )
    return r


def summarize(rows):
    flat = [b for r in rows for b in r["blocks"]]
    summary = dict(
        opening=aggregate([r["blocks"][0] for r in rows]),
        all=aggregate(flat),
        all_blocks_reachable=sum(
            all(b["reachable"] for b in r["blocks"]) for r in rows
        ),
        by_suffix={},
        free={},
        paired={},
        first_whole={},
        first_block={},
    )
    for size in (4, 2, 1, 0):
        subset = [b for b in flat if b["suffix_length"] == size]
        summary["by_suffix"][size] = (
            aggregate(subset) if subset else dict(blocks=0, reachable=0)
        )
    for arm in ARMS:
        summary["free"][arm] = dict(
            exact=sum(r["free"][arm]["exact"] for r in rows),
            stops=dict(Counter(r["free"][arm]["stop"] for r in rows)),
            distinct_outputs=len({r["free"][arm]["png"] for r in rows}),
        )
    for other in ("neural", "counts"):
        transitions = Counter(dict(both=0, gain=0, loss=0, neither=0))
        first = {"gain": None, "loss": None}
        for row in rows:
            a, c = row["free"]["joined"]["exact"], row["free"][other]["exact"]
            key = "both" if a and c else "gain" if a else "loss" if c else "neither"
            transitions[key] += 1
            if key in first and first[key] is None:
                first[key] = row["id"]
        summary["paired"][other] = dict(transitions)
        summary["first_whole"][other] = first
    for label, want in (("gain", (True, False)), ("loss", (False, True))):
        summary["first_block"][label] = next(
            (
                dict(id=r["id"], block_index=i)
                for r in rows
                for i, b in enumerate(r["blocks"])
                if tuple(
                    b["arms"][k]["choice"] == b["target"] for k in ("joined", "neural")
                )
                == want
            ),
            None,
        )
    return summary


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if len(os.sched_getaffinity(0)) != 1:
        raise ValueError("Pin this diagnostic to one CPU core")
    start, cpu = monotonic(), process_time()
    pins = {
        str(p.relative_to(ROOT)): digest(p)
        for p in (
            PROTO,
            Path(__file__).resolve(),
            partition.RECEIPT,
            MODEL / "fit.json",
        )
    }
    terminal = read_json(MODEL / "fit.json")
    if (
        pins[str((MODEL / "fit.json").relative_to(ROOT))]
        != "9b9423b66f1365f753add90e38d1b3d1b4353227ff4853b8a88371d76484688e"
    ):
        raise ValueError("Wrong terminal model")
    for fname, h in terminal["files"].items():
        if digest(MODEL / fname) != h:
            raise ValueError("Changed model release")
    if DEST.exists():
        raise FileExistsError("Existing diagnostic release")
    rt = BlockTranslator.load(MODEL)
    chosen, support, reasons = split_rows(rt)
    table = Counts(support, len(rt.labels))
    prep = monotonic() - start
    del support
    rows = []
    unique = set()
    with TemporaryDirectory(dir=DEST.parent) as tmp:
        stage = Path(tmp) / "evidence"
        stage.mkdir()
        with ZipFile(stage / "pixels.zip", "w") as imgs:

            def put(raw):
                h = sha256(raw).hexdigest()
                if h not in unique:
                    imgs.writestr(h + ".png", raw)
                    unique.add(h)
                return h

            for row in chosen:
                raw = png(
                    motor.image_from_ink(
                        [rt.inventory.blobs[i - motor.OFFSET] for i in row.zh]
                    )
                )
                state = rt.condition(raw)
                free_rows = {}
                for arm in ARMS:
                    stream, stop = free(rt, state, table, arm)
                    picture = rt._draw(stream)
                    if arm == "neural":
                        normal = rt.generate(raw)
                        if (normal["png"], normal["stop"], normal["length"]) != (
                            picture,
                            stop,
                            len(stream),
                        ):
                            raise ValueError(
                                "Base decision differs from original free motor"
                            )
                    free_rows[arm] = dict(
                        png=put(picture),
                        length=len(stream),
                        stop=stop,
                        exact=stream == row.en and stop == "eos",
                    )
                rows.append(
                    dict(
                        id=row.id,
                        component=row.component,
                        domain=row.domain,
                        source=put(raw),
                        target=put(rt._draw(row.en)),
                        free=free_rows,
                        blocks=gold_pass(rt, state, table, row.en),
                    )
                )
        report = summarize(rows)
        with gzip.GzipFile(str(stage / "cases.jsonl.gz"), "wb", mtime=0) as f:
            for r in rows:
                f.write(
                    (
                        json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n"
                    ).encode()
                )
        result = dict(
            pins=pins,
            selection=[r.id for r in chosen],
            exclusion_intersections=dict(reasons),
            count_table=table.info,
            summary=report,
            preparation_seconds=prep,
            wall_seconds=monotonic() - start,
            cpu_seconds=process_time() - cpu,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            affinity=sorted(os.sched_getaffinity(0)),
            torch_threads=torch.get_num_threads(),
            image_count=len(unique),
            files={p.name: digest(p) for p in stage.iterdir()},
        )
        (stage / "result.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        stage.rename(DEST)
    print(json.dumps(result, indent=2))


def read_json(path):
    return json.loads(path.read_bytes())


if __name__ == "__main__":
    run()
