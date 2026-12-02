"""Prepare the 58 registered pictured examples and fit the two final CPU writers.

From the repository root use python -m scripts.fit_grounded_ink_writer prepare
for a read-only cohort check, or fit to train/resume both arms serially.
"""

import argparse
from contextlib import contextmanager
import fcntl
import gzip
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import random
import re
import resource
import signal
import sys
from tempfile import NamedTemporaryFile
import time
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(ROOT))

DICTIONARY = ROOT / "datasets/ilm_etym/origin_sentences"
WIKI = ROOT / "datasets/ilm_etym/origin_revisions"
PARENT = ROOT / "models/paired_reason_revision"
MODEL = ROOT / "models/grounded_ink_writer"
WORK = ROOT / "artifacts/grounded_ink_writer/training"
FIT = ROOT / "references/evidence/grounded_ink_writer/fit.json"
PROTOCOL = ROOT / "references/grounded_ink_writer_protocol.md"

PINS = {
    PROTOCOL: "55f6db523de453517ebd904b27385c7729ea27c678fe8c26a43077c204d4a397",
    PARENT
    / "ordinary.safetensors": "33af909f6f47aeb31e7b5e2649805ab9b6390a75cdaa30437149db3c96e937c9",
    PARENT
    / "atlas.zip": "13e1dcb9c5134df6156546d00d90f8eee9e94b1bfb42b995315ad6ed3f8c6d60",
    DICTIONARY
    / "pages.json": "e8d862ae908ffc4f6bba8e73cf31d300bf719821dcb98b06d1440aefcfbfda88",
    DICTIONARY
    / "reviews.json": "5420ea56e18dacbd5ebb7b649a53934f586e75f56e317eb1b9b97abb09b85a9b",
    DICTIONARY
    / "training_pngs.zip": "35ec067124e21f397ac24ff121e5890f596d02bdd788bb8e5d31b90eab6a6829",
    WIKI
    / "en_wikisplit.jsonl.gz": "33ea3eb2ea3b97bb081c75d973fc62aaa32b0a553ef6fa2e9e5e20763afdd112",
    WIKI
    / "qualification.json": "e5fed00a3922dad4caba2a463a96507ea38230c66ad8927611b6ed868878f6e6",
}
SEED = 261229
EPOCHS = 24
BATCH = 4
RATE = 0.001
ARMS = {"ordinary": 0.0, "witnessed": 0.25}
SECONDS = 1800
RSS_LIMIT = 4 << 30


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def json_bytes(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()


def load_training():
    """Return ordered examples of native word bytes, region IDs, two groups and optional masks."""
    from ilm.visual_lm.natural_reason import picture, read_runs
    from scripts.audit_optical_spelling import groups, render, unpack
    from scripts.natural_reason_data import QUESTION, runs, word

    for path, expected in PINS.items():
        require(digest(path) == expected, f"Changed registered input: {path}")

    pages = read(DICTIONARY / "pages.json")
    reviews = read(DICTIONARY / "reviews.json")
    examples = []
    with ZipFile(DICTIONARY / "training_pngs.zip") as archive:
        question = sum(read_runs(unpack(archive.read("question.png"))), [])
        require(question == runs(QUESTION), "Question readback mismatch")
        for page, review in zip(pages, reviews, strict=True):
            index = page["index"]
            text = page["source"]
            require(
                review["index"] == index
                and sha256(text.encode()).hexdigest()
                == page["source_sha"]
                == review["source_sha"],
                "Dictionary locator mismatch",
            )
            if not review["reviewer_accepted"]:
                continue
            images = review["images"]
            name = f"{index:03d}"
            p = archive.read(f"{name}/page.png")
            t = archive.read(f"{name}/target.png")
            require(
                sha256(p).hexdigest() == images["page_sha256"]
                and sha256(t).hexdigest() == images["target_sha256"],
                f"Wrong dictionary PNG: {name}",
            )
            lines = read_runs(unpack(p))
            head, body = lines[0], sum(lines[1:], [])
            # A witness can begin or end inside a punctuated word. Use the
            # actual overlapping occurrences, including repeated words by address.
            spans = [m for m in re.finditer(r"\S+", text) if word(m.group())]
            require(
                head == runs(page["head"]) and body == [word(m.group()) for m in spans],
                f"Word-address mismatch: {name}",
            )
            target = groups(unpack(t))
            require(
                target == [runs(s) for s in review["sentences"]],
                f"Target readback mismatch: {name}",
            )
            masks = []
            for (start, end), quote in zip(
                review["evidence_offsets"], review["evidence"], strict=True
            ):
                require(
                    0 <= start < end <= len(text) and text[start:end] == quote,
                    f"Invalid witness: {name}",
                )
                selected = [m.start() < end and start < m.end() for m in spans]
                require(any(selected), f"Empty optical witness: {name}")
                masks.append([False] * len(head) + selected + [False] * len(question))
            require(
                len(masks) == len(target) == 2 and all(target), f"Invalid pair: {name}"
            )
            examples.append(
                dict(
                    id=f"dictionary/{name}",
                    src=head + body + question,
                    regions=[1] * len(head) + [2] * len(body) + [3] * len(question),
                    groups=target,
                    witnesses=masks,
                )
            )
    require(len(examples) == 46, "Expected 46 accepted dictionary pairs")

    decisions = read(WIKI / "qualification.json")["rows"]
    require(
        len(decisions) == 24
        and all(row["index"] == i for i, row in enumerate(decisions)),
        "Invalid WikiSplit qualification",
    )
    with gzip.open(WIKI / "en_wikisplit.jsonl.gz", "rt", encoding="utf8") as stream:
        for verdict in decisions:
            record = json.loads(next(stream))
            require(record["order"] == verdict["order"], "Wrong WikiSplit family")
            if not verdict["admitted"]:
                continue
            require(
                all(verdict[k] for k in ("naming_clear", "preserved", "grammar_both")),
                "Incomplete WikiSplit acceptance",
            )
            body = runs(record["source"])
            target = [runs(s) for s in record["target"]]
            require(
                len(target) == 2 and all(target) and body, "Empty WikiSplit example"
            )
            # The released WikiSplit pairs have no headword. Give only the
            # attested body and shared pictured question; invent no title.
            source_png = BytesIO()
            picture(body).save(source_png, format="PNG", compress_level=1)
            body_read = sum(read_runs(unpack(source_png.getvalue())), [])
            target_read = groups(unpack(render(target)))
            require(
                body_read == body and target_read == target,
                "WikiSplit PNG roundtrip failed",
            )
            examples.append(
                dict(
                    id=f"wikisplit/{record['release_row']}",
                    src=body_read + question,
                    regions=[2] * len(body_read) + [3] * len(question),
                    groups=target_read,
                    witnesses=None,
                )
            )
    require(
        len({r["id"] for r in examples}) == len(examples) == 58, "Wrong training cohort"
    )
    return examples


def cohort_receipt(rows):
    # Lengths and nested boundaries affect the hash even for identical concatenated ink.
    def words_hash(words):
        h = sha256()
        for w in words:
            h.update(len(w).to_bytes(8, "big"))
            h.update(w)
        return h.hexdigest()

    ledger = [
        dict(
            id=r["id"],
            source=words_hash(r["src"]),
            regions=sha256(bytes(r["regions"])).hexdigest(),
            groups=[words_hash(g) for g in r["groups"]],
            witnesses=None
            if r["witnesses"] is None
            else [sha256(bytes(mask)).hexdigest() for mask in r["witnesses"]],
        )
        for r in rows
    ]
    return dict(
        sha256=sha256(json_bytes(ledger)).hexdigest(),
        rows=ledger,
        examples=len(rows),
        annotated=sum(r["witnesses"] is not None for r in rows),
        target_words=sum(len(g) for r in rows for g in r["groups"]),
    )


def shuffled_epochs(rows):
    rng = random.Random(SEED)
    result = []
    for _ in range(EPOCHS):
        indices = list(range(len(rows)))
        rng.shuffle(indices)
        result.append(indices)
    return result


def atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as tmp:
        name = Path(tmp.name)
    try:
        writer(name)
        with name.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(name, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        name.unlink(missing_ok=True)


def store(path, data):
    atomic(
        path,
        lambda tmp: tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n"),
    )


def peak_rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


@contextmanager
def resource_budget():
    """One active-time budget across arms and restarts, excluding offline downtime.

    Reserve the next ten seconds before using them. A hard kill charges at most
    that extra interval. Normal exits and TERM record actual elapsed time.
    """
    path = WORK / "usage.json"
    prev = read(path) if path.exists() else {}
    used = prev.get("charged_seconds", 0.0)
    peak = prev.get("peak_rss_bytes", 0)
    first = prev.get("first_launch_unix", time.time())
    start = time.monotonic()
    lease = used

    def usage():
        return dict(
            charged_seconds=used + time.monotonic() - start,
            peak_rss_bytes=max(peak, peak_rss()),
            first_launch_unix=first,
            elapsed_including_downtime=time.time() - first,
        )

    def check(*_):
        nonlocal lease
        now = usage()
        if now["charged_seconds"] >= SECONDS:
            raise TimeoutError("The combined 30-minute fitting budget is exhausted")
        if now["peak_rss_bytes"] > RSS_LIMIT:
            raise MemoryError("The 4 GiB RSS budget was exceeded")
        if now["charged_seconds"] + 2 >= lease and lease < SECONDS:
            lease = min(SECONDS, now["charged_seconds"] + 10)
            store(path, dict(now, charged_seconds=lease, active=True))

    def terminate(*_):
        raise SystemExit("Fit interrupted. Resume from the latest completed epoch.")

    prior_alarm = signal.signal(signal.SIGALRM, check)
    prior_term = signal.signal(signal.SIGTERM, terminate)
    try:
        check()
        signal.setitimer(signal.ITIMER_REAL, 0.5, 0.5)
        yield usage
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, prior_alarm)
        signal.signal(signal.SIGTERM, prior_term)
        store(path, dict(usage(), active=False))


def state_hash(state):
    import torch

    h = sha256()
    for name, tensor in sorted(state.items()):
        h.update(json_bytes([name, list(tensor.shape), str(tensor.dtype)]))
        h.update(
            tensor.detach()
            .cpu()
            .contiguous()
            .reshape(-1)
            .view(torch.uint8)
            .numpy()
            .tobytes()
        )
    return h.hexdigest()


def seed_all():
    import numpy as np
    import torch

    random.seed(SEED)
    np.random.seed(SEED)
    torch.random.default_generator.manual_seed(SEED)


def rng_state():
    import numpy as np
    import torch

    kind, keys, pos, has_gauss, cached = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=(kind, keys.tolist(), pos, has_gauss, cached),
        torch=torch.get_rng_state(),
    )


def restore_rng(saved):
    import numpy as np
    import torch

    random.setstate(saved["python"])
    np.random.set_state(saved["numpy"])
    torch.set_rng_state(saved["torch"])


def json_stat(value):
    """Detach model statistics immediately so a receipt never retains an autograd graph."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(k): json_stat(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_stat(v) for v in value]
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def train_arm(build_writer, arm, rows, epochs, binding, expected_init):
    import torch
    from safetensors.torch import load_file, save_file

    seed_all()
    net = build_writer().cpu().train()
    initial = state_hash(net.state_dict())
    require(
        expected_init is None or initial == expected_init,
        "Matched initial weights differ",
    )
    opt = torch.optim.AdamW(net.parameters(), lr=RATE, weight_decay=0.01, foreach=False)
    checkpoint = WORK / (arm + ".pt")
    dest = MODEL / (arm + ".safetensors")
    history = []
    if checkpoint.exists():
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
        require(
            (ck["arm"], ck["binding"], ck["initial"]) == (arm, binding, initial),
            "Incompatible resume checkpoint",
        )
        history = ck["history"]
        require(
            0 < ck["epoch"] == len(history) <= EPOCHS
            and [entry["epoch"] for entry in history]
            == list(range(1, len(history) + 1)),
            "Incomplete epoch history",
        )
        net.load_state_dict(ck["model"], strict=True)
        opt.load_state_dict(ck["optimizer"])
        restore_rng(ck["rng"])
        del ck
    if dest.exists() and len(history) != EPOCHS:
        raise FileExistsError(
            f"Existing final weights lack their terminal checkpoint: {dest}"
        )

    weight = ARMS[arm]
    data = rows if weight else [dict(row, witnesses=None) for row in rows]
    for e in range(len(history), EPOCHS):
        epoch_start = time.monotonic()
        ids = epochs[e]
        steps = []
        for i in range(0, len(ids), BATCH):
            batch = [data[j] for j in ids[i : i + BATCH]]
            opt.zero_grad(set_to_none=True)
            loss, stats = net.loss(batch, witness_weight=weight)
            require(
                loss.ndim == 0 and bool(torch.isfinite(loss)),
                "Non-finite or nonscalar loss",
            )
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            steps.append(
                dict(
                    examples=len(batch),
                    loss=loss.detach().item(),
                    grad_norm_before_clip=float(norm),
                    stats=json_stat(stats),
                )
            )
            del loss, stats
        epoch = dict(
            epoch=e + 1,
            examples=len(ids),
            order_sha256=sha256(json_bytes(ids)).hexdigest(),
            seconds=time.monotonic() - epoch_start,
            peak_rss_bytes=peak_rss(),
            batches=steps,
        )
        history.append(epoch)
        atomic(
            checkpoint,
            lambda tmp: torch.save(
                dict(
                    arm=arm,
                    binding=binding,
                    initial=initial,
                    epoch=e + 1,
                    history=history,
                    model=net.state_dict(),
                    optimizer=opt.state_dict(),
                    rng=rng_state(),
                ),
                tmp,
            ),
        )
        print(
            f"{arm} epoch {e+1}/{EPOCHS}, {len(steps)} updates, {epoch['seconds']:.2f}s",
            flush=True,
        )

    final = {
        k: v.detach().cpu().contiguous().clone() for k, v in net.state_dict().items()
    }
    surface = state_hash(final)
    if not dest.exists():
        atomic(dest, lambda tmp: save_file(final, str(tmp)))
    require(
        state_hash(load_file(str(dest), device="cpu")) == surface,
        "Final safetensors mismatch",
    )
    return dict(
        initial=initial,
        state_sha256=surface,
        weights=digest(dest),
        parameters=sum(p.numel() for p in net.parameters()),
        trainable_parameters=sum(
            p.numel() for p in net.parameters() if p.requires_grad
        ),
        examples=sum(e["examples"] for e in history),
        updates=sum(len(e["batches"]) for e in history),
        epochs=history,
        checkpoint_sha256=digest(checkpoint),
        witness_weight=weight,
    )


def code_dependencies():
    """Bind the imported project implementation, including the real model's helper modules."""
    result = {}
    paths = {Path(__file__).resolve()}
    for name, module in list(sys.modules.items()):
        if name.startswith(("ilm.", "scripts.")) and getattr(module, "__file__", None):
            paths.add(Path(module.__file__).resolve())
    for path in sorted(paths):
        if path.is_relative_to(ROOT) and path.is_file() and path.suffix == ".py":
            result[str(path.relative_to(ROOT))] = digest(path)
    return result


def fit():
    import torch
    from importlib.metadata import version

    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if FIT.exists():
            old = read(FIT)
            require(
                old["protocol"] == digest(PROTOCOL)
                and set(old["arms"]) == set(ARMS)
                and all(
                    a["weights"] == digest(MODEL / (k + ".safetensors"))
                    and a["examples"] == EPOCHS * 58
                    and a["updates"] == EPOCHS * 15
                    for k, a in old["arms"].items()
                ),
                "Final receipt or model mismatch",
            )
            print("Both final checkpoints are already sealed.", flush=True)
            return
        with resource_budget() as usage:
            from ilm.visual_lm.grounded_ink import build_writer

            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
            torch.use_deterministic_algorithms(True)
            begin = time.monotonic()
            rows = load_training()
            cohort = cohort_receipt(rows)
            epochs = shuffled_epochs(rows)
            prepare_seconds = time.monotonic() - begin
            settings = dict(
                seed=SEED,
                epochs=EPOCHS,
                batch=BATCH,
                learning_rate=RATE,
                weight_decay=0.01,
                optimizer="AdamW",
                grad_norm_ceiling=1,
                witness_weights=ARMS,
                combined_budget_seconds=SECONDS,
                rss_limit_bytes=RSS_LIMIT,
            )
            deps = code_dependencies()
            software = {
                p: version(p)
                for p in ("torch", "safetensors", "numpy", "Pillow", "fonttools")
            }
            software["python"] = sys.version
            registered = dict(
                settings=settings,
                source_files=deps,
                files={str(p.relative_to(ROOT)): v for p, v in PINS.items()},
                software=software,
                cohort=cohort["sha256"],
                orders_sha256=sha256(json_bytes(epochs)).hexdigest(),
            )
            binding = sha256(json_bytes(registered)).hexdigest()
            expected = None
            arms = {}
            for arm in ARMS:
                arms[arm] = train_arm(
                    build_writer, arm, rows, epochs, binding, expected
                )
                expected = arms[arm]["initial"]
            require(
                all(
                    a["examples"] == 1392 and a["updates"] == 360 for a in arms.values()
                ),
                "Incomplete registered schedule",
            )
            first, second = (arms[a]["epochs"] for a in ARMS)
            require(
                [e["order_sha256"] for e in first]
                == [e["order_sha256"] for e in second],
                "Arms saw different training orders",
            )
            store(
                FIT,
                dict(
                    status="complete",
                    protocol=digest(PROTOCOL),
                    binding=binding,
                    **registered,
                    cohort_ledger=cohort,
                    arms=arms,
                    prepare_seconds_this_invocation=prepare_seconds,
                    costs=usage(),
                    cpu_affinity=sorted(os.sched_getaffinity(0)),
                    nice=os.getpriority(os.PRIO_PROCESS, 0),
                    torch_threads=torch.get_num_threads(),
                    torch_interop_threads=torch.get_num_interop_threads(),
                ),
            )
            print(f"Sealed {FIT}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("prepare", "fit"))
    phase = p.parse_args().phase
    for v in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[v] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    os.setpriority(os.PRIO_PROCESS, 0, max(10, os.getpriority(os.PRIO_PROCESS, 0)))
    if phase == "prepare":
        cohort = cohort_receipt(load_training())
        print(json.dumps({k: v for k, v in cohort.items() if k != "rows"}, indent=2))
    else:
        fit()


if __name__ == "__main__":
    main()
