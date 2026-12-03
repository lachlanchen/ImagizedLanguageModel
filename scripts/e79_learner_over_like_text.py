"""E79 (references/learner_over_like_text_protocol.md): the learner over the training lines of a like-text split,
scored frozen on its held-out lines at every doubling of the text read. One CPU thread. Resumable: kill it at any
moment and give the same command again.

The data folder is one written by scripts/gpu/prepare_like_text.py (train_tokens.npy, dev_tokens.npy,
test_tokens.npy, manifest.json). Needs numpy, numba and this repository's ilm/mixer.py; nothing else.

  admit     the bytes a run would need; allocates nothing
      python3 scripts/e79_learner_over_like_text.py admit --data runs/e66b_B/data --bits 24 --recipe e78r
  run       the pass (start it, or go on with it)
      python3 -W ignore scripts/e79_learner_over_like_text.py run --data runs/e66b_B/data --also runs/e66b_A/data --out runs/e79_24 --bits 24 --recipe e78r --max-gb 16
  replay    a kept state read again: the same bits as were saved, or it says how many differ
      python3 -W ignore scripts/e79_learner_over_like_text.py replay --out runs/e79_24 --at 16777216
  write     what the learner at a kept state writes after the beginning of a held-out stretch
      python3 -W ignore scripts/e79_learner_over_like_text.py write --out runs/e79_24 --at 16777216 --begin 0 --prefix 32 --tokens 64
  assemble  the registered reading of one or two finished runs (and of E66b's logs, when they exist)
      python3 scripts/e79_learner_over_like_text.py assemble --runs runs/e79_24 runs/e79_25 [--e66b-b runs/e66b_B] [--e66b-a runs/e66b_A]

In the run folder:
  run.json            what this run is bound to: data and code digests, the learner's settings, the evaluation points, the bytes admitted
  states/at_<t>/      the learner after t training tokens, kept (ilm.mixer.Mixer.save plus progress.json)
  states/roll_<t>/    the last state between two evaluations (only the newest is kept)
  evals/at_<t>.npz    bits the frozen learner gave each development and test token after t training tokens (float32)
  measurements.jsonl  one line an evaluation
  train_bits.f32      pre-update bits for each training token after prefix initialization (float32, raw)
  evals/at_<t>.json   committed measurement and checksum of its arrays
  invocations/*.json  exposure, CPU and wall accounting for each start
  log.txt, finished.json
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"  # one CPU thread; set before numpy and numba are loaded

import argparse  # noqa: E402
import fcntl  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PROTOCOL = "references/learner_over_like_text_protocol.md"
EVID = ROOT / "references/evidence/e79_learner_over_like_text"
FIRST = 6477372  # the signs' code and the field's starting vectors are built from the first training tokens only (as E66b's memory)
SAME = [(0, ()), (0, (1,)), (0, (1, 2))]
OPENING = [((0,), ()), ((0,), (1,)), ((0, 1), ()), ((0, 1), (1,)), ((0,), (1, 2))]
VIEWS = dict(orders=(1, 2, 3, 4, 5), skips=[(2,), (3,), (2, 3), (1, 3)], recent=8, recent_with_last=8, page=SAME, stretch=SAME, opening=OPENING)  # E64's views and E70's of how the passage began
MODEL = dict(high=2, match_min=4, stretch_len=4096, compact=2, bag=16, bag_bits=24, bag_passage=True)  # E74's learner: compact cells with admission, the passage superposed
FIELD = dict(field_scales=(0.5, 0.9, 0.98, 0.995), field_rate=0.1, field_gate_depth=0, field_learn=16, field_vector_rate=0.01, field_sign_gain=True)  # the field as E76 decided
RECIPES = dict(  # which of them is run is fixed by the registered rules of E77 and E78 (see the protocol)
    e76={},  # neither rule met
    e77=dict(field_pairs=18),  # E77.1 holds, E78.1 fails
    e78=dict(field_pairs=18, field_scale_vectors=True),  # E77.1 and E78.1 hold, E78.3 fails
    e78r=dict(field_pairs=18, field_scale_vectors=True, field_reset=True),  # E77.1, E78.1 and E78.3 hold
    e76s=dict(field_scale_vectors=True),  # E77.1 fails, E78.1 holds, E78.3 fails
    e76sr=dict(field_scale_vectors=True, field_reset=True),  # E77.1 fails, E78.1 and E78.3 hold
)
DIM, STEP, SAVE_EVERY, FIRST_DOUBLING, BLOCK = 256, 1 << 20, 1 << 24, 20, 512
KEPT = ("si", "su", "cur", "curw", "last_member", "mtab", "curp", "mvec", "mstate", "fstate")  # where the learner stands in its text: put back after a frozen read
NETWORK_OPERATIONS = ROOT / "references/evidence/minimind_baseline/operations_per_token.json"


def layout(table):
    """E68's layout: four times the cells for the views of the last 2 to 5 signs, a fourth for every view that joins a mark with the last signs."""
    order = (table["offs"] > 0).sum(1)
    with_mark = (table["auxc"] < 0).any(1) & (order > 0)
    return [2 if (table["chain"][i] == 1 and order[i] >= 2) else (-2 if with_mark[i] else 0) for i in range(len(order))]


def build(train, signs, line_end, bits, recipe, dim, pairs_bits):
    from ilm import mixer

    first = np.asarray(train[: min(len(train), FIRST)], np.int64)
    counts = np.bincount(first, minlength=signs)
    table = mixer.views(**VIEWS)
    extra = dict(RECIPES[recipe])
    if "field_pairs" in extra:
        extra["field_pairs"] = pairs_bits
    m = mixer.Mixer(mixer.tree_by_likeness(counts, mixer.neighbour_vectors(first, signs)), table, content=mixer.content_signs(counts), page_sign=line_end,
                    bits=bits, more_bits=layout(table), **MODEL, field_vectors=mixer.neighbour_vectors(first, signs, dim=dim), **FIELD, **extra)
    return m, counts


def state_arrays(m):
    return [(k, getattr(m, k)) for k in m.STATE] + [("fvec", m.fvec)]  # the signs' vectors are learned too and are saved with the shape


def state_bytes(m):
    return int(sum(a.nbytes for _, a in state_arrays(m)))


def digest(m):
    """One digest of everything the learner has learned and of where it stands."""
    h = hashlib.blake2b(digest_size=16)
    for k, a in state_arrays(m):
        a = np.ascontiguousarray(a)
        h.update(f"{k}:{a.dtype}:{a.shape};".encode())
        view = a.reshape(-1).view(np.uint8)
        for i in range(0, len(view), 1 << 26):
            h.update(view[i : i + (1 << 26)])
    return h.hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def operations_per_token(m, counts):
    """Arithmetic on one token, counted as scripts/operations_per_token.py counts it (a multiply-add, a comparison, a table read or a hash step is one
    operation; an upper count), from this learner's own shape. For E74's learner it gives that script's number."""
    table, tree = m.table, m.tree
    V = len(table["chain"])
    bag = int(m.config.get("bag", 0))
    scales, width = len(m.fdec), m.fvec.shape[1]
    field = scales > 0
    NI = V + 3 + (4 if bag else 0) + (1 if field else 0)
    p = counts / counts.sum()
    questions = float((p * tree["length"]).sum())
    ctx = float(((table["offs"] > 0).sum(1) + (table["auxc"] != 0).sum(1) + 1).sum()) * 4  # hashing every view's context once a token
    per_q = V * (6 + 5 + 8) + 6 * NI + 30 + bag * (6 + 5 + 8)  # per view: hash, read and unit, update; the joining units and their steps; the join
    if field:
        w, K = scales * width, int(m.config.get("field_learn", 0))
        plain = 1 + (1 if m.fgw.shape[0] > 1 else 0)  # the shared readout, and one by kind of last sign
        per_q += plain * w * (2 + (1 if K else 0))  # each: read, step, and pass back what it wanted of the field
        if m.fgh.shape[0] > 1:  # the readout through the last sign's gains: read 2w, the steps of its weights and of the gains 4w, pass back 2w
            per_q += w * (6 + (2 if K else 0))
        ctx += w + 2 * w + (3 * w + K * (w + scales) if K else 0)  # once a token: decay and add, normalise, and the last K vectors step
        if m.fpv.shape[0] > 1:  # a pair's vector added at every scale, and the last K pairs' vectors step
            ctx += w + 4 + (K * w if K else 0)
    return dict(views=int(V), inputs=int(NI), questions_per_token=questions, operations_per_token=float(questions * per_q + ctx))


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_text(path, body):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        f.write(body)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    sync_dir(path.parent)


def atomic_json(path, record):
    atomic_text(path, json.dumps(record, indent=1, allow_nan=False) + "\n")


def binding_digest(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def save_state(m, folder, progress):
    """The old checkpoint remains recoverable until the replacement is durable."""
    new = folder.with_suffix(".new")
    old = folder.with_suffix(".old")
    if new.exists():
        shutil.rmtree(new)
    m.save(new)
    files = {}
    for path in sorted(new.iterdir()):
        with path.open("rb") as f:
            os.fsync(f.fileno())
        files[path.name] = file_digest(path)
    atomic_json(new / "progress.json", dict(progress, files_sha256=files))
    if folder.exists():
        if old.exists():
            shutil.rmtree(old)
        folder.rename(old)
    new.rename(folder)
    sync_dir(folder.parent)
    if old.exists():
        shutil.rmtree(old)


def state_progress(folder, tokens, binding):
    """Verify static code tree, config and mutable arrays before loading any state."""
    from ilm.mixer import Mixer

    progress = json.loads((folder / "progress.json").read_bytes())
    if progress["tokens"] != tokens or progress["binding"] != binding:
        raise ValueError("checkpoint position or run binding differs")
    files = progress["files_sha256"]
    if files.keys() != {k + ".npy" for k in Mixer.STATE} | {"shape.npz", "config.json"}:
        raise ValueError("incomplete checkpoint inventory")
    for name, expected in files.items():
        if file_digest(folder / name) != expected:
            raise ValueError(f"{folder / name} checksum differs")
    return progress


def checkpoint_dirs(states):
    for folder in states.iterdir():
        if folder.suffix == ".old" and not folder.with_suffix("").exists():
            folder.rename(folder.with_suffix(""))
            sync_dir(states)
    for folder in states.iterdir():
        prefix, _, number = folder.name.partition("_")
        if prefix in ("at", "roll") and number.isdecimal() and folder.is_dir():
            yield int(number), folder


def peak_rss():
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024  # Linux reports kibibytes


def per_token(bits):
    return float(np.asarray(bits, np.float64)[1:].mean())  # as E66b: the first token of the interval is left out


def interval(d, block=BLOCK):
    d = np.asarray(d, np.float64)[1:]
    n = len(d) // block
    means = d[: n * block].reshape(n, block).mean(1)
    mu, se = float(d.mean()), float(means.std(ddof=1) / np.sqrt(n))
    return dict(mean=mu, lo=mu - 1.96 * se, hi=mu + 1.96 * se, blocks=int(n))


def load_data(folder, signs):
    folder = Path(folder)
    man = json.loads((folder / "manifest.json").read_bytes())
    arrays = {}
    for part in ("train", "dev", "test"):
        key = part + "_tokens"
        values = np.load(folder / (key + ".npy"), mmap_mode="r", allow_pickle=False)
        if values.dtype != np.int32 or values.shape != (man[key],) or len(values) < 2:
            raise ValueError(f"{folder}/{key}: expected the declared one-dimensional int32 stream")
        h = hashlib.sha256()
        for offset in range(0, len(values), 1 << 20):
            block = values[offset:offset + (1 << 20)]
            h.update(block)
            if block.min() < 0 or block.max() >= signs:
                raise ValueError(f"{folder}/{key}: token outside vocabulary")
        if h.hexdigest() != man["sha256"][key]:
            raise ValueError(f"{folder}/{key}: array SHA-256 differs from manifest")
        arrays[part] = values
    if len(arrays["dev"]) != len(arrays["test"]) or min(man[k + "_characters"] for k in ("dev", "test")) <= 0:
        raise ValueError("invalid held interval lengths")
    return man, arrays.pop("train"), arrays


def frozen_read(m, ids, t, part):
    """Bits for `part` standing straight after the first t training tokens; nothing of the learner changes."""
    n = len(part)
    after = ids[t : t + n].copy()
    ids[t : t + n] = part
    keep = {k: getattr(m, k).copy() for k in KEPT}
    try:
        return m.read(ids, t, t + n, learn=False)
    finally:
        for k, v in keep.items():
            getattr(m, k)[...] = v
        ids[t : t + n] = after


def setting(a, man, T):
    """What a run is, as a dictionary two starts of the same run must agree on."""
    signs, line_end = a.signs, a.line_end
    points = sorted({1 << k for k in range(a.first_doubling, 62) if (1 << k) < T} | {T})
    smoke = bool(man.get("smoke_test")) or (a.dim, a.pairs_bits, a.first_doubling, a.step, a.save_every) != (DIM, 18, FIRST_DOUBLING, STEP, SAVE_EVERY) or a.bits not in (24, 25)
    return dict(protocol=PROTOCOL, recipe=a.recipe, bits=a.bits, dim=a.dim, pairs_bits=a.pairs_bits, signs=signs, line_end=line_end, step=a.step, save_every=a.save_every,
                format_version=2, keep_states=a.keep_states, manifest_sha256=file_digest(Path(a.data) / "manifest.json"),
                points=points, train_tokens=int(T), data_sha256=man["sha256"], data_setting=man.get("setting"), smoke_test=smoke,
                code_sha256={"scripts/e79_learner_over_like_text.py": file_digest(Path(__file__).resolve()), "ilm/mixer.py": file_digest(ROOT / "ilm/mixer.py")})


def prepare(a):
    man, train, parts = load_data(a.data, a.signs)
    T = len(train)
    if (train[: min(T, 1 << 20)] == a.line_end).mean() < 1e-4:
        raise SystemExit(f"token {a.line_end} hardly occurs in the training text: is --line-end right?")
    cfg = setting(a, man, T)
    if not man.get("smoke_test") and (man.get("setting") != "B" or man["dev_tokens"] != 65536):
        raise ValueError("expected the registered setting B split")
    if not cfg["smoke_test"] and (a.keep_states != "all" or (a.signs, a.line_end) != (6400, 201)):
        raise ValueError("registered runs require all states and the registered vocabulary")
    also = None
    if getattr(a, "also", ""):
        aman, atrain, aparts = load_data(a.also, a.signs)
        if not man.get("smoke_test") and (aman.get("smoke_test") or aman.get("setting") != "A"
                or aman["train_tokens"] != 50_000_000 or aman["dev_tokens"] != 65536
                or any(aman[k] != man[k] for k in ("file_sha256", "tokenizer_sha256", "rule"))):
            raise ValueError("--also must be the matched registered setting A")
        at = len(atrain)
        if at > T or any(not np.array_equal(np.asarray(atrain[i : i + (1 << 24)]), np.asarray(train[i : min(at, i + (1 << 24))])) for i in range(0, at, 1 << 24)):
            raise SystemExit("--also: its training tokens are not the beginning of --data's")
        also = dict(tokens=int(at), manifest=aman, parts=aparts)
        cfg["also"] = dict(tokens=int(at), manifest_sha256=file_digest(Path(a.also) / "manifest.json"), data_sha256=aman["sha256"], data_setting=aman.get("setting"))
        cfg["points"] = sorted(set(cfg["points"]) | {int(at)})
    return man, train, parts, also, cfg


def admit(a):
    man, train, parts, also, cfg = prepare(a)
    m, counts = build(train, a.signs, a.line_end, a.bits, a.recipe, a.dim, a.pairs_bits)
    longest = max([len(p) for p in parts.values()] + ([len(p) for p in also["parts"].values()] if also else []))
    stream = (len(train) + 2 * longest) * 8
    state = state_bytes(m)
    needed = state + stream + sum(getattr(m, k).nbytes for k in KEPT) + (1 << 29)
    res = dict(state_bytes=state, stream_bytes=int(stream), admitted_bytes=int(needed), admitted_gib=round(needed / 2**30, 3), states_to_keep=len(cfg["points"]),
               disk_bytes_for_all_states=int(state * (len(cfg["points"]) + 2)), operations=operations_per_token(m, counts), largest_arrays={k: int(v.nbytes) for k, v in sorted(state_arrays(m), key=lambda x: -x[1].nbytes)[:8]})
    return m, counts, res, (man, train, parts, also, cfg, longest)


def run(a):
    out = Path(a.out)
    (out / "states").mkdir(parents=True, exist_ok=True)
    (out / "evals").mkdir(exist_ok=True)
    owner = open(out / "owner.lock", "a")
    try:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"{out} has an owner already: another process is running this pass")
    if (out / "finished.json").exists():
        raise SystemExit(f"{out / 'finished.json'} exists: this pass is done")
    t_wall = time.time()

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}] {msg}"
        print(line, flush=True)
        with open(out / "log.txt", "a") as f:
            f.write(line + "\n")

    m, counts, adm, (man, train, parts, also, cfg, longest) = admit(a)
    cfg.update(admitted_bytes=adm["admitted_bytes"], state_bytes=adm["state_bytes"], operations=adm["operations"])
    bound = out / "run.json"
    if bound.exists():
        was = json.loads(bound.read_text())
        differ = [k for k in cfg if was.get(k) != cfg[k]]
        if differ:
            raise SystemExit(f"this start differs from the run in {out} in {differ}: a run goes on with the data, code and settings it began with")
    else:
        if adm["admitted_bytes"] > a.max_gb * 2**30:
            raise SystemExit(f"needs {adm['admitted_gib']} GiB (state {adm['state_bytes'] / 2**30:.2f}, token stream {adm['stream_bytes'] / 2**30:.2f}), more than --max-gb {a.max_gb}")
        free = shutil.disk_usage(out).free
        wanted = adm["disk_bytes_for_all_states"] if a.keep_states == "all" else 3 * adm["state_bytes"]
        if free < wanted + len(train) * 4:
            raise SystemExit(f"{free / 2**30:.1f} GiB free under {out}; the states need {wanted / 2**30:.1f} (use --keep-states last to keep only the newest)")
        bound.write_text(json.dumps(cfg, indent=1) + "\n")
    T, points = len(train), cfg["points"]
    D = len(parts["dev"])
    ids = np.empty(T + 2 * longest, np.int64)
    ids[:T] = train
    ids[T:] = 0
    train_bits = np.memmap(out / "train_bits.f32", dtype=np.float32, mode="r+" if (out / "train_bits.f32").exists() else "w+", shape=(T,))
    measured = {}
    if (out / "measurements.jsonl").exists():
        for line in (out / "measurements.jsonl").read_text().splitlines():
            try:
                rec = json.loads(line)
                measured[int(rec["tokens"])] = rec
            except ValueError:
                pass  # a line cut off by a kill: its evaluation is made again

    from ilm import mixer

    done, cpu = 0, dict(learning=0.0, evaluation=0.0, saving=0.0)
    wall_before, starts, peak_before = 0.0, 1, 0
    for tokens, folder, progress in kept_states(out / "states"):
        try:
            got = mixer.Mixer.load(folder)
            if digest(got) != progress["digest"]:
                log(f"{folder.name}: its digest is not the one recorded; trying an older state")
                continue
        except (OSError, ValueError, KeyError) as e:
            log(f"{folder.name}: cannot be loaded ({e}); trying an older state")
            continue
        m, done, cpu = got, tokens, progress["cpu_seconds"]
        wall_before, starts, peak_before = progress["wall_seconds"], progress["starts"] + 1, progress["peak_rss_bytes"]
        log(f"resumed from {folder.name}: {done:,} of {T:,} training tokens read, start number {starts}")
        break
    else:
        log(f"new pass: recipe {a.recipe}, 2^{a.bits} cells a view, {T:,} training tokens, {adm['admitted_gib']} GiB admitted, {adm['operations']['operations_per_token']:,.0f} operations a token")

    def progress_now(dg):
        return dict(tokens=int(done), digest=dg, cpu_seconds=cpu, wall_seconds=wall_before + time.time() - t_wall, starts=starts, peak_rss_bytes=max(peak_before, peak_rss()),
                    state_bytes=adm["state_bytes"], written=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))

    def checkpoint(name):
        c0 = time.process_time()
        train_bits.flush()
        dg = digest(m)
        cpu["saving"] += time.process_time() - c0  # the seconds of this write are counted in the next state
        save_state(m, out / "states" / name, progress_now(dg))
        for tokens, folder, _ in kept_states(out / "states"):
            if tokens < done and (folder.name.startswith("roll_") or a.keep_states == "last"):
                shutil.rmtree(folder)
        return dg

    def evaluate(dg):
        c0 = time.process_time()
        arrays, rec = {}, dict(frozen={})
        todo = [("", parts, man)] + ([("also_", also["parts"], also["manifest"])] if also and done == also["tokens"] else [])
        for prefix, pp, mm in todo:
            for k in ("dev", "test"):
                bits = frozen_read(m, ids, done, pp[k])
                if not np.array_equal(bits, frozen_read(m, ids, done, pp[k])):
                    raise SystemExit("a frozen read did not repeat: stopping (the state on disk is whole)")
                arrays[f"{prefix}{k}_frozen"] = bits.astype(np.float32)
                rec["frozen"][f"{prefix}{k}"] = dict(bits_per_token=per_token(bits), bits_per_character=per_token(bits) * mm[f"{k}_tokens"] / mm[f"{k}_characters"])
        if digest(m) != dg:
            raise SystemExit("a frozen read changed the learner: stopping (the state on disk is whole)")
        if done == T:  # secondary: development, then test, with learning on; the state kept on disk is the one before this
            ids[T : T + D], ids[T + D : T + 2 * D] = parts["dev"], parts["test"]
            bits = m.read(ids, T, T + 2 * D)
            rec["learning"] = {}
            for k, b in (("dev", bits[:D]), ("test", bits[D:])):
                arrays[f"{k}_learning"] = b.astype(np.float32)
                rec["learning"][k] = dict(bits_per_token=per_token(b), bits_per_character=per_token(b) * man[f"{k}_tokens"] / man[f"{k}_characters"])
        tmp = out / "evals" / f"at_{done}.tmp.npz"
        np.savez(tmp, **arrays)
        tmp.replace(out / "evals" / f"at_{done}.npz")
        cpu["evaluation"] += time.process_time() - c0
        last = train_bits[max(0, done - (1 << 22)) : done]
        rec.update(tokens=int(done), share_of_the_text=done / T, cpu_seconds=dict(cpu), wall_seconds=wall_before + time.time() - t_wall, starts=starts, peak_rss_bytes=max(peak_before, peak_rss()),
                   admitted_bytes=adm["admitted_bytes"], state_bytes=adm["state_bytes"], state_digest=dg, training_bits_per_token_last_stretch=float(np.asarray(last, np.float64).mean()))
        with open(out / "measurements.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())
        measured[done] = rec
        log(f"after {done:,} tokens: development {rec['frozen']['dev']['bits_per_token']:.4f}, test {rec['frozen']['test']['bits_per_token']:.4f} bits per token frozen; "
            f"{cpu['learning']:.0f} CPU-seconds of learning; peak {rec['peak_rss_bytes'] / 2**30:.2f} GiB")

    if done in points and done not in measured:  # killed between a state and its evaluation
        evaluate(digest(m))
    while done < T:
        ahead = [p for p in points if p > done] + [(done // a.save_every + 1) * a.save_every, (done // a.step + 1) * a.step, T]
        stop = min(ahead)
        c0 = time.process_time()
        train_bits[done:stop] = m.read(ids, done, stop)
        cpu["learning"] += time.process_time() - c0
        done = stop
        if done % (1 << 22) == 0 or done == T:
            log(f"{done:,} of {T:,} tokens read; {float(np.asarray(train_bits[max(0, done - (1 << 22)) : done], np.float64).mean()):.4f} bits per token at first sight on the last stretch; {cpu['learning']:.0f} CPU-seconds")
        if done in points:
            evaluate(checkpoint(f"at_{done}"))
        elif done % a.save_every == 0:
            checkpoint(f"roll_{done}")
    res = dict(protocol=PROTOCOL, recipe=a.recipe, bits=a.bits, train_tokens=int(T), cpu_seconds=cpu, wall_seconds=wall_before + time.time() - t_wall, starts=starts,
               peak_rss_bytes=max(peak_before, peak_rss()), admitted_bytes=adm["admitted_bytes"], state_bytes=adm["state_bytes"], smoke_test=cfg["smoke_test"],
               evaluations=len(measured), at_the_end=measured[T]["frozen"])
    (out / "finished.json").write_text(json.dumps(res, indent=1) + "\n")
    log("finished: " + json.dumps(res))


def at_state(a):
    """A kept state, the data it was made from, and the stream with nothing after the state's place."""
    from ilm import mixer

    out = Path(a.out)
    cfg = json.loads((out / "run.json").read_text())
    man, train, parts = load_data(a.data)
    if man["sha256"] != cfg["data_sha256"]:
        raise SystemExit("--data is not the folder this run read")
    folder = out / "states" / f"at_{a.at}"
    progress = json.loads((folder / "progress.json").read_text())
    m = mixer.Mixer.load(folder)
    if digest(m) != progress["digest"]:
        raise SystemExit(f"{folder}: its digest is not the one recorded")
    t = int(progress["tokens"])
    longest = max(len(p) for p in parts.values())
    ids = np.zeros(t + 2 * longest, np.int64)
    ids[:t] = train[:t]
    return out, cfg, man, parts, m, ids, t


def replay(a):
    out, cfg, man, parts, m, ids, t = at_state(a)
    saved = np.load(out / "evals" / f"at_{t}.npz")
    res = dict(tokens=t)
    for k in ("dev", "test"):
        bits = frozen_read(m, ids, t, parts[k]).astype(np.float32)
        res[k] = dict(tokens=int(len(bits)), differ=int((bits != saved[f"{k}_frozen"]).sum()), bits_per_token=per_token(bits))
    res["the_same_bits"] = all(res[k]["differ"] == 0 for k in ("dev", "test"))
    print(json.dumps(res, indent=1))
    if not res["the_same_bits"]:
        raise SystemExit(1)


def write(a):
    out, cfg, man, parts, m, ids, t = at_state(a)
    part = parts[a.part][a.begin : a.begin + a.prefix]
    ids = np.concatenate([ids[:t], part])
    m.read(ids, t, len(ids), learn=False)
    wrote = m.write(ids, a.tokens, temperature=a.temperature, seed=a.seed)
    res = dict(state_tokens=t, part=a.part, begin=a.begin, prefix=[int(x) for x in part], wrote=[int(x) for x in wrote], temperature=a.temperature, seed=a.seed)
    if a.tokenizer:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(a.tokenizer)
        res.update(prefix_text=tok.decode(res["prefix"]), wrote_text=tok.decode(res["wrote"]))
    print(json.dumps(res, ensure_ascii=False, indent=1))


def fit_share(pm, pn):
    """The learner's share in the join, by the fixed point of its mean responsibility (as E66b)."""
    w = 0.5
    for _ in range(60):
        w = float(np.mean(w * pm / (w * pm + (1 - w) * pn)))
    return w


def against_network(run_folder, e66b, part_prefix, tokens, ops_learner, ops_network_train):
    """Predictions 6 and 7 for one setting: the plain network of E66b against the learner after `tokens` training tokens."""
    run_folder, e66b = Path(run_folder), Path(e66b)
    man = json.loads((e66b / "data/manifest.json").read_text())
    ev = np.load(run_folder / "evals" / f"at_{tokens}.npz")
    bits = {k: np.asarray(ev[f"{part_prefix}{k}_frozen"], np.float64) for k in ("dev", "test")}
    ratio = {k: man[f"{k}_tokens"] / man[f"{k}_characters"] for k in ("dev", "test")}
    for part, losses in bits.items():
        if losses.shape != (man[f"{part}_tokens"],) or not np.all(np.isfinite(losses) & (losses >= 0)):
            raise ValueError(f"Invalid frozen learner scores on {part}")
    mine = per_token(bits["test"]) * ratio["test"]
    spent = ops_learner * tokens
    from scripts.e79_network_comparison import compare_at_checkpoints, verified_curve

    log, curve = verified_curve(run_folder, e66b, part_prefix, tokens, spent, ops_network_train)
    six = compare_at_checkpoints(curve, mine)
    best = min(log, key=lambda r: r["bits_per_character"]["dev"]["network"])
    pn = np.load(e66b / "plain/evals" / f"step_{best['step']:08d}.npz")
    pn = {k: np.maximum(np.asarray(pn[k], np.float64), 1e-12) for k in ("dev", "test")}
    pm = {k: np.maximum(2.0 ** (-bits[k][1:]), 1e-12) for k in ("dev", "test")}
    w = fit_share(pm["dev"], pn["dev"])
    joined = -np.log2(w * pm["test"] + (1 - w) * pn["test"])
    gain = interval(np.concatenate([[0.0], (-np.log2(pn["test"]) - joined) * ratio["test"]]))
    seven = dict(step=best["step"], share_of_the_learner=w, network=float(-np.log2(pn["test"]).mean() * ratio["test"]), joined=float(joined.mean() * ratio["test"]), gain=gain, held=bool(gain["mean"] >= 0.10 and gain["lo"] > 0))
    return dict(learner_bits_per_character=mine, learner_tokens=int(tokens), learner_operations=spent, network_operations_to_train_on_a_token=ops_network_train, network_curve=curve, prediction_6=six, prediction_7=seven)


def assemble(a):
    runs = {}
    for folder in a.runs:
        folder = Path(folder)
        cfg, fin = json.loads((folder / "run.json").read_text()), json.loads((folder / "finished.json").read_text())
        recs = {}
        for line in (folder / "measurements.jsonl").read_text().splitlines():
            r = json.loads(line)
            recs[int(r["tokens"])] = r
        runs[cfg["bits"]] = dict(folder=folder, cfg=cfg, fin=fin, recs=recs)
    small = min(runs)
    base = runs[small]
    T = base["cfg"]["train_tokens"]
    smoke = any(r["cfg"]["smoke_test"] for r in runs.values())
    if len({(r["cfg"]["recipe"], r["cfg"]["train_tokens"], json.dumps(r["cfg"]["data_sha256"], sort_keys=True)) for r in runs.values()}) != 1:
        raise SystemExit("the runs do not share their recipe and data")
    bits_at = lambda r, t, k="test_frozen": np.asarray(np.load(r["folder"] / "evals" / f"at_{t}.npz")[k], np.float64)
    test = lambda r, t: r["recs"][t]["frozen"]["test"]["bits_per_token"]
    dev = lambda r, t: r["recs"][t]["frozen"]["dev"]["bits_per_token"]
    lo_t, hi_t = (1 << 24, 1 << 28) if not smoke else (base["cfg"]["points"][0], base["cfg"]["points"][-2])
    doublings = [t for t in base["cfg"]["points"] if lo_t <= t <= hi_t and t & (t - 1) == 0]
    res = dict(protocol=PROTOCOL, smoke_test=smoke, recipe=base["cfg"]["recipe"], train_tokens=T,
               runs={str(b): dict(cells_log2=b, cpu_seconds=r["fin"]["cpu_seconds"], wall_seconds=r["fin"]["wall_seconds"], starts=r["fin"]["starts"], peak_rss_bytes=r["fin"]["peak_rss_bytes"],
                                  admitted_bytes=r["fin"]["admitted_bytes"], state_bytes=r["fin"]["state_bytes"], operations_per_token=r["cfg"]["operations"]["operations_per_token"],
                                  curve=[dict(tokens=t, cpu_seconds_of_learning=x["cpu_seconds"]["learning"], operations=r["cfg"]["operations"]["operations_per_token"] * t, dev=x["frozen"]["dev"], test=x["frozen"]["test"],
                                              training_bits_per_token_last_stretch=x["training_bits_per_token_last_stretch"]) for t, x in sorted(r["recs"].items())],
                                  learning_at_the_end=r["recs"][T].get("learning")) for b, r in sorted(runs.items())})
    fall = interval(bits_at(base, lo_t) - bits_at(base, hi_t)) if hi_t in base["recs"] and lo_t in base["recs"] else None
    rises = [t for s, t in zip(doublings, doublings[1:]) if dev(base, t) > dev(base, s)]
    cost = interval(bits_at(base, T) - bits_at(base, T, "test_learning"))
    p = dict(more_text_keeps_paying=dict(fall=fall, doublings_that_raise_development=rises, held=bool(fall is not None and fall["mean"] >= 0.35 and not rises)),
             the_level=dict(bits_per_token=test(base, T), held=bool(test(base, T) <= 3.85)),
             freezing_costs_little=dict(frozen_minus_learning=cost, held=bool(cost["mean"] < 0.05)))
    if len(runs) > 1:
        big = runs[max(runs)]
        early, late = interval(bits_at(base, lo_t) - bits_at(big, lo_t)), interval(bits_at(base, T) - bits_at(big, T))
        p["larger_tables_pay_late"] = dict(after_2_24=early, at_the_end=late, held=bool(abs(early["mean"]) < 0.02 and late["mean"] >= 0.02 and late["lo"] > 0))
    p["the_memory_is_as_admitted"] = dict(peak_over_admitted={str(b): r["fin"]["peak_rss_bytes"] / r["fin"]["admitted_bytes"] for b, r in runs.items()}, held=all(r["fin"]["peak_rss_bytes"] <= r["fin"]["admitted_bytes"] for r in runs.values()))
    res["predictions"] = p
    ops_learner = base["cfg"]["operations"]["operations_per_token"]
    ops_net = json.loads(NETWORK_OPERATIONS.read_text())["network"]["operations_per_token_to_train"]
    res["against_the_network"] = {}
    if a.e66b_b:
        res["against_the_network"]["B"] = against_network(base["folder"], a.e66b_b, "", T, ops_learner, ops_net)
    if a.e66b_a and "also" in base["cfg"]:
        res["against_the_network"]["A"] = against_network(base["folder"], a.e66b_a, "also_", base["cfg"]["also"]["tokens"], ops_learner, ops_net)
    res["decisions"] = dict(the_article_takes_this_curve=bool(p["more_text_keeps_paying"]["held"] and p["the_level"]["held"]), a_second_stage_over_more_text=bool(p["more_text_keeps_paying"]["held"]),
                            its_cells_log2=(max(runs) if p.get("larger_tables_pay_late", {}).get("held") else small))
    target = Path(a.out) if a.out else EVID / "result.json"
    if smoke and not a.out:
        raise SystemExit("a smoke test is not evidence: give --out")
    if target.exists():
        raise SystemExit(f"{target} exists: this test is assembled")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(predictions={k: v["held"] for k, v in p.items()}, decisions=res["decisions"], against_the_network={k: dict(six=v["prediction_6"], seven=v["prediction_7"]["held"]) for k, v in res["against_the_network"].items()}), indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    for name in ("admit", "run"):
        s = sub.add_parser(name)
        s.add_argument("--data", required=True, help="a folder written by scripts/gpu/prepare_like_text.py (setting B)")
        s.add_argument("--also", default="", help="setting A's folder: its development and test tokens are read after its 50,000,000 training tokens")
        s.add_argument("--bits", type=int, required=True, help="2^bits cells a view: 24 or 25 by the protocol")
        s.add_argument("--recipe", choices=sorted(RECIPES), required=True, help="fixed by the registered rules of E77 and E78: see the protocol")
        s.add_argument("--signs", type=int, default=6400)
        s.add_argument("--line-end", type=int, default=201, help="the tokenizer's token for a line end")
        s.add_argument("--max-gb", type=float, default=24.0, help="refuse to start if the run needs more memory than this (GiB)")
        s.add_argument("--keep-states", choices=("all", "last"), default="all", help="all: a state at every evaluation stays on disk; last: only the newest")
        s.add_argument("--dim", type=int, default=DIM, help="smoke tests only")
        s.add_argument("--pairs-bits", type=int, default=18, help="smoke tests only")
        s.add_argument("--first-doubling", type=int, default=FIRST_DOUBLING, help="smoke tests only")
        s.add_argument("--step", type=int, default=STEP, help="smoke tests only")
        s.add_argument("--save-every", type=int, default=SAVE_EVERY, help="smoke tests only")
        if name == "run":
            s.add_argument("--out", required=True)
    for name in ("replay", "write"):
        s = sub.add_parser(name)
        s.add_argument("--out", required=True)
        s.add_argument("--data", required=True, help="the folder the run read")
        s.add_argument("--at", type=int, required=True, help="training tokens read by the kept state")
        if name == "write":
            s.add_argument("--part", choices=("dev", "test"), default="dev")
            s.add_argument("--begin", type=int, default=0)
            s.add_argument("--prefix", type=int, default=32)
            s.add_argument("--tokens", type=int, default=64)
            s.add_argument("--temperature", type=float, default=1.0)
            s.add_argument("--seed", type=int, default=0)
            s.add_argument("--tokenizer", default="")
    s = sub.add_parser("assemble")
    s.add_argument("--runs", nargs="+", required=True)
    s.add_argument("--e66b-b", default="", help="E66b's setting B folder (data/, plain/)")
    s.add_argument("--e66b-a", default="", help="E66b's setting A folder")
    s.add_argument("--out", default="")
    a = ap.parse_args()
    if a.what == "admit":
        print(json.dumps(admit(a)[2], indent=1))
    else:
        dict(run=run, replay=replay, write=write, assemble=assemble)[a.what](a)


if __name__ == "__main__":
    main()
