"""E79 (references/learner_over_like_text_protocol.md): the learner over the training lines of a like-text split,
scored frozen on its held-out lines at every doubling of the text read. One CPU thread. Resumable: kill it at any
moment and give the same command again.

The data folder is one written by scripts/gpu/prepare_like_text.py (train_tokens.npy, dev_tokens.npy,
test_tokens.npy, manifest.json). Needs numpy, numba and this repository's ilm/mixer.py; nothing else.

  admit     authenticate input arrays and size the run from scalar dimensions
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
    details = dict(progress(), files_sha256=files)
    atomic_json(new / "progress.json", dict(details, receipt_sha256=binding_digest(details)))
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
    if progress.pop("receipt_sha256") != binding_digest(progress):
        raise ValueError("checkpoint progress checksum differs")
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
        stem = folder.with_suffix("")
        prefix, _, number = stem.name.partition("_")
        if prefix not in ("at", "roll") or not number.isdecimal():
            continue
        if folder.suffix == ".new" or (folder.suffix == ".old" and stem.exists()):
            shutil.rmtree(folder)
        elif folder.suffix == ".old":
            folder.rename(stem)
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


def allocation(a, total, longest, points):
    """Mirror the fixed E79 Mixer layout using scalar dimensions only."""
    from ilm import mixer

    if not (2 <= a.signs <= 65536 and 2 <= a.bits <= 32 and 1 <= a.dim <= 1024
            and 1 <= a.pairs_bits <= 30 and a.step > 0 and a.save_every > 0
            and 0 <= a.first_doubling < 62 and 0 <= a.line_end < a.signs):
        raise ValueError("invalid E79 dimensions or training schedule")
    table = mixer.views(**VIEWS)
    offsets = table["offs"]
    chain = table["chain"] == 1
    marked = (table["auxc"] != 0).any(1) & ((offsets > 0).any(1) | (table["wordk"] > 0))
    high = (chain & ((offsets > 0).sum(1) >= 3)) | marked
    cells = sum(1 << int(v) for v in a.bits + MODEL["high"] * high + layout(table))
    views, nodes = len(chain), a.signs - 1
    inputs, buckets = views + 8, (int(chain.sum()) + 1) * mixer.MB
    count_pairs = (30 + 1) ** 2  # Mixer count limit and the two counts of a binary question
    width = 2 * a.dim
    field = width * len(FIELD["field_scales"])
    recipe = RECIPES[a.recipe]
    sizes = dict(cell=4*cells, w_prev=8*views*count_pairs, w_own=8*views*count_pairs,
                 base=8*nodes, base_n=8*nodes, match_worth=8*mixer.MB,
                 Wa=8*nodes*inputs, Wb=8*buckets*inputs, Wc=8*1024*inputs, U=8*buckets*3,
                 Ra=8*nodes*mixer.RB, Rb=8*(1 << 18)*mixer.RB, mtab=8*(1 << 22),
                 si=40, su=32, cur=8*16, curw=0, curp=8*16, last_member=0,
                 rtab=0, rworth=0, bcell=4*(1 << MODEL["bag_bits"]), bfam=8, fcell=8, wcell=8,
                 mvec=8, mstate=16, fvec=8*a.signs*width, fstate=8*field,
                 fw=4*nodes*field, fwm=4*nodes*field, fgh=4*a.signs*field, fgh2=4, fgw=4,
                 fpv=8*width*(1 << a.pairs_bits) if "field_pairs" in recipe else 8,
                 ftv=8, fwv=8, fvs=8*a.signs*field if recipe.get("field_scale_vectors") else 8,
                 aq=8, ak=8, ab=8)
    sizes.update({k: 8*count_pairs for k in ("wb_prev", "wb_own", "wf_prev", "wf_own", "ww_prev", "ww_own")})
    if set(sizes) != set(mixer.Mixer.STATE) | {"fvec"}:
        raise ValueError("admission inventory differs from Mixer.STATE")
    state = sum(sizes.values())
    stream = (total + 2 * longest) * 8
    # P5 uses exactly the registered allowance. Launch headroom is separate.
    admitted = state + stream + sum(sizes[k] for k in KEPT) + (1 << 29)
    # Scratch for neighbour COO/CSR conversion and vector/tree temporaries.
    preprocessing = 80 * min(total, FIRST) + 128 * a.signs * max(width, 128)
    # Both int32 file mappings may be resident alongside the int64 stream.
    resource_plan = admitted + 8*total + preprocessing + 32*max(longest, min(total, a.step))
    # Uncompressed immutable tree/shape, NPY headers, NPZ overhead and directory blocks.
    state_disk = state + a.signs * (5*mixer.MAXD + 64) + (2 << 20)
    return dict(state_bytes=state, stream_bytes=stream, admitted_bytes=admitted,
                admitted_gib=round(admitted / 2**30, 3), resource_plan_bytes=resource_plan,
                states_to_keep=points, state_disk_bytes=state_disk,
                disk_bytes_for_all_states=state_disk*(points + 2),
                largest_arrays=dict(sorted(sizes.items(), key=lambda pair: -pair[1])[:8]))


def admit(a):
    man, train, parts, also, cfg = prepare(a)
    longest = max([len(p) for p in parts.values()] + ([len(p) for p in also["parts"].values()] if also else []))
    res = allocation(a, len(train), longest, len(cfg["points"]))
    if res["resource_plan_bytes"] > a.max_gb * 2**30:
        raise SystemExit(f"planned peak {res['resource_plan_bytes'] / 2**30:.2f} GiB exceeds --max-gb {a.max_gb}")
    return res, (man, train, parts, also, cfg, longest)


def committed_measurement(out, t, binding, expected_digest=None):
    point = out / "evals" / f"at_{t}"
    rec = json.loads(point.with_suffix(".json").read_bytes())
    payload = {k: v for k, v in rec.items() if k != "receipt_sha256"}
    if rec["receipt_sha256"] != binding_digest(payload):
        raise ValueError("measurement checksum differs")
    if rec["tokens"] != t or rec["binding"] != binding or (expected_digest and rec["state_digest"] != expected_digest):
        raise ValueError("measurement position, binding or checkpoint differs")
    if file_digest(point.with_suffix(".npz")) != rec["eval_sha256"]:
        raise ValueError("evaluation archive checksum differs")
    return rec


def write_ledger(out, measured):
    atomic_text(out / "measurements.jsonl", "".join(json.dumps(measured[t]) + "\n" for t in sorted(measured)))


def recover(out, cfg, train_bits, log):
    """Choose a restart point at or before the earliest missing evidence."""
    binding = binding_digest(cfg)
    points = cfg["points"]
    folders = dict(checkpoint_dirs(out / "states"))
    measured, valid = {}, {}
    ceiling = cfg["train_tokens"]
    prefix = hashlib.sha256()
    hashed = 0
    for t in sorted(set(folders) | set(points)):
        if t > ceiling:
            break
        state = None
        if t in folders:
            try:
                folder = folders[t]
                if folder.name != (f"at_{t}" if t in points else f"roll_{t}"):
                    raise ValueError("unexpected checkpoint name")
                if train_bits is None or t <= 0 or t > len(train_bits):
                    raise ValueError("training ledger missing or out of range")
                for i in range(hashed, t, 1 << 20):
                    prefix.update(train_bits[i:min(i + (1 << 20), t)])
                hashed = t
                state = state_progress(folder, t, binding)
                if state["train_bits_sha256"] != prefix.hexdigest():
                    raise ValueError("training ledger prefix checksum differs")
                valid[t] = folder, state, prefix.copy()
            except (ValueError, OSError, KeyError) as exc:
                log(f"checkpoint at {t} requires recovery: {exc}")
                break
        if t in points:
            if state is None and cfg["keep_states"] == "all":
                break
            try:
                measured[t] = committed_measurement(out, t, binding, state["digest"] if state else None)
            except (ValueError, KeyError, OSError) as exc:
                log(f"measurement at {t} requires recovery: {exc}")
                break
    done = max(valid, default=0)
    measured = {t: rec for t, rec in measured.items() if t <= done}
    write_ledger(out, measured)
    return done, valid.get(done), measured


def run(a):
    out = Path(a.out)
    (out / "states").mkdir(parents=True, exist_ok=True)
    (out / "evals").mkdir(exist_ok=True)
    with (out / "owner.lock").open("a") as owner:
        try:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"{out} has an owner already")
        run_locked(a, out)


def run_locked(a, out):
    t_cpu = time.process_time()
    t_wall = time.monotonic()

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}] {msg}"
        print(line, flush=True)
        with open(out / "log.txt", "a") as f:
            f.write(line + "\n")

    adm, (man, train, parts, also, cfg, longest) = admit(a)
    cfg.update(admitted_bytes=adm["admitted_bytes"], state_bytes=adm["state_bytes"])
    inputs = out / "input_binding.json"
    if inputs.exists() and json.loads(inputs.read_bytes()) != cfg:
        raise SystemExit("data, code, retention or settings differ from the input binding")
    if not inputs.exists():
        atomic_json(inputs, cfg)
    bound = out / "run.json"
    if bound.exists():
        was = json.loads(bound.read_bytes())
        if {k: v for k, v in was.items() if k != "operations"} != cfg:
            raise SystemExit("data, code, retention or settings differ from the bound run")
        cfg = was

    T, points, D = len(train), cfg["points"], len(parts["dev"])
    bitfile = out / "train_bits.f32"
    train_bits = None
    if bitfile.exists() and bitfile.stat().st_size == 4*T:
        train_bits = np.memmap(bitfile, dtype=np.float32, mode="r+", shape=(T,))
    done, restored, measured = recover(out, cfg, train_bits, log)
    finish = out / "finished.json"
    if finish.exists():
        try:
            finished = json.loads(finish.read_bytes())
            if (finished.pop("receipt_sha256") == binding_digest(finished)
                    and restored and done == T and set(measured) == set(points)
                    and finished["binding"] == binding_digest(cfg)
                    and finished["ledger_sha256"] == file_digest(out / "measurements.jsonl")):
                log("all finished checkpoints and evaluations verified")
                return
        except (ValueError, KeyError):
            pass
        finish.unlink()
        sync_dir(out)

    # Account for allocated filesystem blocks. The unwritten training trace is sparse.
    slots = len(points) + 2 if a.keep_states == "all" else 3
    state_disk = adm["state_disk_bytes"]
    reusable = 0
    if a.keep_states == "all":
        for t in points:
            folder = out / "states" / f"at_{t}"
            if folder.is_dir():
                allocated = sum(p.stat().st_blocks * 512 for p in folder.iterdir() if p.is_file())
                reusable += min(allocated, state_disk)
    trace_disk = bitfile.stat().st_blocks * 512 if train_bits is not None else 0
    needed_disk = (slots * state_disk - reusable + max(0, 4*T - trace_disk)
                   + (len(points) + 2) * (4*longest*6 + (1 << 20)))
    free_disk = shutil.disk_usage(out).free
    if free_disk < needed_disk:
        raise SystemExit(f"checkpoint and evaluation writes need {needed_disk / 2**30:.2f} GiB free under {out}")

    invdir = out / "invocations"
    invdir.mkdir(exist_ok=True)
    previous = [json.loads(p.read_bytes()) for p in sorted(invdir.glob("*.json"))]
    starts = len(previous) + 1
    invocation = invdir / f"{starts:06d}.json"
    phases = ("validation", "preprocessing", "loading", "learning", "saving", "evaluation")
    cpu = {k: sum(r["cpu_seconds"][k] for r in previous) for k in phases}
    local = dict.fromkeys(phases, 0.0)
    wall_before = sum(r["wall_seconds"] for r in previous)
    peak_before = max((r["peak_rss_bytes"] for r in previous), default=0)
    prefix_tokens = min(T, FIRST)
    exposure = dict(mode="restore" if restored else "cold", training_prefix_positions=0 if restored else prefix_tokens,
                    preprocessing_completed=False, preprocessing_wall_seconds=0.0,
                    description="frequency counts, code tree and two neighbour-vector constructions on the same training prefix")

    address_limit = resource.getrlimit(resource.RLIMIT_AS)[0]
    resources = dict(resource_plan_bytes=adm["resource_plan_bytes"], max_gib=a.max_gb,
                     address_space_limit_bytes=None if address_limit == resource.RLIM_INFINITY else address_limit,
                     required_free_disk_bytes=needed_disk, free_disk_bytes=free_disk)

    def record(phase):
        atomic_json(invocation, dict(start=starts, phase=phase, restart_token=done_at_start, preprocessing=exposure, resources=resources,
                                     cpu_seconds=local, wall_seconds=time.monotonic()-t_wall, peak_rss_bytes=peak_rss()))

    def charge(phase, start):
        seconds = time.process_time() - start
        local[phase] += seconds
        cpu[phase] += seconds

    done_at_start = done
    charge("validation", t_cpu)
    record("restoring" if restored else "initializing")
    c0 = time.process_time()
    if restored:
        from ilm.mixer import Mixer
        folder, progress, prefix_hash = restored
        m = Mixer.load(folder)
        if digest(m) != progress["digest"]:
            raise ValueError("restored learner differs from checkpoint")
        charge("loading", c0)
        log(f"resumed from {folder.name} on invocation {starts}")
    else:
        prefix_hash = hashlib.sha256()
        cold_wall = time.monotonic()
        m, counts = build(train, a.signs, a.line_end, a.bits, a.recipe, a.dim, a.pairs_bits)
        operations = operations_per_token(m, counts)
        exposure.update(preprocessing_completed=True, preprocessing_wall_seconds=time.monotonic()-cold_wall)
        charge("preprocessing", c0)
        if "operations" in cfg and cfg["operations"] != operations:
            raise ValueError("cold initialization changed operation counts")
        cfg["operations"] = operations
        atomic_json(bound, cfg)
        log(f"initialized on {prefix_tokens:,} training positions in {local['preprocessing']:.3f} CPU seconds")
    binding = binding_digest(cfg)
    record("running")
    if state_bytes(m) != adm["state_bytes"]:
        raise ValueError("admission shape inventory differs from allocated learner")
    ids = np.empty(T + 2 * longest, np.int64)
    ids[:T] = train
    del train
    ids[T:] = 0
    if train_bits is None:
        train_bits = np.memmap(bitfile, dtype=np.float32, mode="w+", shape=(T,))

    def progress_now(dg):
        return dict(tokens=int(done), digest=dg, binding=binding, train_bits_sha256=prefix_hash.hexdigest(),
                    cpu_seconds=dict(cpu), wall_seconds=wall_before + time.monotonic() - t_wall, starts=starts,
                    peak_rss_bytes=max(peak_before, peak_rss()), state_bytes=adm["state_bytes"])

    def checkpoint(name):
        record("saving")
        c0 = time.process_time()
        train_bits.flush()
        with bitfile.open("rb") as f:
            os.fsync(f.fileno())
        dg = digest(m)
        def stamp():
            nonlocal c0
            charge("saving", c0)
            record("saving")
            c0 = time.process_time()
            return progress_now(dg)

        save_state(m, out / "states" / name, stamp)
        for tokens, folder in checkpoint_dirs(out / "states"):
            if tokens < done and (folder.name.startswith("roll_") or a.keep_states == "last"):
                shutil.rmtree(folder)
        charge("saving", c0)
        record("running")
        return dg

    def evaluate(dg):
        record("evaluating")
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
        with tmp.open("rb") as f:
            os.fsync(f.fileno())
        archive = out / "evals" / f"at_{done}.npz"
        tmp.replace(archive)
        sync_dir(archive.parent)
        rec.update(binding=binding, eval_sha256=file_digest(archive), initialization_training_prefix_positions=prefix_tokens)
        charge("evaluation", c0)
        last = train_bits[max(0, done - (1 << 22)) : done]
        rec.update(tokens=int(done), share_of_the_text=done / T, cpu_seconds=dict(cpu), wall_seconds=wall_before + time.monotonic() - t_wall, starts=starts, peak_rss_bytes=max(peak_before, peak_rss()),
                   admitted_bytes=adm["admitted_bytes"], state_bytes=adm["state_bytes"], state_digest=dg, training_bits_per_token_last_stretch=float(np.asarray(last, np.float64).mean()))
        rec["receipt_sha256"] = binding_digest(rec)
        atomic_json(out / "evals" / f"at_{done}.json", rec)
        measured[done] = rec
        write_ledger(out, measured)
        record("running")
        log(f"after {done:,} tokens: development {rec['frozen']['dev']['bits_per_token']:.4f}, test {rec['frozen']['test']['bits_per_token']:.4f} bits per token frozen; "
            f"{cpu['learning']:.0f} CPU-seconds of learning; peak {rec['peak_rss_bytes'] / 2**30:.2f} GiB")

    if done in points and done not in measured:  # killed between a state and its evaluation
        evaluate(digest(m))
    while done < T:
        ahead = [p for p in points if p > done] + [(done // a.save_every + 1) * a.save_every, (done // a.step + 1) * a.step, T]
        stop = min(ahead)
        c0 = time.process_time()
        train_bits[done:stop] = m.read(ids, done, stop)
        charge("learning", c0)
        prefix_hash.update(train_bits[done:stop])
        done = stop
        record("running")
        if done % (1 << 22) == 0 or done == T:
            log(f"{done:,} of {T:,} tokens read; {float(np.asarray(train_bits[max(0, done - (1 << 22)) : done], np.float64).mean()):.4f} pre-update bits per token on the last stretch; {cpu['learning']:.0f} CPU-seconds")
        if done in points:
            evaluate(checkpoint(f"at_{done}"))
        elif done % a.save_every == 0:
            checkpoint(f"roll_{done}")
    if set(measured) != set(points):
        raise ValueError("incomplete set of registered evaluation receipts")
    record("complete")
    res = dict(binding=binding, ledger_sha256=file_digest(out / "measurements.jsonl"),
               initialization_training_prefix_positions=prefix_tokens,
               interrupted_invocations=[r["start"] for r in previous if r["phase"] != "complete"],
               protocol=PROTOCOL, recipe=a.recipe, bits=a.bits, train_tokens=int(T), cpu_seconds=cpu, wall_seconds=wall_before + time.monotonic() - t_wall, starts=starts,
               peak_rss_bytes=max(peak_before, peak_rss()), admitted_bytes=adm["admitted_bytes"], state_bytes=adm["state_bytes"], smoke_test=cfg["smoke_test"],
               evaluations=len(measured), at_the_end=measured[T]["frozen"])
    res["receipt_sha256"] = binding_digest(res)
    atomic_json(finish, res)
    log("finished: " + json.dumps(res))


def at_state(a):
    """A kept state, the data it was made from, and the stream with nothing after the state's place."""
    from ilm import mixer

    out = Path(a.out)
    cfg = json.loads((out / "run.json").read_text())
    if any(file_digest(ROOT / path) != sha for path, sha in cfg["code_sha256"].items()):
        raise ValueError("replay code differs from the bound run")
    man, train, parts = load_data(a.data, cfg["signs"])
    if man["sha256"] != cfg["data_sha256"] or file_digest(Path(a.data) / "manifest.json") != cfg["manifest_sha256"]:
        raise SystemExit("--data is not the folder this run read")
    folder = out / "states" / f"at_{a.at}"
    progress = state_progress(folder, a.at, binding_digest(cfg))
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
    committed_measurement(out, t, binding_digest(cfg), digest(m))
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
        binding = binding_digest(cfg)
        ledger = folder / "measurements.jsonl"
        if (fin.pop("receipt_sha256") != binding_digest(fin) or fin["binding"] != binding
                or fin["ledger_sha256"] != file_digest(ledger)):
            raise ValueError("finished measurement ledger binding differs")
        recs = {t: committed_measurement(folder, t, binding) for t in cfg["points"]}
        if list(recs.values()) != [json.loads(line) for line in ledger.read_text().splitlines()]:
            raise ValueError("ledger differs from the complete ordered point receipts")
        if cfg["bits"] in runs:
            raise ValueError("duplicate table size")
        runs[cfg["bits"]] = dict(folder=folder, cfg=cfg, fin=fin, recs=recs)
    smoke_flags = {r["cfg"]["smoke_test"] for r in runs.values()}
    if len(smoke_flags) != 1 or (False in smoke_flags and 24 not in runs):
        raise ValueError("registered primary predictions require the production 2^24 arm")
    small = min(runs)
    base = runs[small]
    T = base["cfg"]["train_tokens"]
    smoke = any(r["cfg"]["smoke_test"] for r in runs.values())
    matched_fields = ("recipe", "train_tokens", "manifest_sha256", "also", "points", "code_sha256")
    if any(any(r["cfg"].get(k) != base["cfg"].get(k) for k in matched_fields) for r in runs.values()):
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
    res["initialization"] = dict(training_prefix_positions=min(FIRST, T),
                                 cpu_seconds_by_size={str(b): r["fin"]["cpu_seconds"]["preprocessing"] for b, r in runs.items()},
                                 arithmetic_scope="Online updates only. Code construction and field initialization read the training prefix before the first update; their operation count is unmeasured.")
    ops_learner = base["cfg"]["operations"]["operations_per_token"]
    ops_net = json.loads(NETWORK_OPERATIONS.read_text())["network"]["operations_per_token_to_train"]
    res["against_the_network"] = {}
    if a.e66b_b:
        res["against_the_network"]["B"] = against_network(base["folder"], a.e66b_b, "", T, ops_learner, ops_net)
    if a.e66b_a and "also" in base["cfg"]:
        res["against_the_network"]["A"] = against_network(base["folder"], a.e66b_a, "also_", base["cfg"]["also"]["tokens"], ops_learner, ops_net)
    res["decisions"] = dict(the_article_takes_this_curve=bool(p["more_text_keeps_paying"]["held"] and p["the_level"]["held"]), a_second_stage_over_more_text=bool(p["more_text_keeps_paying"]["held"]),
                            its_cells_log2=(max(runs) if p.get("larger_tables_pay_late", {}).get("held") else small))
    partial = not smoke and 25 not in runs
    if partial:
        p["larger_tables_pay_late"] = dict(held=None, pending_bits=25)
        if p["the_memory_is_as_admitted"]["held"]:
            p["the_memory_is_as_admitted"].update(held=None, pending_bits=25)
        res["decisions"]["its_cells_log2"] = None
    target = Path(a.out) if a.out else EVID / ("result_24_only.json" if partial else "result.json")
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
    if a.what in ("admit", "run"):
        if not np.isfinite(a.max_gb) or a.max_gb <= 0:
            raise ValueError("--max-gb must be finite and positive")
        # Linux enforces this even inside NumPy, scipy and numba allocation paths.
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        cap = min([int(a.max_gb * 2**30)] + [n for n in (soft, hard) if n != resource.RLIM_INFINITY])
        resource.setrlimit(resource.RLIMIT_AS, (cap, hard))
        a.max_gb = cap / 2**30
    if a.what == "admit":
        print(json.dumps(admit(a)[0], indent=1))
    else:
        dict(run=run, replay=replay, write=write, assemble=assemble)[a.what](a)


if __name__ == "__main__":
    main()
