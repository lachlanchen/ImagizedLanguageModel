"""Independent TRAIN-only replay of the visual usage writer's ledger and NLL probes."""

from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import random

from PIL import Image
import torch

from ilm.visual_lm import usage_writer as model
from scripts.etym import prepare_kaikki_chinese_senses as data

ROOT = data.ROOT
MODEL = ROOT / "models/visual_usage_writer"
OUT = ROOT / "references/evidence/visual_usage_training_audit"
SEED = 20261204
TOLERANCE = 0.002  # nats/event on the 128-row mean, CPU FP32 vs the released GPU mean


def check(value, description):
    if not value:
        raise ValueError(description)


def sha(path):
    return data.native.hashfile(Path(path))


def shuffled_cycles(values, rng):
    items = list(values)
    while True:
        rng.shuffle(items)
        yield from items


def reconstruct(rows, fit, ink):
    source_keys, target_keys = set(), set()
    senses = defaultdict(lambda: defaultdict(list))
    translated = []
    for i, r in enumerate(rows):
        h, x, g, t = (r[k] for k in ("head", "example", "gloss", "translation"))
        source_keys.update(h + x)
        target_keys.update(g)
        senses[h][g].append(i)
        if t:
            translated.append(i)
            target_keys.update(t)
    all_keys = sorted(source_keys | target_keys)
    addresses = {k: i + model.OFFSET for i, k in enumerate(all_keys)}
    output = [addresses[k] for k in sorted(target_keys)]
    with gzip.open(MODEL / "ink.bin.gz", "rb") as f:
        for k in all_keys:
            raw = f.read(1024)
            check(
                sha256(raw).hexdigest() == k and ink[k] == raw,
                "Training ink bank mismatch",
            )
        check(f.read(1) == b"", "Unexpected extra model tile")
    check(
        output == json.loads((MODEL / "output.json").read_bytes()),
        "Output addresses differ",
    )
    groups = [list(gs.values()) for gs in senses.values() if len(gs) >= 2]
    counts = dict(
        rows=len(rows),
        translations=len(translated),
        pairable_heads=len(groups),
        train_shapes=len(all_keys),
        output_shapes=len(output),
    )
    check(all(fit[k] == v for k, v in counts.items()), "TRAIN census differs")
    counts.update(
        heads=len(senses),
        unique_head_gloss_pairs=sum(map(len, senses.values())),
        input_shapes=len(source_keys),
        head_contrast_examples=sum(len(ids) for g in groups for ids in g),
        possible_unordered_gloss_contrasts=sum(math.comb(len(g), 2) for g in groups),
    )
    return counts, translated, groups


def ledger(rows, translated, groups, fit):
    rng = random.Random(SEED)
    full = shuffled_cycles(range(len(rows)), rng)
    aux = shuffled_cycles(translated, rng)
    contrasts = shuffled_cycles(range(len(groups)), rng)
    used = defaultdict(set)
    n_batches = Counter()
    n_rows = Counter()
    n_events = Counter()
    selected_pairs = set()
    prior_elapsed = 0
    with gzip.open(MODEL / "training.jsonl.gz", "rt") as f:
        for step, row in enumerate(map(json.loads, f), 1):
            check(step == row["step"], "Nonconsecutive step")
            typ = ("pair", "definition", "definition", "translation")[step % 4]
            check(typ == row["task"], "Wrong task")
            if typ == "pair":
                batch = []
                for group_i in [next(contrasts) for _ in range(12)]:
                    group = groups[group_i]
                    a, b = rng.sample(group, 2)
                    i, j = rng.choice(a), rng.choice(b)
                    selected_pairs.add((group_i, *sorted((a[0], b[0]))))
                    check(
                        rows[i]["head"] == rows[j]["head"]
                        and rows[i]["gloss"] != rows[j]["gloss"],
                        "Contrast needs a shared head with distinct meanings",
                    )
                    batch.extend((i, j))
            else:
                stream = full if typ == "definition" else aux
                batch = [next(stream) for _ in range(48)]
                rng.sample(
                    range(48), 6
                )  # consumes the registered head-only suppression draws
            target = "translation" if typ == "translation" else "gloss"
            events = sum(1 + len(rows[i][target]) for i in batch)
            check(
                row["matched_events"] == events, f"Mismatch in target events at {step}"
            )
            lr = (
                0.0006 * step / 120
                if step <= 120
                else 0.00006 + 0.00027 * (1 + math.cos(math.pi * (step - 120) / 2280))
            )
            check(math.isclose(row["lr"], lr, rel_tol=1e-12), "Wrong learning rate")
            check(
                all(
                    math.isfinite(row[k]) and row[k] >= 0
                    for k in ("loss", "gradient_norm", "elapsed")
                ),
                "Invalid ledger scalar",
            )
            check(
                prior_elapsed <= row["elapsed"] <= fit["seconds"],
                "Invalid elapsed time",
            )
            prior_elapsed = row["elapsed"]
            used[typ].update(batch)
            n_batches[typ] += 1
            n_rows[typ] += len(batch)
            n_events[typ] += events
    check(
        n_batches.total() == fit["steps"] == 2400
        and n_events.total() == fit["matched_events"],
        "Totals differ",
    )
    return dict(
        steps=dict(n_batches),
        matched_row_exposures=dict(n_rows),
        matched_events_including_end=dict(n_events),
        total_events=n_events.total(),
        unique_rows_seen={t: len(v) for t, v in used.items()},
        unique_unordered_head_gloss_contrasts_drawn=len(selected_pairs),
        seeded_head_only_suppressions=6
        * (n_batches["definition"] + n_batches["translation"]),
        every_step_task_event_count_rate_matches=True,
    )


def from_png(keys, bank):
    raw = BytesIO()
    data.strip(keys, bank).save(raw, format="PNG")
    with Image.open(BytesIO(raw.getvalue())) as im:
        decoded, tiles = model.read_image(im)
    check(
        decoded == keys and all(bank[k] == v for k, v in tiles.items()),
        "PNG differs from TRAIN ink",
    )
    return decoded


@torch.inference_mode()
def nll(net, inv, examples):
    out = []
    for h, x, g in examples:
        # One source per forward. Shift the true sequence ourselves and read the
        # selected logit directly, without calling the trainer's probe or loss.
        source = torch.tensor(
            [[model.DEFINE, *inv.ids_of(h), model.SEP, *inv.ids_of(x)]]
        )
        answer = inv.ids_of(g)
        prev = torch.tensor([[model.BOS, *answer]])
        mem, mask = net.encode(source)
        scores = net.decode(mem, mask, prev)[0]
        check(scores.dtype == torch.float32, "Expected CPU FP32 scores")
        wanted = net.address[torch.tensor([*answer, model.END])]
        check(bool((wanted >= 0).all()), "Unknown training gloss tile")
        losses = (
            torch.logsumexp(scores, dim=1) - scores[torch.arange(len(wanted)), wanted]
        )
        out.append(float(losses.double().mean()) - math.log1p(-1 / 1024))
    return out


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    fit = json.loads((MODEL / "fit.json").read_bytes())
    check(fit["seed"] == SEED, "Wrong seed")
    for p, h in fit["pins"].items():
        # The original training receipt names the workstation's absolute path.
        path = data.RECEIPT if Path(p).name == data.RECEIPT.name else ROOT / p
        check(sha(path) == h, f"Changed input {p}")
    for p, h in fit["files"].items():
        check(sha(MODEL / p) == h, f"Changed model file {p}")
    prep = json.loads(data.RECEIPT.read_bytes())
    check(
        sha(Path(data.__file__)) == prep["builder_sha256"], "Preparation loader changed"
    )
    rows = list(data.train())
    check(len({r["id"] for r in rows}) == len(rows), "Duplicate train rows")
    bank = data.palette()
    census, translated, groups = reconstruct(rows, fit, bank)
    accounting = ledger(rows, translated, groups, fit)
    stride = max(1, len(rows) // 128)
    indices = list(range(0, len(rows), stride))[:128]
    probes = [
        tuple(from_png(rows[i][k], bank) for k in ("head", "example", "gloss"))
        for i in indices
    ]
    inv = model.Inventory.load(MODEL)
    torch.manual_seed(SEED)
    initial = model.Writer(inv).eval()
    before = nll(initial, inv, probes)
    final, final_inv = model.Writer.load(MODEL, "cpu")
    parameters = sum(p.numel() for p in final.parameters())
    check(parameters == fit["parameters"], "Parameter count differs")
    after = nll(final, final_inv, probes)
    OUT.mkdir(parents=True, exist_ok=True)
    details = OUT / "probe.jsonl"
    records = [
        dict(
            index=i,
            id=rows[i]["id"],
            target_events=len(g) + 1,
            initial_nats=a,
            final_nats=b,
        )
        for i, (_, _, g), a, b in zip(indices, probes, before, after, strict=True)
    ]
    details.write_bytes(b"".join(data.native.line(x) for x in records))
    n = len(probes)
    a, b = map(lambda s: math.fsum(s) / n, (before, after))
    da = a - fit["train_probe_before"]
    db = b - fit["train_probe_after"]
    ok = max(abs(da), abs(db)) <= TOLERANCE
    result = dict(
        fit_sha256=sha(MODEL / "fit.json"),
        model_files_sha256=fit["files"],
        preparation_sha256=sha(data.RECEIPT),
        training_source_sha256=prep["files"]["train.jsonl.gz"],
        audit_source_sha256=sha(__file__),
        device="CPU float32, highest matmul precision, single example per forward",
        torch_version=torch.__version__,
        parameters=parameters,
        inventory=census,
        ledger=accounting,
        probe=dict(
            rows=n,
            stride=stride,
            first_zero_based=indices[0],
            last_zero_based=indices[-1],
            source_target_png_decodes=3 * n,
            target_events=sum(x["target_events"] for x in records),
            initial_mean_nats=a,
            final_mean_nats=b,
            change_nats=b - a,
            individual_rows_improved=sum(y < x for x, y in zip(before, after)),
            reported_initial=fit["train_probe_before"],
            reported_final=fit["train_probe_after"],
            initial_cpu_minus_reported=da,
            final_cpu_minus_reported=db,
            mean_tolerance_nats=TOLERANCE,
            within_tolerance=ok,
            per_example_sha256=sha(details),
        ),
        scope="TRAIN only. Deterministic batch reconstruction checked against ledger event totals on every update. Initial weights regenerated from seed; final state restored. No optimizer steps replayed.",
    )
    (OUT / "recount.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["probe"]))
    check(ok, "CPU endpoint mean differs from release beyond tolerance")


if __name__ == "__main__":
    main()
