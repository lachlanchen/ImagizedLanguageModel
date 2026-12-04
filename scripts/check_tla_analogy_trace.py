"""Recount directed edits from the TRAIN witness bank and the frozen native strips."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from scripts.etym import tla_translation_data as native


def require(condition, message):
    if not condition:
        raise ValueError(message)


def cells(words):
    return tuple(
        cell
        for i, word in enumerate(words)
        for cell in ((*word, None) if i + 1 < len(words) else word)
    )


@dataclass(frozen=True)
class Difference:
    left: tuple
    right: tuple
    old: tuple
    new: tuple

    @property
    def addresses(self):
        start = len(self.left)
        return ([start, start + len(self.old)], [start, start + len(self.new)])

    def eligible(self, blank, limit):
        return any(x != blank for x in self.left + self.right) and all(
            len(s) <= limit and any(x != blank for x in s) for s in (self.old, self.new)
        )


def difference(a, b):
    m = min(len(a), len(b))
    p = next((i for i in range(m) if a[i] != b[i]), m)
    s = next((j for j in range(1, m - p + 1) if a[-j] != b[-j]), m - p + 1) - 1
    return Difference(a[:p], a[len(a) - s :], a[p : len(a) - s], b[p : len(b) - s])


def flanks(left, right):
    return (left[-1] if left else None, right[0] if right else None)


@dataclass(frozen=True)
class Template:
    id: str
    component: str
    source: tuple
    target: tuple


@dataclass(frozen=True)
class Evidence:
    ids: tuple
    frame: tuple
    german: Difference


class Recount:
    """Use the frozen TRAIN pair roster, independently derive spans and rankings."""

    def __init__(self, rows, pairs):
        self.rows = {r.id: r for r in rows}
        require(len(self.rows) == len(rows), "Duplicate TRAIN id")
        self.targets = {r.target for r in rows}
        self.rules = defaultdict(list)
        for a, b, coordinates in pairs:
            src = difference(a.source, b.source)
            de = difference(a.target, b.target)
            bounds = (len(src.left), len(src.right), len(de.left), len(de.right))
            if coordinates is not None:
                require(bounds == coordinates, "TRAIN witness address mismatch")
            if src.eligible(None, 16) and de.eligible((), 8):
                self.rules[src.old, src.new].append(
                    Evidence((a.id, b.id), (src.left, src.right), de)
                )
            else:
                require(coordinates is None, "Inadmissible indexed TRAIN witness")

    @classmethod
    def load(cls, bank_path):
        with gzip.open(bank_path, "rt") as f:
            bank = json.load(f)
        keys = bank["native_keys"]

        def expand(seq):
            return tuple(tuple(keys[k] for k in w) for w in seq)

        rows = [
            Template(i, group, cells(expand(s)), expand(t))
            for i, group, s, t in bank["rows"]
        ]
        return cls(
            rows,
            ((rows[a], rows[b], tuple(bounds)) for a, b, *bounds in bank["witnesses"]),
        )

    def proposals(self, donor, query, src):
        rules = defaultdict(list)
        for witness in self.rules[src.old, src.new]:
            pair = [self.rows[i] for i in witness.ids]
            if all(
                r.component != donor.component and r.source not in (donor.source, query)
                for r in pair
            ):
                rules[witness.german.old, witness.german.new].append(witness)
        proposals = []
        for (old, new), proof in rules.items():
            support = len({w.frame for w in proof})
            for i in range(len(donor.target) - len(old) + 1):
                if donor.target[i : i + len(old)] != old:
                    continue
                left, right = donor.target[:i], donor.target[i + len(old) :]
                edge = flanks(left, right)
                agreements = (
                    sum(
                        a == b
                        for a, b in zip(edge, flanks(w.german.left, w.german.right))
                    )
                    for w in proof
                )
                proposals.append(
                    (
                        (support, max(agreements)),
                        i,
                        old,
                        new,
                        left + new + right,
                        {w.ids for w in proof},
                    )
                )
        return rules, proposals

    def check(self, query_png, result, base_png, answer_png):
        donor = self.rows[result["training_id"]]
        base, answer = native.read(base_png), native.read(answer_png)
        query = cells(native.read(query_png))
        require(base == donor.target, "Donor surface mismatch")
        require(
            result["stop"] == "end_of_template"
            and len(cells(answer)) == result["length"],
            "Stop or physical length mismatch",
        )
        require(
            result["verbatim_train"] == (answer in self.targets),
            "FIT membership mismatch",
        )
        changed = answer != base
        require(result["changed"] == changed, "Changed flag mismatch")
        src = difference(donor.source, query)
        tr = result["trace"]
        require(
            (tr["source_old"], tr["source_new"]) == src.addresses,
            "Source address mismatch",
        )
        rules, proposals = {}, []
        top = []
        mode = result["mode"]
        require(mode in {"edited", "retrieval", "shuffled"}, "Unknown mode")
        if mode == "retrieval":
            reason = "editing_disabled"
        elif donor.source == query:
            reason = "exact_source"
        elif not src.eligible(None, 16):
            reason = "outside_source_edit_class"
        else:
            rules, proposals = self.proposals(donor, query, src)
            rank = max((p[0] for p in proposals), default=None)
            top = [p for p in proposals if p[0] == rank]
            surfaces = {p[4] for p in top}
            require(len(surfaces) == len(top), "Noncanonical winning placements")
            if len(surfaces) > 1:
                reason = "tied_distinct_outputs"
                require(tr["tied_outputs"] == len(surfaces), "Tie count mismatch")
            elif top:
                reason = "supported"
            else:
                reason = "old_span_absent" if rules else "no_independent_witness"
        require(tr["reason"] == reason, "Decision reason mismatch")
        if reason == "supported":
            repl = tuple(map(tuple, tr["replacement"]))
            authentic = tuple(map(tuple, tr["authentic_replacement"]))
            start, end = tr["target_old"]
            selected = [
                p
                for p in top
                if p[1] == start and start + len(p[2]) == end and p[3] == authentic
            ]
            require(
                len(selected) == 1 and start == min(p[1] for p in top),
                "Winning address mismatch",
            )
            rank, _, _, _, true_surface, witnesses = selected[0]
            require(
                rank == (tr["support"], tr["boundary_agreement"]),
                "Support or boundary mismatch",
            )
            actual = list(map(tuple, tr["witness_ids"]))
            require(
                len(actual) == len(witnesses) and set(actual) == witnesses,
                "Witness roster mismatch",
            )
            require(
                (
                    tr["target_new"] == [start, start + len(repl)]
                    and answer == base[:start] + repl + base[end:]
                ),
                "Output reconstruction mismatch",
            )
            require(
                result["status"] == "edited"
                and tr["shuffle_identity"] == (repl == authentic),
                "Selected substitution flags mismatch",
            )
            origin, lo, hi = tr["replacement_train_address"]
            train_answer = self.rows[origin].target
            require(
                0 <= lo < hi <= len(train_answer) and repl == train_answer[lo:hi],
                "Unaddressed replacement",
            )
            if mode == "edited":
                observed = difference(base, answer)
                require(
                    observed.addresses == (tr["target_old"], tr["target_new"]),
                    "Native before/after alignment disagrees with claimed placement",
                )
                require(
                    answer == true_surface and repl == authentic,
                    "Wrong directed substitution",
                )
        else:
            status = "retrieved" if mode == "retrieval" else "fallback"
            require(result["status"] == status and not changed, "Copy failure")
            require(
                all(
                    tr[k] is None
                    for k in (
                        "target_old",
                        "target_new",
                        "replacement",
                        "authentic_replacement",
                        "boundary_agreement",
                    )
                )
                and tr["support"] == 0
                and not tr["witness_ids"],
                "Spurious selected edit",
            )
        return dict(
            reason=reason,
            changed=changed,
            rules=len(rules),
            placements=len(proposals),
            best_placements=len(top),
            best_surfaces=len({p[4] for p in top}),
            support=tr["support"],
            witnesses=len(tr["witness_ids"]),
        )


def paired_counts(rows):
    """A separate sealed assessment supplies both acceptances and optional route adjudication."""
    seen = set()
    counts = {k: Counter() for k in ("kept", "correct", "incorrect", "unjudged")}
    for row in rows:
        i, changed, route = row["id"], row["changed"], row["source_correct"]
        before, after = row["accept_copy"], row["accept_edit"]
        require(
            i not in seen
            and all(isinstance(v, bool) for v in (changed, before, after)),
            "Repeated row or invalid verdict",
        )
        seen.add(i)
        require(route is None or isinstance(route, bool), "Invalid source adjudication")
        require(
            changed or before == after, "Inconsistent grading of identical surfaces"
        )
        group = (
            "kept"
            if not changed
            else {True: "correct", False: "incorrect", None: "unjudged"}[route]
        )
        outcome = (
            ("both" if before else "gain")
            if after
            else ("loss" if before else "neither")
        )
        counts[group][outcome] += 1
    net = sum(c["gain"] - c["loss"] for c in counts.values())
    good = counts["correct"]
    floor = (
        good["gain"]
        - good["loss"]
        - counts["incorrect"].total()
        - counts["unjudged"].total()
    )
    require(net >= floor, "Paired floor violation")
    return dict(
        n=len(seen), by_source_identification=counts, net=net, conservative_floor=floor
    )


def audit_release(seal_path, expected, root):
    require(native.file_hash(seal_path) == expected, "Joint release digest mismatch")
    seal = json.loads(seal_path.read_bytes())
    bank_name = "models/tla_analogical_writer/bank.json.gz"
    require(
        native.file_hash(root / bank_name) == seal["bindings"][bank_name],
        "Unbound TRAIN bank",
    )
    recount = Recount.load(root / bank_name)
    reports = {}
    for split, prefix in (("dev", ""), ("test", "test_")):
        paths = [
            seal_path.parent / (prefix + name)
            for name in ("emissions.json", "pixels.zip")
        ]
        for p in paths:
            require(
                native.file_hash(p) == seal["files"][p.name], "Altered cohort member"
            )
        cases = json.loads(paths[0].read_bytes())["cases"]
        output = []
        with ZipFile(paths[1]) as z:

            def read_image(digest):
                raw = z.read(digest + ".png")
                require(sha256(raw).hexdigest() == digest, "Wrong PNG member")
                return raw

            ids = set()
            for case in cases:
                require(case["id"] not in ids, "Duplicate source")
                ids.add(case["id"])
                arm = case["arms"]["learned"]
                base = case["arms"]["nearest"]
                require(
                    base["png"] == arm["base_png"]
                    and arm["training_id"] == base["training_id"]
                    and base["mode"] == "retrieval"
                    and arm["mode"] == "edited",
                    "Comparators use different templates or modes",
                )
                report = recount.check(
                    read_image(case["source"]),
                    arm,
                    read_image(arm["base_png"]),
                    read_image(arm["png"]),
                )
                output.append(
                    dict(
                        id=case["id"],
                        component=case["component"],
                        source=case["source"],
                        copy=base["png"],
                        edit=arm["png"],
                        **report,
                    )
                )
        reports[split] = dict(
            cases=output, reasons=Counter(r["reason"] for r in output)
        )
    return dict(
        freeze_sha256=expected,
        train_bank_sha256=seal["bindings"][bank_name],
        cohorts=reports,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    frozen = sub.add_parser("release")
    frozen.add_argument("--seal", required=True, type=Path)
    frozen.add_argument("--sha256", required=True)
    frozen.add_argument("--root", type=Path, default=native.ROOT)
    paired = sub.add_parser("paired")
    paired.add_argument(
        "ledger", type=Path, help="JSON list of independently joined, adjudicated rows"
    )
    args = p.parse_args()
    output = (
        paired_counts(json.loads(args.ledger.read_bytes()))
        if args.command == "paired"
        else audit_release(args.seal, args.sha256, args.root)
    )
    print(json.dumps(output, indent=2))
