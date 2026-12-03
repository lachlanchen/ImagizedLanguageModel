"""Measure exact splice supervision on two halves of the accepted WikiSplit training stream."""

from collections import Counter
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import islice
import json
import os
from pathlib import Path
import resource
import signal
from tempfile import TemporaryDirectory
from time import monotonic

if __name__ == "__main__":
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

from scripts.etym import prepare_clause_splice as data
from scripts.etym.audit_discourse_coverage import line, packed, read, require, save, sha

ROOT = data.ROOT
OUT = ROOT / "references/evidence/clause_opening_availability"
REG = ROOT / "references/clause_opening_availability_protocol.md"
PIN = "4d70a346e6a834f44adb5d960cab887822da41077856aeb675d192b32b2125fa"
HALF = 32768
BANK = 256


def bindings():
    require(sha(REG) == PIN, "Changed audit registration")
    prep_file = data.PUBLIC / "preparation.json"
    prep = read(prep_file)
    paths = {
        data.DATA / f"train.{k}.zip": prep["banks_sha256"][f"train.{k}.zip"]
        for k in ("sources", "targets")
    }
    loc = "train.locators.jsonl.gz"
    paths[data.PUBLIC / loc] = prep["locators_sha256"][loc]
    paths[Path(data.__file__)] = prep["code_sha256"]
    paths.update({ROOT / k: v for k, v in prep["renderer_sha256"].items()})
    from scripts.natural_reason_data import FONTS

    require(
        sha(FONTS[0]) == prep["primary_font_sha256"], "Changed native renderer font"
    )
    for p, h in paths.items():
        require(sha(p) == h, f"Changed training input: {p.name}")
    raw = data.pin_release("train.tsv.zip")
    return dict(
        protocol=PIN,
        registration_commit="424d3175eec14606b73df99cd0b90d2862fac903",
        preparation=sha(prep_file),
        script=sha(Path(__file__)),
        raw=raw,
        primary_font_sha256=prep["primary_font_sha256"],
        inputs={str(p.relative_to(ROOT)): v for p, v in paths.items()},
    )


@lru_cache(8192)
def ink_hash(w):
    return sha256(w).digest()


def cases(raw=False):
    # Each token is its native word digest paired with its original case-folded spelling.
    originals = data.originals("train")
    if raw:
        for sid, s, ts in originals:
            groups = [
                tuple((data.word_digest(t), t.casefold()) for t in text.split())
                for text in (s, *ts)
            ]
            yield sid, *groups, ts[1].split()
    else:
        for (sid, s, ts), (rid, text, targets) in zip(
            data.samples("train"), originals, strict=True
        ):
            require(sid == rid, "Unmatched training locator")
            groups = [
                tuple(
                    (ink_hash(w), t.casefold())
                    for w, t in zip(words, spelling.split(), strict=True)
                )
                for words, spelling in zip((s, *ts), (text, *targets), strict=True)
            ]
            yield sid, *groups, targets[1].split()


def equal(a, b, fold):
    return a[0] == b[0] or (fold and a[1] == b[1])


def first_ok(s, a, dot, fold=False):
    c = len(a) - 1
    return (
        0 < c < len(s)
        and equal(a[-1], dot, fold)
        and all(equal(x, y, fold) for x, y in zip(s, a[:-1]))
    )


def suffix(s, b, fold=False):
    n = 0
    for x, y in zip(reversed(s), reversed(b)):
        if not equal(x, y, fold):
            break
        n += 1
    return n


def sufficient(length, m):
    return length >= 3 and length * 2 >= m


def opening(s, a, b, dot):
    if not first_ok(s, a, dot):
        return None
    length = min(suffix(s, b), len(s) - len(a) + 1)
    if not sufficient(length, len(b)):
        return None
    return tuple(w[0] for w in b[: len(b) - length])


def raw_opening(s, a, b, dot):
    # Direct slice comparison, visiting legal resumes from earliest to latest.
    src, left, right = ([v[0] for v in g] for g in (s, a, b))
    cut = len(left) - 1
    if cut < 1 or src[:cut] + [dot[0]] != left:
        return None
    for r in range(cut, len(src)):
        retained = len(src) - r
        if retained < max(3, (len(right) + 1) // 2):
            break
        if right[-retained:] == src[r:]:
            return tuple(right[:-retained])
    return None


def learn(stream, dot, extract):
    counts = Counter()
    first = {}
    stats = Counter(pages=0, sufficient=0, over_four=0, counted=0)
    roster = sha256()
    for pos, (sid, s, a, b, forms) in enumerate(islice(stream, HALF), 1):
        stats["pages"] += 1
        roster.update(line(sid))
        key = extract(s, a, b, dot)
        if key is None:
            continue
        stats["sufficient"] += 1
        if len(key) > 4:
            stats["over_four"] += 1
            continue
        stats["counted"] += 1
        counts[key] += 1
        if key not in first:
            first[key] = (pos, sid, forms[: len(key)])
    require(stats["pages"] == HALF, "Incomplete bank half")
    if extract is raw_opening:
        # Counter preserves the original insertion order for frequency ties.
        ranked = [k for k, _ in counts.most_common() if k]
    else:
        ranked = sorted(
            (k for k in counts if k), key=lambda k: (-counts[k], first[k][0])
        )
    keys = [()] + ranked[: BANK - 1]
    entries = []
    for k in keys:
        pos, sid, forms = first.get(k, (None, None, []))
        entries.append(
            dict(
                words_sha256=[w.hex() for w in k],
                first_spelling=forms,
                pages=counts[k],
                first_ordinal=pos,
                first_id=sid,
            )
        )
    return dict(
        entries=entries,
        distinct_observed=len(counts),
        covered_observations=sum(counts[k] for k in keys),
        census=stats,
        roster_sha256=roster.hexdigest(),
    )


def copy_at_longest(s, b, cut, length, fold=False):
    # Shortening the retained suffix only extends the mandatory opening and
    # leaves its latest possible start (len(s)-len(b)) unchanged.
    length = min(length, len(s) - cut)
    if length < 1:
        return False
    needed = b[: len(b) - length]
    return any(
        all(equal(s[i + j], w, fold) for j, w in enumerate(needed))
        for i in range(len(s) - len(b) + 1)
    )


def diagnose(s, a, b, dot, bank):
    n, m, c = len(s), len(b), len(a) - 1
    first = first_ok(s, a, dot)
    folded_first = first_ok(s, a, dot, True)
    match = suffix(s, b)
    folded_match = suffix(s, b, True)
    take = min(match, n - c) if first else 0
    strong = first and sufficient(take, m)
    src = first and copy_at_longest(s, b, c, match)
    has = has_strong = False
    for width in range(min(m - 1, 4) + 1):
        kept = m - width
        if kept <= take and tuple(w[0] for w in b[:width]) in bank:
            has = True
            has_strong |= sufficient(kept, m)
    canonical = strong and m - take <= 4 and tuple(w[0] for w in b[: m - take]) in bank
    return dict(
        first=first,
        second_copy_alone=copy_at_longest(s, b, 1, match),
        sufficient_suffix_alone=sufficient(match, m),
        crosses_cut=first and match > take,
        upper=take > 0,
        upper_four=take > 0 and m - take <= 4,
        strong_upper=strong,
        strong_upper_four=strong and m - take <= 4,
        source_copy=src,
        bank=has,
        union=src or has,
        strong_source_copy=src and strong,
        strong_bank=has_strong,
        strong_union=(src and strong) or has_strong,
        canonical_strong_bank=canonical,
        first_fold_copy=folded_first and copy_at_longest(s, b, c, match),
        second_fold_copy=first and copy_at_longest(s, b, c, folded_match, True),
        both_fold_copy=folded_first and copy_at_longest(s, b, c, folded_match, True),
    )


def brute(s, a, b, dot, bank):
    """Enumerate source spans and suffixes independently on rerendered release tokens."""
    n, m = len(s), len(b)
    cut = len(a) - 1

    def same(left, right, relax):
        return len(left) == len(right) and all(
            x[0] == y[0] or (relax and x[1] == y[1]) for x, y in zip(left, right)
        )

    first = 0 < cut < n and same(s[:cut] + (dot,), a, False)
    folded = 0 < cut < n and same(s[:cut] + (dot,), a, True)
    outcomes = dict.fromkeys(
        (
            "second_copy_alone",
            "sufficient_suffix_alone",
            "crosses_cut",
            "upper",
            "upper_four",
            "strong_upper",
            "strong_upper_four",
            "source_copy",
            "bank",
            "union",
            "strong_source_copy",
            "strong_bank",
            "strong_union",
            "canonical_strong_bank",
            "first_fold_copy",
            "second_fold_copy",
            "both_fold_copy",
        ),
        False,
    )
    outcomes["first"] = first
    canonical_seen = False
    for r in range(n):
        size = n - r
        if size > m:
            continue
        tail = b[m - size :]
        if not same(s[r:], tail, True):
            continue
        exact_tail = same(s[r:], tail, False)
        strong = size >= 3 and 2 * size >= m
        if exact_tail and strong:
            outcomes["sufficient_suffix_alone"] = True
        if exact_tail and first and r < cut:
            outcomes["crosses_cut"] = True
        if not r:
            continue
        width = m - size
        opened = b[:width]

        def earlier(relax):
            return any(
                same(s[i : i + width], opened, relax) for i in range(r - width + 1)
            )

        copied = exact_tail and earlier(False)
        outcomes["second_copy_alone"] |= copied
        if r < cut:
            continue
        if folded and earlier(True):
            outcomes["both_fold_copy"] = True
            outcomes["second_fold_copy"] |= first
        outcomes["first_fold_copy"] |= folded and copied
        if not first or not exact_tail:
            continue
        literal = width <= 4 and tuple(x[0] for x in opened) in bank
        outcomes["upper"] = True
        outcomes["upper_four"] |= width <= 4
        outcomes["strong_upper"] |= strong
        outcomes["strong_upper_four"] |= strong and width <= 4
        outcomes["bank"] |= literal
        outcomes["source_copy"] |= copied
        outcomes["union"] |= copied or literal
        outcomes["strong_bank"] |= strong and literal
        outcomes["strong_source_copy"] |= strong and copied
        outcomes["strong_union"] |= strong and (copied or literal)
        if not canonical_seen:
            outcomes["canonical_strong_bank"] = strong and literal
            canonical_seen = True
    return outcomes


def tally(totals, flags):
    totals["counts"].update(flags)
    totals["first_by_second_copy"][
        f"{int(flags['first'])}/{int(flags['second_copy_alone'])}"
    ] += 1
    totals["first_by_sufficient_suffix"][
        f"{int(flags['first'])}/{int(flags['sufficient_suffix_alone'])}"
    ] += 1
    totals["individual_sides_incompatible_cut"] += (
        flags["first"] and flags["second_copy_alone"] and not flags["source_copy"]
    )
    for prefix in ("", "strong_"):
        key = (
            ("copy" if flags[prefix + "source_copy"] else "no_copy")
            + "/"
            + ("bank" if flags[prefix + "bank"] else "no_bank")
        )
        totals[prefix + "paired"][key] += 1


def empty_totals():
    return dict(
        counts=Counter(),
        first_by_second_copy=Counter(),
        first_by_sufficient_suffix=Counter(),
        paired=Counter(),
        strong_paired=Counter(),
        individual_sides_incompatible_cut=0,
    )


def audit(stage):
    from scripts.natural_reason_data import word

    dot = (ink_hash(word(".")), ".")
    optical = cases()
    bank = learn(optical, dot, opening)
    save(stage / "bank.json", bank)
    frozen = sha(stage / "bank.json")

    def load_keys():
        require(sha(stage / "bank.json") == frozen, "Changed literal bank")
        return {
            tuple(bytes.fromhex(h) for h in r["words_sha256"])
            for r in read(stage / "bank.json")["entries"]
        }

    keys = load_keys()
    totals = empty_totals()
    roster = sha256()
    seen = set()
    with packed(stage / "pages.jsonl.gz") as out:
        for sid, s, a, b, _ in optical:
            require(sid not in seen, "Duplicate comparison ID")
            seen.add(sid)
            f = diagnose(s, a, b, dot, keys)
            tally(totals, f)
            out.write(line(dict(id=sid, **f)))
            roster.update(line(sid))
    require(len(seen) == HALF, "Wrong comparison denominator")
    raw = cases(raw=True)
    second_bank = learn(raw, dot, raw_opening)
    require(second_bank == bank, "Raw bank entries, counts or training order differ")
    independent = empty_totals()
    count = 0
    with gzip.open(stage / "pages.jsonl.gz") as rows:
        for (sid, s, a, b, _), recorded in zip(raw, map(json.loads, rows), strict=True):
            flags = brute(s, a, b, dot, keys)
            require(
                recorded.pop("id") == sid and flags == recorded,
                f"Raw address or flags differ at {sid}",
            )
            tally(independent, flags)
            count += 1
    require(count == HALF and independent == totals, "Raw outcome totals disagree")
    return dict(
        bank_learning_pages=HALF,
        comparison_pages=count,
        bank_entries=len(keys),
        bank_sha256=frozen,
        pages_sha256=sha(stage / "pages.jsonl.gz"),
        comparison_roster_sha256=roster.hexdigest(),
        raw_bank_verified=True,
        raw_cases_verified=count,
        **totals,
    )


def main():
    start = monotonic()
    import fcntl
    from scripts.natural_reason_data import word

    word(".")
    # Imported torch libraries also map shared CUDA objects on this CPU workstation.
    # Limit extra address space to the remaining RSS budget after their import.
    vm = {
        f[0]: int(f[1]) * 1024
        for row in Path("/proc/self/status").read_text().splitlines()
        if (f := row.split())[0] in ("VmSize:", "VmRSS:")
    }
    cap = 4 << 30
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    limit = min(x for x in (vm["VmSize:"] + cap - vm["VmRSS:"], soft, hard) if x >= 0)
    resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
    signal.alarm(1200)
    verified = bindings()
    with TemporaryDirectory(dir=OUT.parent) as td:
        stage = Path(td) / OUT.name
        stage.mkdir()
        with (ROOT / "artifacts/clause_splice/availability.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            require(not OUT.exists(), f"Already published at {OUT}")
            result = audit(stage)
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
            require(
                rss < cap and monotonic() - start < 1200, "Registered budget exceeded"
            )
            result.update(
                bindings=verified,
                attribution="Wikipedia contributors via WikiSplit (Botha et al.), CC BY-SA 4.0.",
                cpu_cores=len(os.sched_getaffinity(0)),
                peak_rss_bytes=rss,
                seconds=monotonic() - start,
            )
            save(stage / "result.json", result)
            stage.rename(OUT)
    print(json.dumps(result["counts"], sort_keys=True))


if __name__ == "__main__":
    main()
