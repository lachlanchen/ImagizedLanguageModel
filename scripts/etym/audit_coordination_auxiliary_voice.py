"""Audit voice-specific auxiliary evidence on the two pinned English UD training files."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha1, sha256
from io import BytesIO
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import os
import resource

from scripts.etym.audit_discourse_coverage import line, packed, read, require, save, sha

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/ud_english_roles_215"
OUT = ROOT / "references/evidence/coordination_auxiliary_voice"
REG = ROOT / "references/coordination_auxiliary_voice_protocol.md"
PIN = "c0f013c8efab05eae27ad6434d4a563e17473bc40fa32687e70fbb8018ea9a7e"
BLOBS = {
    "EWT": (
        "4dc8e10cf32352e11ab2c46e024b19853b91546e",
        "923bf1833b001b61ef4d269a7341f556330387e3",
        "ce36f8ca6af132ecb40c22dc6e2ecae2682425be",
        "547fb999d1fc888c7071f50a0cf6b7338eeae2fe",
    ),
    "GUM": (
        "34d01cb603867d0c085896e8286a0fe01229fa37",
        "8980d7d70ce8ac922e517016cf41473ce9fe630c",
        "fb35b8aaa6d08e3ac9e8e0c9163ebe198f4b1af3",
        "5fe53ed9f235f20fcab1b4d5d547185f75378d94",
    ),
}
SUB = {"nsubj", "nsubj:pass"}
BE = {"am", "is", "are", "was", "were"}
MOD = {"det", "amod", "compound", "flat", "fixed", "nummod", "goeswith"}
ACTIONS = (
    "omit",
    "retain_passive",
    "retain_progressive",
    "compatible_passive",
    "compatible_progressive",
)
SUBJECT = {"nsubj", "csubj", "expl"}
AUXILIARY = {"aux", "cop"}


def pins():
    require(sha(REG) == PIN, "Changed registration")
    official = read(ROOT / "references/evidence/natural_pictured_roles_v1/corpus.json")
    out = {}
    for corpus, (rev, *blobs) in BLOBS.items():
        require(rev == official["revisions"][corpus], "Revision mismatch")
        records = {}
        train = f"en_{corpus.lower()}-ud-train.conllu"
        base = f"https://github.com/UniversalDependencies/UD_English-{corpus}"
        for name, digest in zip(
            (train, "README.md", "LICENSE.txt"), blobs, strict=True
        ):
            raw = (RAW / corpus / name).read_bytes()
            h = sha256(raw).hexdigest()
            require(
                sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() == digest,
                "Official Git blob mismatch",
            )
            if name == train:
                require(
                    h == official["files"][corpus + "/" + name],
                    "Prior SHA-256 mismatch",
                )
            records[name] = dict(
                sha256=h,
                git_blob=digest,
                bytes=len(raw),
                url=f"{base}/blob/{rev}/{name}",
            )
        out[corpus] = dict(
            revision=rev,
            train=train,
            files=records,
            official_tree=f"https://api.github.com/repos/UniversalDependencies/UD_English-{corpus}/git/trees/{rev}",
        )
    return out


def blocks(stream):
    off = 0
    for blank, seq in groupby(stream, lambda b: not b.strip()):
        chunk = b"".join(seq)
        if not blank:
            yield off, chunk
        off += len(chunk)


@dataclass(frozen=True)
class Token:
    id: str
    form: str
    lemma: str
    upos: str
    xpos: str
    feats: str
    head: str
    rel: str
    deps: str
    misc: str


def subject_span(tokens, s):
    found = {s}
    for _ in range(len(tokens)):
        more = {
            t.id
            for t in tokens.values()
            if t.head in found
            and (
                t.rel.split(":")[0] in MOD
                or t.rel == "nmod:poss"
                or (t.rel == "case" and tokens[t.head].rel == "nmod:poss")
            )
        }
        if more <= found:
            break
        found.update(more)
    return sorted(map(int, found))


def index_edges(rows):
    basic, enh = defaultdict(list), defaultdict(list)
    for t in rows:
        if t.id.isdigit():
            basic[t.head].append((t.id, t.rel))
        for edge in t.deps.split("|"):
            h, sep, rel = edge.partition(":")
            if sep:
                enh[h].append((t.id, rel))
    return basic, enh


def select(edges, types):
    return sorted({(i, r) for i, r in edges if r.split(":")[0] in types})


def evidence(tokens, basic, enh, pid, cid):
    p, c = tokens[pid], tokens[cid]
    a, b = [select(basic[n], SUBJECT) for n in (pid, cid)]
    e1, e2 = [select(enh[n], SUBJECT) for n in (pid, cid)]
    a1, a2 = [select(basic[n], AUXILIARY) for n in (pid, cid)]
    x1, x2 = [select(enh[n], AUXILIARY) for n in (pid, cid)]
    row = dict(
        first=int(pid),
        second=int(cid),
        basic_subjects=[a, b],
        enhanced_subjects=[e1, e2],
        basic_auxiliaries=[a1, a2],
        enhanced_auxiliaries=[x1, x2],
        first_aux_forms=[[int(i), tokens[i].form, tokens[i].lemma, r] for i, r in a1],
        predicate_tags=[[t.xpos, t.feats] for t in (p, c)],
        action="unknown",
    )

    def stop(reason):
        row["reason"] = reason
        return row

    if len(a) != 1 or a[0][1] not in SUB:
        return stop("first_basic_subject_missing_multiple_or_outside_relation")
    s, rel1 = a[0]
    if int(s) >= int(pid) or tokens[s].upos not in {"NOUN", "PROPN"}:
        return stop("first_subject_not_earlier_common_or_proper_noun")
    if b:
        return stop("conjunct_has_basic_subject_or_expletive")
    if e1 != a:
        return stop("first_enhanced_subject_missing_or_conflicting")
    if not e2:
        return stop("no_enhanced_second_subject")
    if len(e2) != 1 or e2[0][0] != s or e2[0][1] not in SUB:
        return stop("different_multiple_or_unsupported_second_subject")
    rel2 = e2[0][1]
    span = subject_span(tokens, s)
    row.update(
        relations=[rel1, rel2], subject=int(s), subject_upos=tokens[s].upos, span=span
    )
    if len(a1) != 1:
        return stop("no_single_first_auxiliary")
    aux, arel = a1[0]
    t = tokens[aux]
    if not (
        t.lemma.lower() == "be"
        and t.form.lower() in BE
        and t.upos == "AUX"
        and int(s) < int(aux) < int(pid)
    ):
        return stop("first_auxiliary_not_intervening_finite_be")
    row["be"] = int(aux)
    row["passive_to_plain"] = (
        rel1 == "nsubj:pass" and arel == "aux:pass" and rel2 == "nsubj"
    )
    if span != list(range(span[0], span[-1] + 1)) or span[-1] >= int(aux):
        return stop("no_contiguous_pre_auxiliary_subject_span")
    row.update(adjacent=span[-1] + 1 == int(aux), initial=span[0] == 1)
    if x1 != a1:
        return stop("first_enhanced_auxiliary_missing_or_conflicting")
    if a2 or any(i != aux for i, r in x2):
        return stop("separate_second_auxiliary_or_copula")
    if x2 and x2 != a1:
        return stop("conflicting_enhanced_auxiliary_relation")
    passive = (
        rel1 == "nsubj:pass"
        and arel == "aux:pass"
        and "Voice=Act" not in p.feats
        and "VerbForm=Fin" not in p.feats
    )
    active = (
        rel1 == "nsubj"
        and arel == "aux"
        and p.xpos == "VBG"
        and "Voice=Pass" not in p.feats
    )
    if (
        passive
        and rel2 == "nsubj"
        and c.xpos in {"VBD", "VBP", "VBZ"}
        and "VerbForm=Fin" in c.feats.split("|")
        and "Voice=Pass" not in c.feats
        and not x2
    ):
        row["action"] = "omit"
    elif (
        passive
        and rel2 == "nsubj:pass"
        and c.xpos == "VBN"
        and "Voice=Act" not in c.feats
        and "VerbForm=Fin" not in c.feats
    ):
        row["action"] = "retain_passive" if x2 else "compatible_passive"
    elif active and rel2 == "nsubj" and c.xpos == "VBG" and "Voice=Pass" not in c.feats:
        row["action"] = "retain_progressive" if x2 else "compatible_progressive"
    else:
        return stop("voice_or_morphology_insufficient_or_conflicting")
    return row


class Counts:
    def __init__(self):
        self.actions = Counter()
        self.reasons = Counter()
        self.matrix = Counter()
        self.groups = defaultdict(lambda: defaultdict(set))
        self.adjacent = Counter()
        self.initial = Counter()
        self.proper = Counter()
        self.surfaces = defaultdict(Counter)
        self.passive_plain = Counter()

    def add(self, r, t):
        action = r["action"]
        self.actions[action] += 1
        if action == "unknown":
            self.reasons[r["reason"]] += 1
        if "relations" in r:
            self.matrix[" / ".join(r["relations"])] += 1
        if r.get("passive_to_plain"):
            self.passive_plain[r.get("reason", action)] += 1
        g = self.groups[action]
        g["documents"].add((r["corpus"], r["document"]))
        for key in ("first", "second", "subject", "be"):
            if key in r:
                form = t[str(r[key])].form
                if form != "_":
                    g[key + "_forms"].add(form)
        if r.get("span"):
            forms = tuple(t[str(i)].form for i in r["span"])
            if "_" not in forms:
                g["subject_spans"].add(forms)
        if "be" in r:
            self.surfaces[action][t[str(r["be"])].form] += 1
        self.proper[action] += r.get("subject_upos") == "PROPN"
        self.adjacent[action] += r.get("adjacent", False)
        self.initial[action] += r.get("initial", False)

    def result(self):
        return dict(
            actions={a: self.actions[a] for a in (*ACTIONS, "unknown")},
            reasons=self.reasons,
            shared_subject_relations=self.matrix,
            earlier_passive_plain_second=self.passive_plain,
            groups={
                a: dict(
                    distinct={
                        k: len(self.groups[a][k])
                        for k in (
                            "documents",
                            "first_forms",
                            "second_forms",
                            "subject_forms",
                            "subject_spans",
                            "be_forms",
                        )
                    },
                    proper_heads=self.proper[a],
                    adjacent=self.adjacent[a],
                    initial=self.initial[a],
                    be_forms=self.surfaces[a],
                )
                for a in (*ACTIONS, "unknown")
            },
        )


def image_test(stage, name, tokens, row, docmeta):
    from PIL import Image
    from ilm.visual_lm.natural_reason import picture, read_runs
    from scripts.etym.prepare_clause_splice import render, Unrenderable
    from scripts.read_event_arguments import ink_png

    if not row.get("be") or not row.get("span"):
        return None
    lo, hi = row["span"][0], row["second"]
    if hi - lo + 1 > 24:
        return None
    if any(t.form == "_" for t in tokens.values()):
        return None
    try:
        original = tuple(render(t.form) for t in tokens.values())
    except Unrenderable:
        return None

    def recover(blob):
        with Image.open(BytesIO(blob)) as im:
            return tuple(w for runs in read_runs(im) for w in runs)

    full = ink_png(picture(original))
    src = recover(full)
    require(src == original, "Full native source replay")
    files = {}
    for key, ids in (
        ("source", list(range(lo, hi + 1))),
        ("subject", row["span"] + [hi]),
        ("subject-be", row["span"] + [row["be"], hi]),
    ):
        blob = ink_png(picture([src[i - 1] for i in ids]))
        path = stage / (name + "-" + key + ".png")
        path.write_bytes(blob)
        require(
            recover(path.read_bytes()) == tuple(original[i - 1] for i in ids),
            "Addressed PNG differs",
        )
        files[key] = dict(file=path.name, sha256=sha(path), source_ids=ids)
    annotated_ids = sorted({*row["span"], row["first"], hi, row["be"]})
    return dict(
        **row,
        excerpt=" ".join(t.form for i, t in tokens.items() if lo <= int(i) <= hi),
        words=[vars(tokens[str(i)]) | {"misc": "_"} for i in annotated_ids],
        source_metadata=docmeta,
        full_source_png_sha256=sha256(full).hexdigest(),
        files=files,
    )


def run():
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    start = monotonic()
    require(not OUT.exists(), "Audit already published")
    sources = pins()
    counts = {k: Counts() for k in ("all", *BLOBS)}
    denominators = defaultdict(Counter)
    chosen = defaultdict(set)
    examples = []
    near = None
    with TemporaryDirectory(dir=OUT.parent) as td:
        stage = Path(td) / "audit"
        stage.mkdir()
        with packed(stage / "training.jsonl.gz") as ledger:
            for corpus, info in sources.items():
                name = info["train"]
                docs = set()
                document = None
                with (RAW / corpus / name).open("rb") as f:
                    for off, blob in blocks(f):
                        ss = blob.decode().splitlines()
                        meta = dict(
                            s[2:].split(" = ", 1)
                            for s in ss
                            if s.startswith("# ") and " = " in s
                        )
                        if "newdoc id" in meta:
                            document = meta["newdoc id"]
                            docmeta = {
                                k: v
                                for k, v in meta.items()
                                if k
                                in {
                                    "meta::author",
                                    "meta::sourceURL",
                                    "meta::title",
                                    "newdoc id",
                                }
                            }
                        require(
                            document and "sent_id" in meta,
                            "Missing document or sentence",
                        )
                        docs.add(document)
                        rows = [
                            Token(*s.split("\t"))
                            for s in ss
                            if not s.startswith("#") and "-" not in s.split("\t", 1)[0]
                        ]
                        tokens = {t.id: t for t in rows if t.id.isdigit()}
                        require(
                            list(map(int, tokens)) == list(range(1, len(tokens) + 1)),
                            "Noncontiguous word IDs",
                        )
                        denominators[corpus]["sentences"] += 1
                        basic, enh = index_edges(rows)
                        for c in tokens.values():
                            if not (
                                c.upos == "VERB"
                                and c.rel.split(":")[0] == "conj"
                                and c.head in tokens
                                and int(c.head) < int(c.id)
                                and tokens[c.head].upos == "VERB"
                            ):
                                continue
                            r = evidence(tokens, basic, enh, c.head, c.id)
                            r.update(
                                corpus=corpus,
                                file=name,
                                document=document,
                                sent_id=meta["sent_id"],
                                offset=off,
                                length=len(blob),
                                block_sha256=sha256(blob).hexdigest(),
                            )
                            ledger.write(line(r))
                            for group in ("all", corpus):
                                counts[group].add(r, tokens)
                            a = r["action"]
                            kind = (
                                "retain"
                                if a.startswith("retain_")
                                else "compatible"
                                if a.startswith("compatible_")
                                else a
                            )
                            eligible = (
                                kind != "unknown"
                                and len(chosen[kind]) < 2
                                and (corpus, document) not in chosen[kind]
                            )
                            is_near = (
                                r.get("passive_to_plain")
                                and a == "unknown"
                                and near is None
                            )
                            if eligible or is_near:
                                key = (
                                    "near"
                                    if is_near
                                    else kind + str(len(chosen[kind]) + 1)
                                )
                                witness = image_test(stage, key, tokens, r, docmeta)
                                if witness:
                                    if is_near:
                                        near = witness
                                    else:
                                        chosen[kind].add((corpus, document))
                                        examples.append(witness)
                denominators[corpus]["documents"] = len(docs)
        if near:
            if not counts["all"].actions["omit"]:
                examples.append(near)
            else:
                for item in near["files"].values():
                    (stage / item["file"]).unlink()
        save(stage / "examples.json", examples)
        save(
            stage / "counts.json",
            dict(
                registration_sha256=PIN,
                script_sha256=sha(Path(__file__)),
                sources=sources,
                denominators=denominators,
                counts={k: v.result() for k, v in counts.items()},
                ledger_sha256=sha(stage / "training.jsonl.gz"),
                examples_sha256=sha(stage / "examples.json"),
                addresses="Integer CoNLL-U word IDs, one-based inclusive. Source offsets are zero-based uncompressed bytes.",
                seconds=monotonic() - start,
                peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                * 1024,
                affinity=sorted(os.sched_getaffinity(0)),
            ),
        )
        require(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 <= 2 << 30,
            "Memory limit exceeded",
        )
        stage.rename(OUT)


if __name__ == "__main__":
    run()
