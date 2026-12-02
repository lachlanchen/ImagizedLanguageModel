"""Fit the registered matched question readers and archive answers cut directly from entry pixels."""

from collections import Counter
import json
import time
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from safetensors.torch import load_file
import torch
from torch.nn import functional as F

from ilm.visual_lm.dictionary_stream import DictionaryStream
from scripts.etym.dictionary_parts import sha
from scripts.etym.dictionary_stream import (
    ARCHIVES,
    QUESTION_FILE,
    QUESTIONS,
    RESULTS,
    SEED,
    WEIGHTS,
    WORK,
    tile,
)
from scripts.train_dictionary_parts import write_json
from scripts.train_dictionary_stream import BATCH, checkpoint
from scripts.train_span_choice import gpu_owner
from scripts.evaluate_dictionary_stream import archive_cells

ARCHIVE = ARCHIVES / "dictionary_question_transfer.zip"
ARMS = ("repeated", "varied")


class Corpus:
    def __init__(self, rows, extra, net):
        self.rows = rows
        self.questions = {}
        for lang, forms in QUESTIONS.items():
            for k, q in enumerate(forms):
                self.questions[lang, k] = [
                    list(q[:2]),
                    list(q[:2]) + extra["train"][lang][k],
                    [q[0], q[2]] + extra["test"][lang][k],
                ]
        strings = [r["page"] for r in rows] + [
            q for groups in self.questions.values() for group in groups for q in group
        ]
        chars = sorted(set("".join(strings)))
        self.keys = {c: i + 1 for i, c in enumerate(chars)}
        self.ink = np.stack([np.zeros((32, 32), np.uint8)] + [tile(c) for c in chars])
        device = next(net.parameters()).device
        with torch.no_grad():
            self.features = torch.cat(
                [
                    net.optical(torch.from_numpy(a).to(device))
                    for a in np.array_split(self.ink, 1 + len(chars) // 128)
                ]
            )

        def encode(strings):
            lens = list(map(len, strings))
            ids = np.zeros((len(strings), max(lens)), np.int32)
            for j, s in enumerate(strings):
                ids[j, : len(s)] = [self.keys[c] for c in s]
            return torch.tensor(ids, device=device).long(), torch.tensor(
                lens, device=device
            )

        self.pages, self.lens = encode([r["page"] for r in rows])
        self.qstrings = sorted(
            {q for groups in self.questions.values() for group in groups for q in group}
        )
        self.queries, self.qlens = encode(self.qstrings)
        self.qindex = torch.tensor(
            [
                [self.qstrings.index(q) for q in group] + [0] * (12 - len(group))
                for groups in self.questions.values()
                for group in groups
            ],
            device=device,
        ).view(2, 2, 3, 12)
        self.langs = torch.tensor([int(r["lang"] == "zh") for r in rows], device=device)
        self.gold = torch.tensor(
            [
                [[p, p + len(a) - 1] for p, a in zip(r["pos"], r["answers"])]
                for r in rows
            ],
            device=device,
        )
        self.train = torch.tensor(
            [j for j, r in enumerate(rows) if not r["held"]], device=device
        )
        self.test = torch.tensor(
            [j for j, r in enumerate(rows) if r["held"]], device=device
        )

    def scores(self, net, idx, q):
        return net.spans(
            self.features[self.pages[idx]],
            self.lens[idx],
            self.features[self.queries[q]],
            self.qlens[q],
        )


def fit(net, corpus, arm):
    dest = WEIGHTS / (arm + ".safetensors")
    resume = WORK / (arm + "-questions.pt")
    net.load_state_dict(load_file(str(WEIGHTS / "reader.safetensors")))
    net.train()
    net.requires_grad_(False)
    net.question_gru.requires_grad_(True)
    net.boundary.requires_grad_(True)
    opt = torch.optim.AdamW((p for p in net.parameters() if p.requires_grad), lr=0.001)
    hist = []
    if resume.exists():
        prev = torch.load(resume, weights_only=False)
        net.load_state_dict(prev["net"])
        opt.load_state_dict(prev["opt"])
        hist = prev["epochs"]
    choose = ARMS.index(arm)
    for epoch in range(len(hist), 8):
        begin = time.monotonic()
        gen = torch.Generator(device="cuda").manual_seed(SEED + 1 + epoch)
        order = torch.randperm(len(corpus.train) * 2, device="cuda", generator=gen)
        loss_sum = torch.zeros((), device="cuda")
        for items in order.split(BATCH):
            idx, kind = corpus.train[items // 2], items % 2
            variant = torch.randint(
                2 if not choose else 12, (len(idx),), device="cuda", generator=gen
            )
            q = corpus.qindex[corpus.langs[idx], kind, choose, variant]
            out = corpus.scores(net, idx, q)
            start, end = corpus.gold[idx, kind].unbind(1)
            loss = (
                F.cross_entropy(out[:, :, 0], start)
                + F.cross_entropy(out[:, :, 1], end)
            ) / 2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            loss_sum += loss.detach() * len(idx)
        hist.append(
            dict(loss=float(loss_sum / len(order)), seconds=time.monotonic() - begin)
        )
        if (
            not np.isfinite(hist[-1]["loss"])
            or sum(r["seconds"] for r in hist) > 1800
            or torch.cuda.max_memory_allocated() > 12 * 1024**3
        ):
            raise RuntimeError("Fit exceeded registered bounds")
        print(arm, epoch + 1, hist[-1], flush=True)
        tmp = resume.with_suffix(".tmp")
        torch.save(dict(epochs=hist, net=net.state_dict(), opt=opt.state_dict()), tmp)
        tmp.replace(resume)
    checkpoint(net, dest)
    return dict(epochs=hist, weights=sha(dest))


@torch.inference_mode()
def evaluation(net, cs):
    names = ("familiar", "previous_probe", "new_1", "new_2", "new_3", "new_4")
    seen = set()
    result = {}
    rows = []
    tmp = ARCHIVE.with_suffix(".zip.tmp")
    with ZipFile(tmp, "w", ZIP_DEFLATED, compresslevel=3) as z:
        for arm in ARMS:
            net.load_state_dict(load_file(str(WEIGHTS / (arm + ".safetensors"))))
            net.eval()
            for ids in cs.test.split(BATCH):
                for query_id, name in enumerate(names):
                    predictions = []
                    qids = []
                    for k in range(2):
                        q = cs.qindex[cs.langs[ids], k, 2, query_id]
                        out = net.choose(cs.scores(net, ids, q))
                        predictions.append(out.cpu().tolist())
                        qids.append(q.cpu().tolist())
                    for j, index in enumerate(ids.cpu().tolist()):
                        r = cs.rows[index]
                        lang = r["lang"]
                        counts = (
                            result.setdefault(arm, {})
                            .setdefault(lang, {})
                            .setdefault(name, Counter())
                        )
                        counts["entries"] += 1
                        page = cs.ink[[cs.keys[c] for c in r["page"]]]
                        hits = []
                        meta = dict(
                            arm=arm,
                            lang=lang,
                            probe=name,
                            head=r["head"],
                            source_id=r["id"],
                            output=[],
                            target=[],
                            questions=[],
                            spans=[],
                        )
                        for k in range(2):
                            start, end = predictions[k][j]
                            a = r["pos"][k]
                            b = a + len(r["answers"][k])
                            emitted = page[start : end + 1]
                            target = page[a:b]
                            hits.append(np.array_equal(emitted, target))
                            meta["output"].append(archive_cells(z, seen, emitted))
                            meta["target"].append(archive_cells(z, seen, target))
                            meta["spans"].append([start, end])
                            query = cs.qstrings[qids[k][j]]
                            meta["questions"].append(
                                archive_cells(
                                    z, seen, cs.ink[[cs.keys[c] for c in query]]
                                )
                            )
                        counts["both"] += all(hits)
                        counts["q1"] += hits[0]
                        counts["q2"] += hits[1]
                        meta["page"] = archive_cells(z, seen, page)
                        rows.append(meta)
        z.writestr("records.json", json.dumps(rows, ensure_ascii=False))
    tmp.replace(ARCHIVE)
    return result


def main():
    dest = RESULTS / "variation.json"
    if dest.exists():
        raise FileExistsError("Frozen result exists")
    manifest = QUESTION_FILE
    assert (
        sha(WORK / "corpus.json")
        == json.loads((RESULTS / "fit.json").read_text())["corpus"]
    )
    net = DictionaryStream(512).cuda().eval()
    net.load_state_dict(load_file(str(WEIGHTS / "reader.safetensors")))
    cs = Corpus(
        json.loads((WORK / "corpus.json").read_text())["qa"],
        json.loads(manifest.read_text()),
        net,
    )
    fits = {arm: fit(net, cs, arm) for arm in ARMS}
    scores = evaluation(net, cs)
    passed = []
    for g in QUESTIONS:
        proportions = []
        for arm in ARMS:
            panels = scores[arm][g]
            fresh = [v for k, v in panels.items() if k.startswith("new_")]
            proportions.append(
                sum(v["both"] for v in fresh) / sum(v["entries"] for v in fresh)
            )
        repeated, varied = proportions
        familiar = [scores[a][g]["familiar"] for a in ARMS]
        passed.append(
            varied >= 0.5
            and varied - repeated >= 0.1
            and (familiar[1]["both"] - familiar[0]["both"]) / familiar[0]["entries"]
            >= -0.03
        )
    result = dict(
        fits=fits,
        scores=scores,
        passed=all(passed),
        archive=sha(ARCHIVE),
        manifest=sha(manifest),
        peak_bytes=torch.cuda.max_memory_allocated(),
    )
    write_json(dest, result)
    print(result["scores"], flush=True)


if __name__ == "__main__":
    with gpu_owner():
        main()
