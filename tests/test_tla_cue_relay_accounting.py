import gzip

import pytest

from scripts import account_tla_cue_relay as accounting
from scripts.etym import tla_translation_data as d


def test_costs_follow_the_same_png_through_different_arm_names(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "ROOT", tmp_path)
    for key in ("RELAY", "QWEN", "ASSESS", "OUT"):
        path = tmp_path / key
        path.mkdir()
        monkeypatch.setattr(accounting, key, path)

    def record(path, obj):
        path.write_bytes(d.dump(obj))
        return d.file_hash(path)

    def seal(root, files, bindings=None):
        return record(root / "freeze.json", dict(files=files, bindings=bindings or {}))

    votes = []
    pairs = []
    qfiles = {}
    rfiles = {}
    for split, prefix in (("dev", ""), ("test", "test_")):
        qrows = []
        rrows = []
        for i in range(16):
            id_ = f"{split}{i}"
            for target, mode, ballot_arm in (
                (qrows, "context", "full"),
                (rrows, "relay", "relay"),
            ):
                arm = dict(png=mode + id_, stop="eos")
                target.append(dict(id=id_, component=id_, arms={mode: arm}))
                votes.append(
                    dict(
                        id=id_,
                        component=id_,
                        arm=ballot_arm,
                        split=split,
                        **arm,
                        stopped_whole=(i == 0 and ballot_arm == "full"),
                    )
                )
            pairs.append(
                dict(
                    id=id_,
                    split=split,
                    pictured=dict.fromkeys(accounting.METRICS, 2),
                    relay=dict.fromkeys(accounting.METRICS, 1),
                )
            )
        name = prefix + "emissions.json"
        qfiles[name] = record(accounting.QWEN / name, dict(cases=qrows))
        rfiles[name] = record(accounting.RELAY / name, dict(cases=rrows))
    rfiles["cost.json"] = record(accounting.RELAY / "cost.json", dict(pairs=pairs))
    q = seal(accounting.QWEN, qfiles)
    relay = seal(accounting.RELAY, rfiles, {"QWEN/freeze.json": q})
    v = accounting.ASSESS / "judgments.jsonl.gz"

    def write_votes():
        v.write_bytes(
            gzip.compress(b"".join(d.dump(r) + b"\n" for r in votes), mtime=0)
        )
        return record(
            accounting.ASSESS / "result.json", dict(files={v.name: d.file_hash(v)})
        )

    record(accounting.OUT / "coverage.json", {})
    stats = accounting.score(relay, write_votes())
    assert (
        stats["relay_losses"] == 2
        and stats["pictured_whole"] == 2
        and stats["relay_whole"] == 0
    )
    assert stats["metrics"]["http_seconds"]["ratio_pictured_over_relay"] == 2
    votes[0]["png"] = "different"
    with pytest.raises(ValueError, match="different answer"):
        accounting.score(relay, write_votes())
