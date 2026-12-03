"""Station decisions on constructed numbers and a real, isolated local Git remote."""

import itertools
import json
import subprocess
from types import SimpleNamespace

import pytest

from scripts import e79_station_certs as inbox
from scripts import e79_station_owner as station


def pair_results(pair, scales, reset):
    common = dict(
        signs_read=1 << 26,
        cells_log2=22,
        vector_numbers_a_side=256,
        measured=dict(first=1 << 25, last=(1 << 26) - 1),
    )
    diffs = [
        -0.04 if pair else -0.01,
        -0.02 if scales else -0.01,
        -0.008 if reset else 0,
    ]
    intervals = [dict(mean=x, lo=x - 0.001, hi=x + 0.001) for x in diffs]

    def arm(n):
        return dict(bits_per_token=n)

    p = 3 + diffs[0]
    r77 = dict(
        **common,
        protocol="references/pair_vectors_protocol.md",
        arms=dict(tok_pairs=arm(p), tok_gain=arm(3)),
        differences=dict(pairs_minus_gain=intervals[0]),
        predictions=dict(pairs_help=pair),
    )
    r78 = dict(
        **common,
        protocol="references/scale_vectors_protocol.md",
        arms=dict(
            tok_pairs=arm(p),
            tok_svec=arm(p + diffs[1]),
            tok_svec_reset=arm(p + diffs[1] + diffs[2]),
        ),
        differences=dict(
            svec_minus_pairs=intervals[1], svec_reset_minus_svec=intervals[2]
        ),
        predictions=dict(
            a_vector_a_scale_helps=scales, clearing_the_field_helps_on_top=reset
        ),
    )
    return r77, r78


@pytest.mark.parametrize(
    "flags,name",
    zip(
        itertools.product([False, True], repeat=3),
        ("e76", "e76", "e76s", "e76sr", "e77", "e77", "e78", "e78r"),
    ),
)
def test_all_registered_recipes(flags, name):
    assert station.choose_recipe(*pair_results(*flags))[0] == name


def test_upper_zero_and_certification():
    x, y = pair_results(True, True, True)
    x["differences"]["pairs_minus_gain"]["hi"] = 0
    with pytest.raises(station.Waiting, match="Published decision"):
        station.choose_recipe(x, y)
    x["predictions"]["pairs_help"] = False
    assert station.choose_recipe(x, y)[0] == "e76sr"
    y["arms"]["tok_pairs"]["cpu_seconds"] = 123
    with pytest.raises(station.Waiting, match="control differs"):
        station.choose_recipe(x, y)


def test_current_arm_ram_and_both_arms_disk_before_binding(tmp_path, monkeypatch):
    monkeypatch.setattr(station, "WORK", tmp_path)
    activ = tmp_path / "activation.json"
    monkeypatch.setattr(station, "ACTIVATION", activ)
    monkeypatch.setattr(station, "visual_reserve", lambda: 48)
    monkeypatch.setattr(station, "available", lambda: 59)
    plan = dict(resources={"24": dict(ram=12, disk=50), "25": dict(ram=17, disk=80)})
    with pytest.raises(station.Waiting, match="RAM"):
        station.run_arms(plan, None)
    monkeypatch.setattr(station, "available", lambda: 60)
    monkeypatch.setattr(
        station.shutil, "disk_usage", lambda path: SimpleNamespace(free=177)
    )
    with pytest.raises(station.Waiting, match="disk"):
        station.run_arms(plan, None)
    assert not activ.exists()


def test_missing_and_remote_certificates(tmp_path, monkeypatch):
    server = tmp_path / "producer"
    reader = tmp_path / "reader"
    work = tmp_path / "station"
    for path in (server, reader, work):
        path.mkdir()

    def git(path, *args):
        return (
            subprocess.check_output(
                ["git", "-C", str(path), *args], stderr=subprocess.PIPE
            )
            .decode()
            .strip()
        )

    git(server, "init", "-qb", "main")
    git(server, "config", "user.name", "test")
    git(server, "config", "user.email", "test@example.invalid")
    git(server, "commit", "--allow-empty", "-qm", "registration")
    base = git(server, "rev-parse", "HEAD")
    monkeypatch.setattr(inbox, "BASE", base)
    monkeypatch.setattr(
        inbox, "ORIGIN_URL_SHA256", inbox.sha256(str(server).encode()).hexdigest()
    )
    git(server, "branch", inbox.BRANCHES[0])
    git(reader, "init", "-qb", "main")
    git(reader, "remote", "add", "origin", str(server))
    paths = [station.E77, station.E78]

    def obtain():
        return inbox.certificates(reader, work, paths, station.choose_recipe)

    assert obtain() == ({}, (None, paths))
    initial = inbox.read(work / "certificate_fetch.json")
    git(server, "switch", "-q", inbox.BRANCHES[0])
    for path, result in zip(paths, pair_results(True, True, False)):
        file = server / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(result))
    git(server, "add", *paths)
    git(server, "commit", "-qm", "certify decisions")
    tip = git(server, "rev-parse", "HEAD")
    assert obtain() == ({}, (None, paths))
    assert inbox.read(work / "certificate_fetch.json") == initial
    monkeypatch.setattr(inbox, "PERIOD", 0)
    sources, choice = obtain()
    assert choice[0] == "e78"
    assert all(
        s["commit"] == tip and s["ref"].startswith(inbox.PREFIX)
        for s in sources.values()
    )
    assert not (reader / paths[0]).exists()
    assert git(reader, "for-each-ref", "--format=%(refname)").splitlines() == sorted(
        inbox.PREFIX + b for b in inbox.BRANCHES
    )
    git(reader, "remote", "remove", "origin")
    assert obtain() == (sources, choice)
    blob = work / "certificates" / (sources[paths[0]]["sha256"] + ".json")
    blob.write_bytes(b"{}")
    with pytest.raises(station.Waiting, match="Changed certificate"):
        obtain()


def test_pending_prerequisites_never_launch(tmp_path, monkeypatch):
    monkeypatch.setattr(station, "WORK", tmp_path)
    monkeypatch.setattr(station, "ATTEST", tmp_path / "missing.json")
    monkeypatch.setattr(station, "B", tmp_path / "B")
    monkeypatch.setattr(
        station, "certificates", lambda *_: ({}, (None, [station.E77, station.E78]))
    )
    with pytest.raises(station.Waiting, match="missing.json"):
        # Preserve the real root relationship for relative path reporting.
        monkeypatch.setattr(station, "ROOT", tmp_path)
        station.gates()


def test_resumed_activation_rederives_both_commands_and_costs(tmp_path, monkeypatch):
    monkeypatch.setattr(station, "WORK", tmp_path)
    monkeypatch.setattr(station, "PUBLIC", tmp_path)
    active = tmp_path / "activation.json"
    monkeypatch.setattr(station, "ACTIVATION", active)
    monkeypatch.setattr(station, "verify_arrays", lambda: {})
    monkeypatch.setattr(station, "room", lambda *_: None)
    monkeypatch.setattr(station, "snapshot", lambda _: tmp_path / "synthetic_core.py")
    hashes = {station.CORE: "test-core", station.MIXER: "test-mixer"}
    binding = dict(b_train_tokens=300_000_000, recipe="e76", core_sha256=hashes)
    inbox.put(
        tmp_path / "probe_test-core_test-mixer.json",
        dict(
            passed=True,
            code_sha256=hashes,
            probe_sha256=station.sha(station.ROOT / "scripts/e79_station_probe.py"),
        ),
    )
    inbox.put(
        tmp_path / "shape_plan.json",
        {"arrays": {"e76": {str(b): {"state_bytes": b * 100} for b in station.BITS}}},
    )
    calls = []

    def admit(cmd, **kwargs):
        bits = int(cmd[cmd.index("--bits") + 1])
        calls.append(bits)
        return json.dumps(
            dict(
                states_to_keep=11,
                state_bytes=100 * bits,
                resource_plan_bytes=3 * station.GIB,
                admitted_bytes=2 * station.GIB,
                disk_bytes_for_all_states=1500 * bits,
            )
        ).encode()

    monkeypatch.setattr(station.subprocess, "check_output", admit)
    with (tmp_path / "lock").open("w") as lock:
        first = station.activate(binding, lock)
        assert not active.exists()
        assert calls == [24, 25]
        inbox.put(active, first)
        assert station.activate(binding, lock) == first
        assert calls == [24, 25, 24, 25]
        first["commands"]["25"][2] = "assemble"
        inbox.put(active, first)
        with pytest.raises(station.Waiting, match="Saved activation differs"):
            station.activate(binding, lock)
