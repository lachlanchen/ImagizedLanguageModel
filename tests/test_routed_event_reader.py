"""Single-edge inference and the released band-page CLI. No estimator fitting."""

from hashlib import sha256
import json
import subprocess
import sys
from unittest.mock import Mock
from zipfile import ZipFile

import numpy as np
import pytest

from ilm.visual_lm.routed_event_reader import RoutedArgumentReader
from scripts import read_routed_arguments as cli
from scripts.read_event_arguments import ROLES

PRIMARY = cli.ROOT / "references/evidence/optical_event_arguments"
EXAMPLES = cli.DEFAULT.parent / "examples"


@pytest.mark.parametrize("donor", [None, 3])
def test_direct_skips_donor_and_preserves_arrays(donor):
    direct = (np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.3, 0.1, 0.4, 0.2]))
    callback = Mock(side_effect=AssertionError("Direct unexpectedly requested a donor"))
    a, u = RoutedArgumentReader.apply(
        callback, direct, (donor, None, None, [0, 0, 0, 1])
    )
    assert a is direct[0] and u is direct[1]
    callback.assert_not_called()


@pytest.mark.parametrize("donor_role", [0, 1])
@pytest.mark.parametrize("child_role", [0, 1])
def test_single_edge_transfers_full_distribution_and_preserves_other_role(
    donor_role, child_role
):
    words = (b"a", b"b", b"c")
    direct = (np.array([0.6, 0.1, 0.1, 0.2]), np.array([0.1, 0.6, 0.1, 0.2]))
    donor = (np.array([0.1, 0.3, 0.5, 0.1]), np.array([0.1, 0.1, 0.1, 0.7]))
    base = Mock()
    base.predict.side_effect = lambda w, i: {2: direct, 0: donor}[i]
    router = Mock()
    router.route.return_value = (
        np.int64(0),
        donor_role,
        child_role,
        [0.8, 0.1, 0.0, 0.1],
    )
    output = RoutedArgumentReader(base, router).predict(iter(words), 2)
    assert [call.args for call in base.predict.call_args_list] == [
        (words, 2),
        (words, 0),
    ]
    router.route.assert_called_once_with(words, 2)
    assert output[child_role] is donor[donor_role]
    assert output[1 - child_role] is direct[1 - child_role]


@pytest.mark.parametrize(
    "route",
    [
        (-1, 0, 0, [1, 0]),
        (2, 0, 0, [1, 0]),
        (0.0, 0, 0, [1, 0]),
        (0, None, 1, [1, 0]),
        (0, 1, -1, [1, 0]),
        (None, None, None, [1]),
    ],
)
def test_rejects_invalid_address_role_or_support_before_donor_lookup(route):
    with pytest.raises(ValueError):
        RoutedArgumentReader.apply(
            Mock(side_effect=AssertionError), ([0, 1], [1, 0]), route
        )


def test_rejects_donor_on_another_page_support():
    with pytest.raises(ValueError, match="support"):
        RoutedArgumentReader.apply(
            lambda _: ([0.2, 0.3, 0.5], [1, 0]), ([0, 1], [1, 0]), (0, 0, 1, [1, 0])
        )


def test_routed_cli_uses_registered_paths_and_outputs_original_role_ink(
    tmp_path, monkeypatch
):
    from ilm.visual_lm.natural_reason import picture
    from scripts.read_event_arguments import ink_png

    words = tuple(bytes([v]) * 1024 for v in (30, 70, 180))
    path = tmp_path / "page.png"
    picture(words).save(path)
    base, router = Mock(), Mock()
    base.predict.side_effect = lambda w, p: (
        ([0, 0, 0, 1], [0, 0, 1, 0]) if p == 2 else ([0, 0, 0, 1], [0, 0.75, 0, 0.25])
    )
    router.route.return_value = (0, 1, 0, [1, 0, 0, 0])
    base_load, router_load = Mock(return_value=base), Mock(return_value=router)
    monkeypatch.setattr(cli.ArgumentReader, "load", base_load)
    monkeypatch.setattr(cli.SubjectRouter, "load", router_load)
    out = tmp_path / "out"
    args = [str(path), str(out), "--predicate", "2"]
    cli.main(args)
    base_load.assert_called_once_with(cli.DEFAULT)
    router_load.assert_called_once_with(cli.ROOT / "models/subject_route/ink.pkl")
    router.route.assert_called_once_with(words, 2)
    roles = json.loads((out / "reading.json").read_bytes())["roles"]
    assert roles["actor"]["probabilities"] == [0, 0.75, 0, 0.25]
    assert roles["undergoer"]["probabilities"] == [0, 0, 1, 0]
    for role, index in zip(ROLES, (1, 2), strict=True):
        assert (out / f"{role}.png").read_bytes() == ink_png(picture([words[index]]))
    with pytest.raises(FileExistsError):
        cli.main(args)


@pytest.mark.parametrize(
    "published,case", [("band_source", "full_source"), ("band_reply", "actual_reply")]
)
def test_original_cli_against_frozen_band_examples(tmp_path, published, case):
    result = json.loads((PRIMARY / "result.json").read_bytes())
    receipt = (PRIMARY / "ink.json").read_bytes()
    assert sha256(receipt).hexdigest() == result["arms"]["ink"]
    ink = json.loads(receipt)
    archive = PRIMARY / "ink_examples.zip"
    for artifact in (archive, cli.DEFAULT):
        assert sha256(artifact.read_bytes()).hexdigest() == ink["files"][artifact.name]
    page = EXAMPLES / f"{published}.png"
    expected = ink["band"][case]
    assert sha256(page.read_bytes()).hexdigest() == expected["input_sha256"]
    out = tmp_path / "reading"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.read_event_arguments",
            str(page),
            str(out),
            "--clause",
            str(expected["clause"]),
            "--predicate",
            str(expected["predicate"]),
        ],
        check=True,
        cwd=cli.ROOT,
    )
    reading = json.loads((out / "reading.json").read_bytes())
    assert (reading["clause"], reading["predicate"], reading["words"]) == (
        expected["clause"],
        expected["predicate"],
        expected["n"],
    )
    with ZipFile(archive) as z:
        assert z.read(f"band/{case}/page.png") == page.read_bytes()
        for i, role in enumerate(ROLES):
            crop = (out / f"{role}.png").read_bytes()
            crop_hash = sha256(crop).hexdigest()
            assert crop_hash == sha256(z.read(f"band/{case}/{role}.png")).hexdigest()
            assert crop == (EXAMPLES / f"{published}_{role}.png").read_bytes()
            actual = reading["roles"][role]
            selected = expected["roles"][i]["pred"]
            assert actual["word"] == (None if selected == expected["n"] else selected)
            actual_bytes = np.asarray(actual["probabilities"], dtype="<f8").tobytes()
            expected_bytes = np.asarray(
                expected["distributions"][i], dtype="<f8"
            ).tobytes()
            posterior_hash = sha256(actual_bytes).hexdigest()
            assert posterior_hash == sha256(expected_bytes).hexdigest()
            print(f"{published} {role}: crop={crop_hash} posterior={posterior_hash}")
