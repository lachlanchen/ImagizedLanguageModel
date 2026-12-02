import json
from pathlib import Path

import numpy as np
import pytest

from scripts import e77_pair_vectors as experiment


class State:
    def __init__(self, weight):
        self.weight = weight

    def save(self, directory):
        directory.mkdir()
        np.save(directory / "weights.npy", [self.weight])


@pytest.fixture
def state(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment, "ROOT", tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    path = data / "reader_state"
    experiment.checkpoint(State(1), path, [11], {"done": 1})
    return path


def assert_state(state, step):
    assert json.loads((state / "progress.json").read_text())["done"] == step
    assert np.load(state / "part.npy").tolist() == [11 * step]
    assert np.load(state / "weights.npy").tolist() == [step]


@pytest.mark.parametrize("break_before", ["reader_state", "reader_state_new"])
def test_restart_between_renames(state, break_before, monkeypatch):
    rename = Path.rename

    def interrupt(path, dest):
        if path.name == break_before:
            raise InterruptedError
        return rename(path, dest)

    with monkeypatch.context() as scoped:
        scoped.setattr(Path, "rename", interrupt)
        with pytest.raises(InterruptedError):
            experiment.checkpoint(State(2), state, [22], {"done": 2})
    experiment.recover(state)
    assert_state(state, 1 if break_before == "reader_state" else 2)
    assert not state.with_name("reader_state_old").exists()
    assert not state.with_name("reader_state_new").exists()


def test_damaged_staging_marker_retains_previous_steps(state):
    state.rename(state.with_name("reader_state_old"))
    partial = state.with_name("reader_state_new")
    partial.mkdir()
    np.save(partial / "part.npy", [22])
    (partial / "progress.json").write_text('{"done":')
    experiment.recover(state)
    assert_state(state, 1)
    experiment.checkpoint(State(2), state, [22], {"done": 2})
    assert_state(state, 2)
