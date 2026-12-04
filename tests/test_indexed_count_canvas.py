from types import SimpleNamespace

import numpy as np
import pytest

from ilm.indexed_count_canvas import SurfaceIndex


@pytest.mark.parametrize("extra", [
    (), (b"a", b"f"), (b"b",b"b",b"d"), (b"a",b"aa",b"c",b"cc",b"f"),
])
def test_union_ranks_equal_complete_sort(extra):
    known=(b"b",b"d",b"e")
    model=SimpleNamespace(sorted_words=known,sorted_ranks={w:i for i,w in enumerate(known)})
    index=SurfaceIndex(model,set(extra))
    expected=tuple(sorted(set(known).union(extra)))
    assert tuple(index)==expected
    assert dict(index)=={w:i for i,w in enumerate(expected)}
    assert (np.arange(len(known))+index.shifts[:len(known)]).tolist()==[index[w] for w in known]
    assert index.get(b"missing") is None
