import numpy as np

from scripts.heji_posterior_reference import dense_trace, enumerate_paths, pair_checks, transition_from_counts


def test_complete_path_normalizer_sites_and_adjacent_pairs_with_missing_picture():
    p = np.array([.2, .3, .5])
    t = transition_from_counts(p, [[0, 9, 0], [0, 0, 4], [0, 0, 0]])
    assert np.array_equal(t[-1], p)
    e = np.array([[.6, .3, .1], p, [.1, .2, .7], [.15, .8, .05]]) / p
    trace = dense_trace(t, p, e)
    z, sites, pairs = enumerate_paths(t, p, e)
    assert np.allclose(trace.posterior, sites, rtol=0, atol=1e-14)
    assert abs(np.log(z) - trace.log_partition) < 1e-14
    for i, table in enumerate(pairs):
        got = trace.forward[i, :, None] * t * (e[i + 1] * trace.backward[i + 1]) / trace.scales[i + 1]
        assert np.allclose(got, table, rtol=0, atol=1e-14)
        assert max(pair_checks(t, e, trace, i, block=2).values()) < 1e-14
    assert not np.allclose(dense_trace(t, p, e[::-1]).posterior[::-1], sites)
    assert np.allclose(dense_trace(t, p, e[:1]).posterior[0], p * e[0])


def test_reversal_and_neutral_observations_measure_different_properties():
    p = np.array([.5, .5])
    reversible = transition_from_counts(p, [[5, 2], [2, 5]])
    e = np.array([[.2, 1.8], [1, 1], [1.7, .3]])
    a, b = dense_trace(reversible, p, e), dense_trace(reversible, p, e[::-1])
    assert np.allclose(a.posterior, b.posterior[::-1], rtol=0, atol=1e-14)
    assert abs(a.log_partition - b.log_partition) < 1e-14
    directional = transition_from_counts(p, [[0, 16], [0, 0]])
    forward = dense_trace(directional, p, np.eye(2))
    reverse = dense_trace(directional, p, np.eye(2)[::-1])
    assert np.array_equal(forward.posterior, reverse.posterior[::-1])
    assert not np.isclose(forward.log_partition, reverse.log_partition)
    neutral = dense_trace(directional, p, np.ones((3, 2)))
    assert abs(neutral.log_partition) < 1e-14
    assert not np.allclose(neutral.posterior, neutral.posterior[::-1])
    assert np.argmax(neutral.posterior[0]) == 0


def test_actual_scipy_reader_agrees_with_enumerated_paths_and_dense_timed_kernel():
    from scipy.sparse import csr_matrix

    from ilm.oracle_account_reader import Language
    from scripts.heji_posterior_reference import dense_from_edges, dense_posterior

    freq = np.array([2, 3, 5])
    raw = np.array([[0, 9, 0], [0, 0, 4], [0, 0, 0]])
    coo = csr_matrix(raw).tocoo()
    reader = Language(freq, coo.tocsr())
    p = freq / freq.sum()
    t = dense_from_edges(p, coo.row, coo.col, coo.data)
    assert np.array_equal(t, transition_from_counts(p, raw))
    q = np.array([[.6, .3, .1], p, [.1, .2, .7], [.15, .8, .05]])
    for seq in (q, q[::-1], q[:1], np.tile(p, (3, 1))):
        _, wanted, _ = enumerate_paths(t, p, seq / p)
        for actual in (reader.posterior(seq), dense_posterior(t, p, seq)):
            assert np.allclose(actual, wanted, rtol=0, atol=2e-14)
            assert np.array_equal(actual.argmax(axis=1), wanted.argmax(axis=1))
    tied = Language(np.ones(2), csr_matrix((2, 2), dtype=np.int64))
    all_equal = tied.posterior(np.full((3, 2), .5))
    assert np.array_equal(all_equal, np.full((3, 2), .5))
    assert all_equal.argmax(axis=1).tolist() == [0, 0, 0]
