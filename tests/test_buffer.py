import numpy as np

from photodiode_monitor.buffer import RingBuffer


def test_matches_a_plain_array_through_many_wraps():
    rng = np.random.default_rng(0)
    ring, everything = RingBuffer(97), np.empty(0)
    for _ in range(300):
        chunk = rng.normal(size=rng.integers(0, 250))
        ring.append(chunk)
        everything = np.r_[everything, chunk]
        oldest = max(0, len(everything) - 97)
        assert (ring.total, ring.oldest) == (len(everything), oldest)
        start = int(rng.integers(0, len(everything) + 1))
        stop = int(rng.integers(start, len(everything) + 1))
        first, values = ring.read(start, stop)
        assert np.array_equal(values, everything[max(start, oldest):stop])
        if len(values):
            assert first == max(start, oldest)
        first, values = ring.last(50)
        assert np.array_equal(values, everything[-50:] if len(everything) else [])


def test_columns():
    ring = RingBuffer(3, columns=2)
    ring.append([[1, 2], [3, 4], [5, 6], [7, 8]])
    assert ring.last(10)[1].tolist() == [[3, 4], [5, 6], [7, 8]]
