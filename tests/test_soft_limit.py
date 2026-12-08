import numpy as np

from sonify.sonify import _soft_limit


def test_soft_limit():
    lim = 2e-6
    data = np.linspace(-1e-3, 1e-3, 1001)  # Much larger than lim
    limited = _soft_limit(data, lim)
    assert np.abs(limited).max() <= lim  # Never exceeds the limit
    np.testing.assert_array_equal(np.sign(limited), np.sign(data))  # Same polarity
    assert np.all(np.diff(limited) >= 0)  # Preserves ordering (monotonic)
    small = np.array([-1e-9, 0, 1e-9])  # Much smaller than lim
    np.testing.assert_allclose(_soft_limit(small, lim), small, rtol=1e-6)
