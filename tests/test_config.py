import os

import numba as nb
import numpy as np
import pytest

from ashdisperse.config import (get_available_cpus, get_num_threads,
                                set_default_threads, set_num_threads)


def test_available_cpus_bounds():
    assert 1 <= get_available_cpus() <= (os.cpu_count() or 1)


def test_default_threads_uses_all_logical_cpus():
    before = get_num_threads()
    try:
        set_default_threads()
        assert get_num_threads() == min(get_available_cpus(), nb.config.NUMBA_NUM_THREADS)
        set_default_threads(1)
        assert get_num_threads() == 1
    finally:
        set_num_threads(before)


def test_the_tests_check_array_bounds():
    # tests/conftest.py turns the checks on, if numba is not imported before it
    if os.environ["NUMBA_BOUNDSCHECK"] != "1":
        pytest.skip("NUMBA_BOUNDSCHECK is not 1")

    @nb.njit
    def item(a, i):
        return a[i]
    with pytest.raises(IndexError):
        item(np.zeros(3), 3)


def test_too_many_threads_uses_them_all():
    # (it used all but one)
    before = get_num_threads()
    most = min(os.cpu_count() or 1, nb.config.NUMBA_NUM_THREADS)
    try:
        with pytest.warns(UserWarning, match=f"only {most} available"):
            set_num_threads(most + 1)
        assert get_num_threads() == most
    finally:
        set_num_threads(before)
