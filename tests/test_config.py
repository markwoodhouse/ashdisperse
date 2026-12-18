import ast
import os
import subprocess
import sys
from pathlib import Path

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


@pytest.mark.parametrize("banded", [True, False])
def test_one_blas_thread_in_a_solve(banded):
    # with BLAS loaded, and all the CPUs its threads, before ashdisperse
    # (each of numba's threads then called a BLAS with as many threads)
    code = f"""
import numpy as np
import scipy.linalg.cython_lapack
from threadpoolctl import threadpool_info
def threads():
    return [i["num_threads"] for i in threadpool_info() if i["user_api"] == "blas"]
import ashdisperse as ad
from ashdisperse import ashdisperse as module
name = "ade_ft_refine_banded" if {banded} else "ade_ft_refine"
class Stop(Exception):
    pass
def solver(*args):
    print(threads())
    raise Stop
setattr(module, name, solver)
p = ad.load_parameters("examples/hekla.toml")
ad.update_parameters(p, Nx_log2=4, Ny_log2=4, banded={banded})
from ashdisperse.met.met import MetData
met = MetData()
met.set_zuv_data(np.array([0.0, 30e3]), np.full(2, 10.0), np.zeros(2))
before = threads()
try:
    ad.solve(p, met)
except Stop:
    print(before, threads())
"""
    env = {k: v for k, v in os.environ.items() if not k.endswith("_NUM_THREADS")}
    repo = Path(__file__).resolve().parents[1]
    out = subprocess.run([sys.executable, "-W", "ignore", "-c", code], cwd=repo, env=env,
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    during, after = out.stdout.strip().splitlines()[-2:]
    during = ast.literal_eval(during)
    before, after = ast.literal_eval("[" + after.replace("] [", "], [") + "]")
    if not during:
        pytest.skip("threadpoolctl does not know this BLAS library")
    assert set(during) == {1}
    assert after == before
    assert max(before) > 1 or os.cpu_count() == 1


def test_import_uses_every_cpu():
    code = ("import numba, ashdisperse\n"
            "from ashdisperse.config.config import get_available_cpus\n"
            "print(numba.get_num_threads(), "
            "min(get_available_cpus(), numba.config.NUMBA_NUM_THREADS))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         check=True).stdout.split()
    assert out[0] == out[1]


def test_threading_layer_can_be_chosen_after_import():
    # importing ashdisperse does not start numba's threads
    code = ("import ashdisperse as ad, numba as nb\n"
            "ad.config.set_threading_layer('workqueue')\n"
            "@nb.njit(parallel=True)\n"
            "def f(n):\n"
            "    s = 0.0\n"
            "    for i in nb.prange(n):\n"
            "        s += i\n"
            "    return s\n"
            "f(10)\n"
            "print(nb.threading_layer())\n")
    env = {k: v for k, v in os.environ.items() if k != "NUMBA_THREADING_LAYER"}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    assert out.stdout.strip().splitlines()[-1] == "workqueue"


def test_moved_names_still_work_with_a_warning():
    import importlib

    import ashdisperse as ad
    for name, module in ad._MOVED.items():
        assert name not in vars(ad), name
        with pytest.warns(DeprecationWarning, match=f"has moved to {module}.{name}"):
            obj = getattr(ad, name)
        assert obj is getattr(importlib.import_module(module), name)
    with pytest.raises(AttributeError):
        ad.no_such_name
    assert ad.utm_epsg(-6.1, 105.4) == 32748 and ad.utm_epsg(63.98, -19.67) == 32627
