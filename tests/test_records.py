"""Tests of ashdisperse.records: plain Python classes that compiled functions
can take."""
import copy
import pickle
import sys

import numpy as np
import pytest
from numba import boolean, float64, int64, njit, prange
from numba.types import unicode_type

from ashdisperse.records import FloatList, IntList, optional_record, record


@record({"scale": float64, "name": unicode_type})
class Inner:
    def __init__(self, scale, name="inner"):
        self.scale = scale
        self.name = name


@record({"n": int64, "on": boolean, "x": float64[::1], "values": FloatList, "counts": IntList,
         "inner": optional_record(Inner)})
class Outer:
    factor = 2.0        # a class attribute: for Python only

    def __init__(self, x):
        self.n = 3
        self.on = True
        self.x = x
        self.values = []
        self.counts = []
        self.inner = None

    @property
    def total(self):
        return self.x.sum()

    def scaled(self, i, by=2.0):
        """by x[i], times the inner scale"""
        return by * self.x[i] * self.inner.scale


@njit
def _read(o):
    s = o.total + o.n + o.scaled(1) + o.scaled(0, by=10.0)
    for v in o.values:
        s += v
    for c in o.counts:
        s += c
    if o.inner.name == "b":
        s += 1000.0
    return s


@njit
def _has_inner(o):
    return o.inner is not None


@njit(parallel=True)
def _in_threads(o, n):
    out = np.zeros(n)
    for i in prange(n):
        out[i] = o.scaled(i % o.x.size) + o.values[0]
    return out


@njit
def _write(o):
    o.x[0] = -1.0       # arrays are shared with Python
    o.n = 99            # the compiled function's own copy


def _outer():
    o = Outer(np.array([1.0, 2.0, 4.0]))
    o.values.append(0.5)
    o.values.append(1)          # an int in the list: a float in compiled code
    o.counts = [1, 2]
    return o


def test_compiled_functions_read_records():
    o = _outer()
    assert not _has_inner(o)
    o.inner = Inner(3.0)
    assert _has_inner(o)
    python = o.total + 3 + o.scaled(1) + o.scaled(0, by=10.0) + 1.5 + 3
    assert _read(o) == python
    o.inner.name = "b"          # changes made in Python are seen by the next call
    o.values[0] = 2.5
    assert _read(o) == python + 1000.0 + 2.0
    assert np.array_equal(_in_threads(o, 50), [2.0 * o.x[i % 3] * 3.0 + 2.5 for i in range(50)])


def test_compiled_functions_share_arrays_only():
    o = _outer()
    _write(o)
    assert o.x[0] == -1.0 and o.n == 3


def test_attributes_have_their_type():
    o = Outer([1, 2])
    assert o.x.dtype == np.float64
    o.n = np.int32(4)
    assert type(o.n) is int
    o.values = np.array([1, 2])
    assert o.values == [1.0, 2.0] and all(type(v) is float for v in o.values)
    with pytest.raises(AttributeError, match="no attribute 'm'"):
        o.m = 1
    with pytest.raises(AttributeError, match="total cannot be set"):
        o.total = 1.0
    with pytest.raises(ValueError, match="Outer.x"):
        o.x = np.zeros((2, 2))
    with pytest.raises(TypeError, match="Outer.inner"):
        o.inner = "inner"
    del o.n
    with pytest.raises(AttributeError, match="Outer.n is not set"):
        _has_inner(o)


def test_records_copy_and_pickle():
    o = _outer()
    o.inner = Inner(3.0)
    for q in (copy.deepcopy(o), pickle.loads(pickle.dumps(o))):
        assert q.x is not o.x and _read(q) == _read(o)


def test_type_is_the_same_in_every_process():
    # named by the class, without an address, and pickled by reference to it:
    # numba's cache finds functions by the types of their arguments
    t = Outer._numba_type_
    assert t.name == f"{__name__}.Outer"
    assert pickle.loads(pickle.dumps(t)) is t


def test_calls_release_the_records():
    # a compiled function holds references to the arrays while it runs
    o = _outer()
    o.inner = Inner(3.0)
    _read(o), _in_threads(o, 4)
    before = sys.getrefcount(o.x), sys.getrefcount(o.inner), sys.getrefcount(o)
    for _ in range(50):
        _read(o), _in_threads(o, 4)
    assert (sys.getrefcount(o.x), sys.getrefcount(o.inner), sys.getrefcount(o)) == before
