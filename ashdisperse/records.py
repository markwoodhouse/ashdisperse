# -*- coding: utf-8 -*-
"""Plain Python classes that the compiled (numba) functions can take.

``@record(spec)`` makes a class whose attributes have fixed types, as numba's
``jitclass`` does, but that stays an ordinary Python class: creating one,
and reading, setting or calling it from Python, compiles nothing.  A compiled
function that is given an instance gets a copy of its attributes (arrays are
shared, not copied), can read them, and can call its methods and properties,
which are compiled with the function that uses them.

jitclass is not used because numba's name for a jitclass contains the address
of the class in memory, which is different in every process.  A compiled
function that takes one is therefore never found in numba's cache again: it
was compiled anew, and its code stored anew, in every process.

Differences from a jitclass: a compiled function cannot return a record, and
what it assigns to an attribute is not seen by Python.
"""
import importlib
import inspect

import numpy as np
from numba import boolean, float64, int64, optional
from numba.core import cgutils
from numba.experimental import structref
from numba.experimental.jitclass.base import imp_dtor
from numba.extending import NativeValue, overload_attribute, overload_method, typeof_impl, unbox
from numba.types import Array, Optional, StructRef, Tuple, uintp, unicode_type

__all__ = ["FloatList", "IntList", "optional_record", "record"]


class _List:
    """A field that is a list in Python and an array in compiled code."""

    def __init__(self, item, dtype):
        self.item = item            # converts an item
        self.dtype = dtype
        self.numba_type = (float64 if item is float else int64)[::1]


#: fields for lists of numbers, one per grain class
FloatList = _List(float, np.float64)
IntList = _List(int, np.int64)


class RecordType(StructRef):
    """The numba type of a record class: named after the class only, so that
    it is the same in every process."""

    def __init__(self, fields):
        super().__init__(fields)
        self.name = f"{type(self).__module__}.{type(self).__name__}"

    def get_data_type(self):
        data = super().get_data_type()
        data.name = f"{self.name}.data"
        return data

    def __reduce__(self):
        # by reference to the class, in the cache's index
        return _numba_type, (type(self).__module__, type(self).__name__)


def _numba_type(module, name):
    return getattr(importlib.import_module(module), name)._numba_type_


def _array(dtype, ndim):
    """Converter to a C-contiguous, writable array: the array itself if it
    is one."""
    def convert(value):
        value = np.require(value, dtype, ["C", "W"])
        if value.ndim != ndim:
            raise ValueError(f"an array with {ndim} dimension(s) is needed, not {value.ndim}")
        return value
    return convert


def _converter(field):
    """The function that converts a value set from Python to the type field."""
    if isinstance(field, _List):
        return lambda values: [field.item(v) for v in values]
    if isinstance(field, Optional):
        inner = _converter(field.type)
        return lambda value: None if value is None else inner(value)
    if isinstance(field, RecordType):
        def convert(value):
            if getattr(type(value), "_numba_type_", None) is not field:
                raise TypeError(f"a {type(field).__name__} is needed, not {type(value).__name__}")
            return value
        return convert
    if isinstance(field, Array):
        return _array(np.dtype(str(field.dtype)), field.ndim)
    return {float64: float, int64: int, boolean: bool, unicode_type: str}[field]


def record(spec):
    """Class decorator: give the class the attributes of spec, {name: numba
    type, FloatList, IntList, or optional_record(class)}, and make compiled
    functions accept its instances (module docstring).

    Setting an attribute from Python converts the value to its type, and
    setting one that is not in spec is an error, as for a jitclass."""
    spec = dict(spec)

    def decorate(cls):
        convert = {k: _converter(t) for k, t in spec.items()}
        lists = {k: t.dtype for k, t in spec.items() if isinstance(t, _List)}
        props = {k for k, v in vars(cls).items() if isinstance(v, property)}

        def __setattr__(self, name, value):
            try:
                value = convert[name](value)
            except KeyError:
                if name in props:
                    raise AttributeError(f"{cls.__name__}.{name} cannot be set") from None
                raise AttributeError(f"{cls.__name__} has no attribute {name!r}") from None
            except (TypeError, ValueError) as e:
                raise type(e)(f"{cls.__name__}.{name}: {e}") from None
            object.__setattr__(self, name, value)

        def _fields(self):
            """The attributes in the order of spec, lists as arrays (read by
            the compiled functions)."""
            d = vars(self)
            try:
                return tuple([np.array(d[k], dtype=lists[k]) if k in lists else d[k] for k in spec])
            except KeyError as e:
                raise AttributeError(f"{cls.__name__}.{e.args[0]} is not set") from None

        cls.__setattr__ = __setattr__
        cls._fields = _fields
        cls._numba_type_ = _register(cls, spec)
        return cls

    return decorate


def optional_record(cls):
    """The spec entry for an attribute that is a record of class cls, or None."""
    return optional(cls._numba_type_)


def _register(cls, spec):
    """Make numba know cls: its type, how it is read from Python, and its
    methods and properties."""
    T = type(cls.__name__, (RecordType,), {"__module__": cls.__module__})
    structref.register(T)
    numba_type = T([(k, t.numba_type if isinstance(t, _List) else t) for k, t in spec.items()])
    typeof_impl.register(cls)(lambda val, c: numba_type)
    unbox(T)(_unbox_record)
    for name, f in vars(cls).items():
        if isinstance(f, property):
            overload_attribute(T, name)(_same(f.fget))
        elif callable(f) and not name.startswith("__") and name != "_fields":
            overload_method(T, name)(_same(f))
    return numba_type


def _same(f):
    """The overload whose implementation is f, whatever the types."""
    def overload(*args, **kwargs):
        return f
    overload.__signature__ = inspect.signature(f)   # numba matches the arguments with it
    return overload


def _unbox_record(typ, obj, c):
    """A new native struct holding the attributes of the Python object obj."""
    builder, context = c.builder, c.context
    result = cgutils.alloca_once_value(builder, context.get_constant_null(typ))
    error = cgutils.alloca_once_value(builder, cgutils.true_bit)
    fields = c.pyapi.call_method(obj, "_fields")
    with builder.if_then(cgutils.is_not_null(builder, fields), likely=True):
        native = c.unbox(Tuple([t for _, t in typ._fields]), fields)
        c.pyapi.decref(fields)
        with builder.if_then(builder.not_(native.is_error), likely=True):
            data_type = typ.get_data_type()
            alloc_type = context.get_value_type(data_type)
            meminfo = context.nrt.meminfo_alloc_dtor_unchecked(
                builder, context.get_constant(uintp, context.get_abi_sizeof(alloc_type)),
                imp_dtor(context, builder.module, typ))
            with builder.if_else(cgutils.is_null(builder, meminfo), likely=False) as (no_memory, allocated):
                with no_memory:
                    c.pyapi.err_set_string("PyExc_MemoryError", f"cannot allocate a {typ.name}")
                with allocated:
                    ptr = builder.bitcast(context.nrt.meminfo_data(builder, meminfo), alloc_type.as_pointer())
                    data = cgutils.create_struct_proxy(data_type)(context, builder, ref=ptr)
                    for i, (name, _) in enumerate(typ._fields):
                        setattr(data, name, builder.extract_value(native.value, i))
                    ref = cgutils.create_struct_proxy(typ)(context, builder)
                    ref.meminfo = meminfo
                    builder.store(ref._getvalue(), result)
                    builder.store(cgutils.false_bit, error)
    return NativeValue(builder.load(result), is_error=builder.load(error))
