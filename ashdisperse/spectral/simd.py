"""Vectors of LANES doubles for Numba code.

The banded solver (core.banded) solves LANES Fourier modes at once, one in
each lane of a vector.  Written as loops over the lanes, Numba's arrays
hide from LLVM that the rows being combined do not overlap, and it leaves
most of the loops scalar (4-5 times slower).  With the type here the vectors
are explicit: vload, vstore, vset, + - * /, vabs, vsqrt, vmax, vmin and
vblend compile to the processor's vector instructions (LLVM splits a vector
that is wider than its registers: 2 registers with AVX2, 4 with SSE2 or
NEON).

Products and sums may be contracted to fused multiply-adds, in every lane
alike, so a mode's result does not depend on its lane or on the modes in the
others.  The offsets of vload and vstore are in doubles, into a contiguous
1-D float64 array, and are not checked.
"""
import operator

from llvmlite import ir
from numba import types
from numba.core import cgutils
from numba.core.datamodel import models
from numba.extending import intrinsic, overload, register_model

#: Doubles in a vector.  Hekla's kernels run as fast with 16 (AVX-512), and
#: short batches waste less with 8.
LANES = 8


class Vec(types.Type):
    """Numba type of a vector of LANES doubles."""

    def __init__(self):
        super().__init__(name=f"Vec{LANES}")


vec = Vec()
_ll_vec = ir.VectorType(ir.DoubleType(), LANES)
_f64_1d = types.Array(types.float64, 1, "C")


@register_model(Vec)
class _VecModel(models.PrimitiveModel):
    def __init__(self, dmm, fe_type):
        super().__init__(dmm, fe_type, _ll_vec)


def _binary(op, instruction):
    """Make op (an operator) work on two vectors."""

    @intrinsic
    def binary(typingctx, a, b):
        def codegen(context, builder, sig, args):
            return getattr(builder, instruction)(*args, flags=("contract",))

        if a is vec and b is vec:
            return vec(vec, vec), codegen

    @overload(op)
    def _operator(a, b):
        if a is vec and b is vec:
            return lambda a, b: binary(a, b)


_binary(operator.add, "fadd")
_binary(operator.sub, "fsub")
_binary(operator.mul, "fmul")
_binary(operator.truediv, "fdiv")


def _pointer(context, builder, sig, args):
    """The address of the vector that starts at args[0][args[1]]."""
    array = context.make_array(sig.args[0])(context, builder, args[0])
    return builder.bitcast(builder.gep(array.data, [args[1]]), _ll_vec.as_pointer())


@intrinsic
def vload(typingctx, array, i):
    """The vector array[i : i + LANES]."""

    def codegen(context, builder, sig, args):
        return builder.load(_pointer(context, builder, sig, args), align=8)

    if array == _f64_1d:
        return vec(array, types.intp), codegen


@intrinsic
def vstore(typingctx, array, i, v):
    """array[i : i + LANES] = v."""

    def codegen(context, builder, sig, args):
        builder.store(args[2], _pointer(context, builder, sig, args), align=8)
        return context.get_dummy_value()

    if array == _f64_1d and v is vec:
        return types.void(array, types.intp, vec), codegen


@intrinsic
def vset(typingctx, x):
    """The vector with x in every lane."""

    def codegen(context, builder, sig, args):
        undefined = ir.Constant(_ll_vec, ir.Undefined)
        first = builder.insert_element(undefined, args[0], ir.Constant(ir.IntType(32), 0))
        lanes = ir.Constant(ir.VectorType(ir.IntType(32), LANES), [0] * LANES)
        return builder.shuffle_vector(first, undefined, lanes)

    return vec(types.float64), codegen


def _unary(name):
    def codegen(context, builder, sig, args):
        f = cgutils.get_or_insert_function(
            builder.module, ir.FunctionType(_ll_vec, [_ll_vec]), f"llvm.{name}.v{LANES}f64")
        return builder.call(f, args)

    return vec(vec), codegen


@intrinsic
def vabs(typingctx, a):
    """|a| in each lane."""
    return _unary("fabs")


@intrinsic
def vsqrt(typingctx, a):
    """The square root of a in each lane."""
    return _unary("sqrt")


def _pick(comparison):
    def codegen(context, builder, sig, args):
        return builder.select(builder.fcmp_ordered(comparison, args[0], args[1]), args[0], args[1])

    return vec(vec, vec), codegen


@intrinsic
def vmax(typingctx, a, b):
    """The larger of a and b in each lane (b where either is NaN)."""
    return _pick(">")


@intrinsic
def vmin(typingctx, a, b):
    """The smaller of a and b in each lane (b where either is NaN)."""
    return _pick("<")


@intrinsic
def vblend(typingctx, mask, a, b):
    """a in the lanes where mask > 0, b in the others."""

    def codegen(context, builder, sig, args):
        zero = ir.Constant(_ll_vec, [0.0] * LANES)
        return builder.select(builder.fcmp_ordered(">", args[0], zero), args[1], args[2])

    return vec(vec, vec, vec), codegen
