"""逐元素 ufunc 与比较函数（纯 PyAdamas）。"""

import math
import _dtypes as _dt
from _ndarray import ndarray, to_ndarray, as_pair
from _creation import array

FLOAT64 = _dt.dtype("float64")
FLOAT32 = _dt.dtype("float32")
INT64 = _dt.dtype("int64")
INT32 = _dt.dtype("int32")
BOOL = _dt.dtype("bool")



def _scalar_apply1(v: float, op: int) -> float:
    if op == 0:
        if v < 0.0:
            return -v
        return v
    if op == 1:
        return math.sqrt(v)
    if op == 2:
        return math.exp(v)
    if op == 3:
        return math.log(v)
    if op == 4:
        return math.log10(v)
    if op == 5:
        return math.sin(v)
    if op == 6:
        return math.cos(v)
    if op == 7:
        return math.tan(v)
    if op == 8:
        return math.floor(v) + 0.0
    if op == 9:
        return math.ceil(v) + 0.0
    if op == 10:
        return -v
    if op == 11:
        return v * v
    if op == 12:
        if v > 0.0:
            return 1.0
        if v < 0.0:
            return -1.0
        return 0.0
    if op == 13:
        return 1.0 / v
    if op == 14:
        return math.asin(v)
    if op == 15:
        return math.acos(v)
    if op == 16:
        return math.atan(v)
    if op == 17:
        return math.sinh(v)
    if op == 18:
        return math.cosh(v)
    if op == 19:
        return math.tanh(v)
    raise ValueError("unknown unary ufunc")


def _apply1(a, op: int, out_dtype=None) -> ndarray:
    x = to_ndarray(a)
    rd = x.dtype if out_dtype is None else _dt.dtype_of(out_dtype)
    if op == 1 or op == 2 or op == 3 or op == 4 or op == 5 or op == 6 or op == 7 or op == 13 or op >= 14:
        rd = FLOAT64
    if op == 10 and rd.kind == "b":
        rd = INT64
    out: list[float] = []
    i = 0
    while i < x.size:
        out.append(_dt.cast_value(_scalar_apply1(x.data[i], op), rd))
        i += 1
    return ndarray(out, x.shape, rd)


def absolute(a, out=None) -> ndarray:
    return _apply1(a, 0)


def abs(a, out=None) -> ndarray:
    return _apply1(a, 0)



def fabs(a, out=None) -> ndarray:
    return _apply1(a, 0, FLOAT64)


def sqrt(a, out=None) -> ndarray:
    return _apply1(a, 1)


def exp(a, out=None) -> ndarray:
    return _apply1(a, 2)


def log(a, out=None) -> ndarray:
    return _apply1(a, 3)


def log10(a, out=None) -> ndarray:
    return _apply1(a, 4)


def sin(a, out=None) -> ndarray:
    return _apply1(a, 5)


def cos(a, out=None) -> ndarray:
    return _apply1(a, 6)


def tan(a, out=None) -> ndarray:
    return _apply1(a, 7)


def floor(a, out=None) -> ndarray:
    return _apply1(a, 8)


def ceil(a, out=None) -> ndarray:
    return _apply1(a, 9)


def negative(a, out=None) -> ndarray:
    return _apply1(a, 10)


def square(a, out=None) -> ndarray:
    return _apply1(a, 11)


def sign(a, out=None) -> ndarray:
    return _apply1(a, 12)


def reciprocal(a, out=None) -> ndarray:
    return _apply1(a, 13)


def arcsin(a, out=None) -> ndarray:
    return _apply1(a, 14)


def arccos(a, out=None) -> ndarray:
    return _apply1(a, 15)


def arctan(a, out=None) -> ndarray:
    return _apply1(a, 16)


def sinh(a, out=None) -> ndarray:
    return _apply1(a, 17)


def cosh(a, out=None) -> ndarray:
    return _apply1(a, 18)


def tanh(a, out=None) -> ndarray:
    return _apply1(a, 19)


def _round_impl(a, decimals: int = 0) -> ndarray:
    x = to_ndarray(a)
    scale = 10.0 ** (decimals + 0.0)
    out_data: list[float] = []
    i = 0
    while i < x.size:
        v = x.data[i] * scale
        if math.isnan(v) or math.isinf(v):
            out_data.append(x.data[i])
            i += 1
            continue
        r: float = 0.0
        if v >= 0.0:
            r = math.floor(v) + 0.0
        else:
            r = math.ceil(v) + 0.0
        if v - r >= 0.5:
            r = r + 1.0
        elif r - v > 0.5:
            r = r - 1.0
        out_data.append(_dt.cast_value(r / scale, x.dtype))
        i += 1
    return ndarray(out_data, x.shape, x.dtype)


def _compare_flag(x: float, y: float, op: int) -> bool:
    if op == 0:
        return x == y
    if op == 1:
        return x != y
    if op == 2:
        return x < y
    if op == 3:
        return x <= y
    if op == 4:
        return x > y
    if op == 5:
        return x >= y
    raise ValueError("unknown compare op")


def _compare(a, b, op: int) -> ndarray:
    x, y = as_pair(a, b)
    out: list[float] = []
    i = 0
    while i < x.size:
        if _compare_flag(x.data[i], y.data[i], op):
            out.append(1.0)
        else:
            out.append(0.0)
        i += 1
    return ndarray(out, x.shape, BOOL)


def equal(a, b, out=None) -> ndarray:
    return _compare(a, b, 0)


def not_equal(a, b, out=None) -> ndarray:
    return _compare(a, b, 1)


def less(a, b, out=None) -> ndarray:
    return _compare(a, b, 2)


def less_equal(a, b, out=None) -> ndarray:
    return _compare(a, b, 3)


def greater(a, b, out=None) -> ndarray:
    return _compare(a, b, 4)


def greater_equal(a, b, out=None) -> ndarray:
    return _compare(a, b, 5)


def _bool_map(a, op: int) -> ndarray:
    x = to_ndarray(a)
    out: list[float] = []
    i = 0
    while i < x.size:
        v = x.data[i]
        if op == 0:
            out.append(1.0 if math.isnan(v) else 0.0)
        elif op == 1:
            out.append(1.0 if math.isinf(v) else 0.0)
        else:
            out.append(1.0 if math.isfinite(v) else 0.0)
        i += 1
    return ndarray(out, x.shape, BOOL)


def isnan(a) -> ndarray:
    return _bool_map(a, 0)


def isinf(a) -> ndarray:
    return _bool_map(a, 1)


def isfinite(a) -> ndarray:
    return _bool_map(a, 2)


def add(a, b, out=None) -> ndarray:
    return to_ndarray(a) + to_ndarray(b)


def subtract(a, b, out=None) -> ndarray:
    return to_ndarray(a) - to_ndarray(b)


def multiply(a, b, out=None) -> ndarray:
    return to_ndarray(a) * to_ndarray(b)


def divide(a, b, out=None) -> ndarray:
    return to_ndarray(a) / to_ndarray(b)


def power(a, b, out=None) -> ndarray:
    return to_ndarray(a) ** to_ndarray(b)


def mod(a, b, out=None) -> ndarray:
    return to_ndarray(a) % to_ndarray(b)


def maximum(a, b, out=None) -> ndarray:
    x, y = as_pair(a, b)
    out_data: list[float] = []
    i = 0
    while i < x.size:
        out_data.append(_dt.cast_value(x.data[i] if x.data[i] >= y.data[i] else y.data[i], _dt.promote_dtypes(x.dtype, y.dtype)))
        i += 1
    return ndarray(out_data, x.shape, _dt.promote_dtypes(x.dtype, y.dtype))


def minimum(a, b, out=None) -> ndarray:
    x, y = as_pair(a, b)
    out_data: list[float] = []
    i = 0
    while i < x.size:
        out_data.append(_dt.cast_value(x.data[i] if x.data[i] <= y.data[i] else y.data[i], _dt.promote_dtypes(x.dtype, y.dtype)))
        i += 1
    return ndarray(out_data, x.shape, _dt.promote_dtypes(x.dtype, y.dtype))


def where(condition, x=None, y=None) -> ndarray:
    c = to_ndarray(condition)
    if x is None or y is None:
        out: list[int] = []
        i = 0
        while i < c.size:
            if c.data[i] != 0.0:
                out.append(i)
            i += 1
        return array(out, dtype=INT64)
    a, b = as_pair(x, y)
    a, c = as_pair(a, c)
    b, c = as_pair(b, c)
    rd = _dt.promote_dtypes(a.dtype, b.dtype)
    out_data: list[float] = []
    i = 0
    while i < c.size:
        out_data.append(_dt.cast_value(a.data[i] if c.data[i] != 0.0 else b.data[i], rd))
        i += 1
    return ndarray(out_data, c.shape, rd)


def _scalar_op2(x: float, y: float, op: int) -> float:
    if op == 0:
        return x % y
    if op == 1:
        return math.fmod(x, y)
    if op == 2:
        if x != 0.0 and y != 0.0:
            return 1.0
        return 0.0
    if op == 3:
        if x != 0.0 or y != 0.0:
            return 1.0
        return 0.0
    if op == 4:
        if (x != 0.0) != (y != 0.0):
            return 1.0
        return 0.0
    if op == 5:
        return math.atan2(x, y)
    if op == 6:
        return math.hypot(x, y)
    raise ValueError("unknown binary ufunc")


def _binary_map(a, b, op: int) -> ndarray:
    x, y = as_pair(a, b)
    rd = _dt.promote_dtypes(x.dtype, y.dtype)
    if op == 2 or op == 3 or op == 4:
        rd = _dt.bool_
    if op == 0 or op == 1:
        if rd.kind == "i" or rd.kind == "b":
            rd = _dt.float64 if (x.dtype.kind == "f" or y.dtype.kind == "f") else _dt.int64
    if op == 5 or op == 6:
        rd = _dt.float64
    out: list[float] = []
    i = 0
    while i < x.size:
        out.append(_dt.cast_value(_scalar_op2(x.data[i], y.data[i], op), rd))
        i += 1
    return ndarray(out, x.shape, rd)


def remainder(a, b, out=None) -> ndarray:
    return _binary_map(a, b, 0)


def fmod(a, b, out=None) -> ndarray:
    return _binary_map(a, b, 1)


def logical_and(a, b, out=None) -> ndarray:
    return _binary_map(a, b, 2)


def logical_or(a, b, out=None) -> ndarray:
    return _binary_map(a, b, 3)


def logical_xor(a, b, out=None) -> ndarray:
    return _binary_map(a, b, 4)


def logical_not(a, out=None) -> ndarray:
    x = to_ndarray(a)
    out_d: list[float] = []
    i = 0
    while i < x.size:
        if x.data[i] == 0.0:
            out_d.append(1.0)
        else:
            out_d.append(0.0)
        i += 1
    return ndarray(out_d, x.shape, _dt.bool_)


def arctan2(a, b, out=None) -> ndarray:
    return _binary_map(a, b, 5)


def atan2(a, b, out=None) -> ndarray:
    return _binary_map(a, b, 5)


def hypot(a, b, out=None) -> ndarray:
    return _binary_map(a, b, 6)


def _scalar_extra(v: float, op: int) -> float:
    if op == 0:
        return 2.0 ** v
    if op == 1:
        return math.log2(v)
    if op == 2:
        return math.log1p(v)
    if op == 3:
        if v >= 0.0:
            return float(int(v))
        return float(int(v))
    if op == 4:
        r = math.floor(v)
        diff = v - r
        if diff > 0.5:
            return r + 1.0
        if diff < 0.5:
            return r
        if math.fmod(r, 2.0) == 0.0:
            return r
        return r + 1.0
    if op == 5:
        return v * 0.017453292519943295
    if op == 6:
        return v * 57.29577951308232
    if op == 7:
        if math.copysign(1.0, v) < 0.0:
            return 1.0
        return 0.0
    if op == 8:
        return v
    raise ValueError("unknown unary ufunc")


def _apply_extra(a, op: int) -> ndarray:
    x = to_ndarray(a)
    rd = _dt.float64
    if op == 7:
        rd = _dt.bool_
    if op == 8:
        rd = x.dtype
    out: list[float] = []
    i = 0
    while i < x.size:
        out.append(_dt.cast_value(_scalar_extra(x.data[i], op), rd))
        i += 1
    return ndarray(out, x.shape, rd)


def exp2(a, out=None) -> ndarray:
    return _apply_extra(a, 0)


def log2(a, out=None) -> ndarray:
    return _apply_extra(a, 1)


def log1p(a, out=None) -> ndarray:
    return _apply_extra(a, 2)


def trunc(a, out=None) -> ndarray:
    return _apply_extra(a, 3)


def rint(a, out=None) -> ndarray:
    return _apply_extra(a, 4)


def deg2rad(a, out=None) -> ndarray:
    return _apply_extra(a, 5)


def rad2deg(a, out=None) -> ndarray:
    return _apply_extra(a, 6)


def signbit(a, out=None) -> ndarray:
    return _apply_extra(a, 7)


def positive(a, out=None) -> ndarray:
    return _apply_extra(a, 8)


def round(a, decimals: int = 0, out=None) -> ndarray:
    return _round_impl(a, decimals)


def around(a, decimals: int = 0, out=None) -> ndarray:
    return _round_impl(a, decimals)


def _scalar_more(v: float, op: int) -> float:
    if op == 0:
        if v == 0.0:
            return 0.0
        if v > 0.0:
            return v ** (1.0 / 3.0)
        return -((-v) ** (1.0 / 3.0))
    if op == 1:
        return math.expm1(v)
    if op == 2:
        if v == 0.0:
            return 1.0
        p = math.pi * v
        return math.sin(p) / p
    if op == 3:
        if math.isnan(v):
            return 0.0
        if math.isinf(v):
            if v > 0.0:
                return 1.7976931348623157e308
            return -1.7976931348623157e308
        return v
    if op == 4:
        if math.isinf(v) and v > 0.0:
            return 1.0
        return 0.0
    if op == 5:
        if math.isinf(v) and v < 0.0:
            return 1.0
        return 0.0
    if op == 6:
        if math.isnan(v):
            return 0.0
        return 1.0
    if op == 7:
        return 0.0
    if op == 8:
        if v >= 0.0:
            return 0.0
        return math.pi
    raise ValueError("unknown unary op")


def _more_unary(a, op: int, rd) -> ndarray:
    x = to_ndarray(a)
    out: list[float] = []
    i = 0
    while i < x.size:
        out.append(_dt.cast_value(_scalar_more(x.data[i], op), rd))
        i += 1
    return ndarray(out, x.shape, rd)


def cbrt(a, out=None) -> ndarray:
    return _more_unary(a, 0, _dt.float64)


def expm1(a, out=None) -> ndarray:
    return _more_unary(a, 1, _dt.float64)


def sinc(a, out=None) -> ndarray:
    return _more_unary(a, 2, _dt.float64)


def nan_to_num(a, nan: float = 0.0, posinf=None, neginf=None, out=None) -> ndarray:
    x = to_ndarray(a)
    out_d: list[float] = []
    i = 0
    while i < x.size:
        v = x.data[i]
        if math.isnan(v):
            out_d.append(_dt.cast_value(nan, x.dtype))
        elif math.isinf(v) and v > 0.0:
            if posinf is None:
                out_d.append(_dt.cast_value(1.7976931348623157e308, x.dtype))
            else:
                out_d.append(_dt.cast_value(posinf, x.dtype))
        elif math.isinf(v) and v < 0.0:
            if neginf is None:
                out_d.append(_dt.cast_value(-1.7976931348623157e308, x.dtype))
            else:
                out_d.append(_dt.cast_value(neginf, x.dtype))
        else:
            out_d.append(v)
        i += 1
    return ndarray(out_d, x.shape, x.dtype)


def isposinf(a, out=None) -> ndarray:
    return _more_unary(a, 4, _dt.bool_)


def isneginf(a, out=None) -> ndarray:
    return _more_unary(a, 5, _dt.bool_)


def isreal(a, out=None) -> ndarray:
    x = to_ndarray(a)
    out_d: list[float] = []
    i = 0
    while i < x.size:
        out_d.append(1.0)
        i += 1
    return ndarray(out_d, x.shape, _dt.bool_)


def iscomplex(a, out=None) -> ndarray:
    x = to_ndarray(a)
    out_d: list[float] = []
    i = 0
    while i < x.size:
        out_d.append(0.0)
        i += 1
    return ndarray(out_d, x.shape, _dt.bool_)


def real(a) -> ndarray:
    x = to_ndarray(a)
    return x.copy()


def imag(a) -> ndarray:
    x = to_ndarray(a)
    out_d: list[float] = []
    i = 0
    while i < x.size:
        out_d.append(0.0)
        i += 1
    return ndarray(out_d, x.shape, x.dtype)


def conj(a, out=None) -> ndarray:
    return to_ndarray(a).copy()


def conjugate(a, out=None) -> ndarray:
    return to_ndarray(a).copy()


def angle(a, deg: bool = False, out=None) -> ndarray:
    x = to_ndarray(a)
    out_d: list[float] = []
    i = 0
    while i < x.size:
        v = 0.0 if x.data[i] >= 0.0 else math.pi
        if deg:
            v = v * 57.29577951308232
        out_d.append(v)
        i += 1
    return ndarray(out_d, x.shape, _dt.float64)


def fix(a, out=None) -> ndarray:
    return _apply_extra(a, 3)


def _scalar_more2(x: float, y: float, op: int) -> float:
    if op == 0:
        return math.floor(x / y) + 0.0
    if op == 1:
        return x / y
    if op == 2:
        return x ** y
    if op == 3:
        return math.copysign(x, y)
    if op == 4:
        return math.nextafter(x, y)
    if op == 5:
        return float(int(x) << int(y))
    if op == 6:
        return float(int(x) >> int(y))
    if op == 7:
        return float(int(x) & int(y))
    if op == 8:
        return float(int(x) | int(y))
    if op == 9:
        return float(int(x) ^ int(y))
    if op == 10:
        a = int(x)
        if a < 0:
            a = -a
        b = int(y)
        if b < 0:
            b = -b
        while b != 0:
            t = a % b
            a = b
            b = t
        return float(a)
    if op == 11:
        a2 = int(x)
        if a2 < 0:
            a2 = -a2
        b2 = int(y)
        if b2 < 0:
            b2 = -b2
        if a2 == 0 or b2 == 0:
            return 0.0
        g = a2
        h = b2
        while h != 0:
            t2 = g % h
            g = h
            h = t2
        return float((a2 // g) * b2)
    raise ValueError("unknown binary op")


def _more_binary(a, b, op: int) -> ndarray:
    x, y = as_pair(a, b)
    if op == 0:
        if x.dtype.kind == "i" and y.dtype.kind == "i":
            rd = _dt.promote_dtypes(x.dtype, y.dtype)
        else:
            rd = _dt.float64
    elif op == 1 or op == 2 or op == 3 or op == 4:
        rd = _dt.float64
    else:
        rd = _dt.int64
    out: list[float] = []
    i = 0
    while i < x.size:
        out.append(_dt.cast_value(_scalar_more2(x.data[i], y.data[i], op), rd))
        i += 1
    return ndarray(out, x.shape, rd)


def floor_divide(a, b, out=None) -> ndarray:
    return _more_binary(a, b, 0)


def true_divide(a, b, out=None) -> ndarray:
    return _more_binary(a, b, 1)


def float_power(a, b, out=None) -> ndarray:
    return _more_binary(a, b, 2)


def copysign(a, b, out=None) -> ndarray:
    return _more_binary(a, b, 3)


def nextafter(a, b, out=None) -> ndarray:
    return _more_binary(a, b, 4)


def left_shift(a, b, out=None) -> ndarray:
    return _more_binary(a, b, 5)


def right_shift(a, b, out=None) -> ndarray:
    return _more_binary(a, b, 6)


def bitwise_and(a, b, out=None) -> ndarray:
    return _more_binary(a, b, 7)


def bitwise_or(a, b, out=None) -> ndarray:
    return _more_binary(a, b, 8)


def bitwise_xor(a, b, out=None) -> ndarray:
    return _more_binary(a, b, 9)


def gcd(a, b, out=None) -> ndarray:
    return _more_binary(a, b, 10)


def lcm(a, b, out=None) -> ndarray:
    return _more_binary(a, b, 11)


def invert(a, out=None) -> ndarray:
    x = to_ndarray(a)
    out_d: list[float] = []
    i = 0
    while i < x.size:
        out_d.append(float(~int(x.data[i])))
        i += 1
    return ndarray(out_d, x.shape, _dt.int64)


def bitwise_not(a, out=None) -> ndarray:
    return invert(a)


def divmod(a, b, out=None) -> tuple:
    return (_more_binary(a, b, 0), _binary_map(a, b, 0))


def modf(a, out=None) -> tuple:
    x = to_ndarray(a)
    frac: list[float] = []
    ip: list[float] = []
    i = 0
    while i < x.size:
        v = x.data[i]
        f = v - float(int(v))
        if v < 0.0 and f != 0.0:
            f = v - math.ceil(v)
            iv = math.ceil(v) + 0.0
        else:
            iv = float(int(v))
        frac.append(f)
        ip.append(iv)
        i += 1
    return (ndarray(frac, x.shape, _dt.float64), ndarray(ip, x.shape, _dt.float64))


def frexp(a, out=None) -> tuple:
    x = to_ndarray(a)
    mant: list[float] = []
    exps: list[float] = []
    i = 0
    while i < x.size:
        pair = math.frexp(x.data[i])
        mant.append(pair[0])
        exps.append(float(int(pair[1])))
        i += 1
    return (ndarray(mant, x.shape, _dt.float64), ndarray(exps, x.shape, _dt.int32))


def ldexp(x1, x2, out=None) -> ndarray:
    a = to_ndarray(x1)
    b = to_ndarray(x2)
    sh = _dt.broadcast_shapes(a.shape, b.shape)
    ad = _dt.broadcast_data(a.data, a.shape, sh)
    bd = _dt.broadcast_data(b.data, b.shape, sh)
    out_d: list[float] = []
    i = 0
    while i < len(ad):
        out_d.append(ad[i] * (2.0 ** bd[i]))
        i += 1
    return ndarray(out_d, sh, _dt.float64)


def _scalar_hyper(v: float, op: int) -> float:
    if op == 0:
        if v < 0.0:
            if v < -1e300:
                return -math.log(-2.0 * v)
            return math.log(v + math.sqrt(v * v + 1.0))
        if v > 1e300:
            return math.log(2.0 * v)
        return math.log(v + math.sqrt(v * v + 1.0))
    if op == 1:
        if v < 1.0:
            return float("nan")
        if v > 1e300:
            return math.log(2.0 * v)
        return math.log(v + math.sqrt(v * v - 1.0))
    if op == 2:
        if v <= -1.0 or v >= 1.0:
            if v == 1.0:
                return float("inf")
            if v == -1.0:
                return float("-inf")
            return float("nan")
        return 0.5 * math.log((1.0 + v) / (1.0 - v))
    raise ValueError("unknown hyper op")


def _hyper_unary(a, op: int) -> ndarray:
    x = to_ndarray(a)
    out: list[float] = []
    i = 0
    while i < x.size:
        out.append(_scalar_hyper(x.data[i], op))
        i += 1
    return ndarray(out, x.shape, _dt.float64)


def arcsinh(a, out=None) -> ndarray:
    return _hyper_unary(a, 0)


def asinh(a, out=None) -> ndarray:
    return _hyper_unary(a, 0)


def arccosh(a, out=None) -> ndarray:
    return _hyper_unary(a, 1)


def acosh(a, out=None) -> ndarray:
    return _hyper_unary(a, 1)


def arctanh(a, out=None) -> ndarray:
    return _hyper_unary(a, 2)


def atanh(a, out=None) -> ndarray:
    return _hyper_unary(a, 2)


def _fmaxmin(a, b, is_max: bool) -> ndarray:
    x, y = as_pair(a, b)
    rd = _dt.promote_dtypes(x.dtype, y.dtype)
    out: list[float] = []
    i = 0
    while i < x.size:
        xv = x.data[i]
        yv = y.data[i]
        xnan = math.isnan(xv)
        ynan = math.isnan(yv)
        if xnan and ynan:
            v = float("nan")
        elif xnan:
            v = yv
        elif ynan:
            v = xv
        elif is_max:
            v = xv if xv >= yv else yv
        else:
            v = xv if xv <= yv else yv
        out.append(_dt.cast_value(v, rd))
        i += 1
    return ndarray(out, x.shape, rd)


def fmax(a, b, out=None) -> ndarray:
    return _fmaxmin(a, b, True)


def fmin(a, b, out=None) -> ndarray:
    return _fmaxmin(a, b, False)


def _logaddexp_map(a, b, base2: bool) -> ndarray:
    x, y = as_pair(a, b)
    out: list[float] = []
    i = 0
    while i < x.size:
        xv = x.data[i]
        yv = y.data[i]
        if math.isnan(xv) or math.isnan(yv):
            out.append(float("nan"))
            i += 1
            continue
        m = xv if xv >= yv else yv
        if math.isinf(m):
            out.append(m)
            i += 1
            continue
        if base2:
            s = (2.0 ** (xv - m)) + (2.0 ** (yv - m))
            out.append(m + math.log(s) / 0.6931471805599453)
        else:
            s = math.exp(xv - m) + math.exp(yv - m)
            out.append(m + math.log(s))
        i += 1
    return ndarray(out, x.shape, _dt.float64)


def logaddexp(a, b, out=None) -> ndarray:
    return _logaddexp_map(a, b, False)


def logaddexp2(a, b, out=None) -> ndarray:
    return _logaddexp_map(a, b, True)


def heaviside(a, b, out=None) -> ndarray:
    x, y = as_pair(a, b)
    out: list[float] = []
    i = 0
    while i < x.size:
        xv = x.data[i]
        if xv < 0.0:
            v = 0.0
        elif xv == 0.0:
            v = y.data[i]
        else:
            v = 1.0
        out.append(v)
        i += 1
    return ndarray(out, x.shape, _dt.float64)


def degrees(a, out=None) -> ndarray:
    return _apply_extra(a, 6)


def radians(a, out=None) -> ndarray:
    return _apply_extra(a, 5)


def pow(a, b, out=None) -> ndarray:
    return _more_binary(a, b, 2)


def bitwise_left_shift(a, b, out=None) -> ndarray:
    return _more_binary(a, b, 5)


def bitwise_right_shift(a, b, out=None) -> ndarray:
    return _more_binary(a, b, 6)


def bitwise_invert(a, out=None) -> ndarray:
    return invert(a)


def spacing(a, out=None) -> ndarray:
    x = to_ndarray(a)
    out_d: list[float] = []
    i = 0
    while i < x.size:
        v = x.data[i]
        if math.isnan(v):
            out_d.append(v)
        elif math.isinf(v):
            out_d.append(float("nan"))
        else:
            nxt = math.nextafter(v, float("inf"))
            d = nxt - v
            if d < 0.0:
                d = -d
            out_d.append(d)
        i += 1
    return ndarray(out_d, x.shape, _dt.float64)


def real_if_close(a, tol: float = 100.0) -> ndarray:
    return to_ndarray(a).copy()
