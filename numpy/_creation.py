"""数组构造：与 NumPy 创建函数签名对齐（纯 PyAdamas）。"""

import _dtypes as _dt
from _dtypes import dtype as _DType
from _ndarray import ndarray, array, asarray, asanyarray, to_ndarray

FLOAT64 = _dt.dtype("float64")
INT64 = _dt.dtype("int64")


def _filled(shape, value: float, dt: _DType) -> ndarray:
    sh = _dt.shape_tuple(shape)
    i = 0
    while i < len(sh):
        if sh[i] < 0:
            raise ValueError("negative dimensions are not allowed")
        i += 1
    n = _dt.prod(sh)
    v = _dt.cast_value(value, dt)
    out: list[float] = []
    i = 0
    while i < n:
        out.append(v)
        i += 1
    return ndarray(out, sh, dt)


def zeros(shape, dtype=None, order: str = "C") -> ndarray:
    dt = FLOAT64 if dtype is None else _dt.dtype_of(dtype)
    return _filled(shape, 0.0, dt)


def ones(shape, dtype=None, order: str = "C") -> ndarray:
    dt = FLOAT64 if dtype is None else _dt.dtype_of(dtype)
    return _filled(shape, 1.0, dt)


def empty(shape, dtype=None, order: str = "C") -> ndarray:
    return zeros(shape, dtype, order)


def full(shape, fill_value, dtype=None, order: str = "C") -> ndarray:
    v = _dt.scalar_to_float(fill_value)
    dt = FLOAT64 if dtype is None else _dt.dtype_of(dtype)
    return _filled(shape, v, dt)


def zeros_like(a, dtype=None, order: str = "K", subok: bool = True) -> ndarray:
    x = array(a)
    dt = x.dtype if dtype is None else _dt.dtype_of(dtype)
    return zeros(x.shape, dt)


def ones_like(a, dtype=None, order: str = "K", subok: bool = True) -> ndarray:
    x = array(a)
    dt = x.dtype if dtype is None else _dt.dtype_of(dtype)
    return ones(x.shape, dt)


def empty_like(a, dtype=None, order: str = "K", subok: bool = True) -> ndarray:
    return zeros_like(a, dtype, order, subok)


def full_like(a, fill_value, dtype=None, order: str = "K", subok: bool = True) -> ndarray:
    x = array(a)
    dt = x.dtype if dtype is None else _dt.dtype_of(dtype)
    return full(x.shape, fill_value, dt)


def arange(start, stop=None, step: float = 1.0, dtype=None) -> ndarray:
    lo = 0.0
    hi = _dt.scalar_to_float(start)
    st: float = step
    if stop is not None:
        lo = hi
        hi = _dt.scalar_to_float(stop)
    if st == 0.0:
        raise ZeroDivisionError("step cannot be 0")
    dt = FLOAT64
    if dtype is not None:
        dt = _dt.dtype_of(dtype)
    elif isinstance(start, int) and not isinstance(start, bool) and st == float(int(st)):
        dt = INT64
    out: list[float] = []
    v: float = lo
    if st > 0.0:
        while v < hi:
            out.append(v)
            v = v + st
    else:
        while v > hi:
            out.append(v)
            v = v + st
    return ndarray(out, [len(out)], dt)


def linspace(start, stop, num: int = 50, endpoint: bool = True,
             retstep: bool = False, dtype=None, axis: int = 0):
    if num <= 0:
        raise ValueError("Number of samples, num, must be positive")
    lo = _dt.scalar_to_float(start)
    hi = _dt.scalar_to_float(stop)
    dt = FLOAT64 if dtype is None else _dt.dtype_of(dtype)
    div = float(num - 1) if endpoint else float(num)
    step = (hi - lo) / div if div != 0.0 else 0.0
    out: list[float] = []
    i = 0
    while i < num:
        out.append(_dt.cast_value(lo + step * float(i), dt))
        i += 1
    arr = ndarray(out, [num], dt)
    if retstep:
        return (arr, step)
    return arr


def eye(N: int, M=None, k: int = 0, dtype=None, order: str = "C") -> ndarray:
    cols = N if M is None else int(M)
    if N < 0 or cols < 0:
        raise ValueError("negative dimensions are not allowed")
    dt = FLOAT64 if dtype is None else _dt.dtype_of(dtype)
    out: list[float] = []
    i = 0
    while i < N:
        j = 0
        while j < cols:
            if j - i == k:
                out.append(_dt.cast_value(1.0, dt))
            else:
                out.append(_dt.cast_value(0.0, dt))
            j += 1
        i += 1
    return ndarray(out, [N, cols], dt)


def identity(n: int, dtype=None) -> ndarray:
    return eye(n, n, 0, dtype)


def copy(a, order: str = "K") -> ndarray:
    return to_ndarray(a).copy(order)


def logspace(start, stop, num: int = 50, endpoint: bool = True,
             base: float = 10.0, dtype=None, axis: int = 0) -> ndarray:
    exps: ndarray = linspace(start, stop, num, endpoint, False, None, axis)
    out: list[float] = []
    i = 0
    while i < exps.size:
        out.append(base ** exps.data[i])
        i += 1
    dt = _dt.float64 if dtype is None else _dt.dtype_of(dtype)
    return ndarray(out, exps.shape, dt)


def geomspace(start, stop, num: int = 50, endpoint: bool = True,
              dtype=None, axis: int = 0) -> ndarray:
    if num <= 0:
        raise ValueError("Number of samples, num, must be positive")
    lo = _dt.scalar_to_float(start)
    hi = _dt.scalar_to_float(stop)
    if lo == 0.0 or hi == 0.0:
        raise ValueError("Geometric sequence cannot include zero")
    if (lo < 0.0) != (hi < 0.0):
        raise ValueError("Geometric sequence cannot contain both positive and negative values")
    sgn = 1.0
    if lo < 0.0:
        sgn = -1.0
        lo = -lo
        hi = -hi
    div = float(num - 1) if endpoint else float(num)
    if div == 0.0:
        out1: list[float] = [sgn * lo]
        dt1 = _dt.float64 if dtype is None else _dt.dtype_of(dtype)
        return ndarray(out1, [1], dt1)
    ratio = (hi / lo) ** (1.0 / div)
    out: list[float] = []
    i = 0
    while i < num:
        out.append(sgn * lo * (ratio ** float(i)))
        i += 1
    dt = _dt.float64 if dtype is None else _dt.dtype_of(dtype)
    return ndarray(out, [num], dt)

