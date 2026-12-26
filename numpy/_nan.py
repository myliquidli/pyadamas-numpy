"""NaN 家族规约与比较判定：nan* / isclose / allclose / array_equal / array_equiv。"""

import math
import _dtypes as _dt
from _ndarray import ndarray, to_ndarray
import _sort as _srt

FLOAT64 = _dt.dtype("float64")
INT64 = _dt.dtype("int64")
BOOL = _dt.dtype("bool")


def _line_vals(a: ndarray, ax: int, outer: int, dim: int, inner: int, o: int, q: int) -> list[float]:
    vals: list[float] = []
    k = 0
    while k < dim:
        vals.append(a.data[(o * dim + k) * inner + q])
        k += 1
    return vals


def _clean(vals: list[float]) -> list[float]:
    out: list[float] = []
    i = 0
    while i < len(vals):
        if not math.isnan(vals[i]):
            out.append(vals[i])
        i += 1
    return out


def _line_stat(vals: list[float], mode: int, ddof: int = 0) -> float:
    c = _clean(vals)
    n = len(c)
    if mode == 0:
        s = 0.0
        i = 0
        while i < n:
            s += c[i]
            i += 1
        return s
    if mode == 1:
        p = 1.0
        i = 0
        while i < n:
            p *= c[i]
            i += 1
        return p
    if n == 0:
        if mode == 2 or mode == 3 or mode == 4 or mode == 5 or mode == 6:
            return float("nan")
    if mode == 2:
        mn = c[0]
        i = 1
        while i < n:
            if c[i] < mn:
                mn = c[i]
            i += 1
        return mn
    if mode == 3:
        mx = c[0]
        i = 1
        while i < n:
            if c[i] > mx:
                mx = c[i]
            i += 1
        return mx
    if mode == 4:
        s = 0.0
        i = 0
        while i < n:
            s += c[i]
            i += 1
        return s / float(n)
    if mode == 5 or mode == 6:
        m = 0.0
        i = 0
        while i < n:
            m += c[i]
            i += 1
        m = m / float(n)
        ss = 0.0
        i = 0
        while i < n:
            dv = c[i] - m
            ss += dv * dv
            i += 1
        den = float(n - ddof)
        if den <= 0.0:
            return float("nan")
        v = ss / den
        if mode == 6:
            return math.sqrt(v)
        return v
    raise ValueError("unknown nan stat mode")


def _reduce_nan(a, axis, keepdims: bool, mode: int, ddof: int = 0) -> ndarray:
    x = to_ndarray(a)
    if axis is None:
        if mode == 1:
            v = 1.0
            empty = True
            i = 0
            while i < x.size:
                if not math.isnan(x.data[i]):
                    v *= x.data[i]
                    empty = False
                i += 1
            if empty:
                v = 1.0
            if keepdims:
                sh: list[int] = []
                i = 0
                while i < x.ndim:
                    sh.append(1)
                    i += 1
                return ndarray([v], sh, FLOAT64)
            return ndarray([v], [], FLOAT64)
        v2 = _line_stat(x.flatten().data, mode, ddof)
        if keepdims:
            sh2: list[int] = []
            i = 0
            while i < x.ndim:
                sh2.append(1)
                i += 1
            return ndarray([v2], sh2, FLOAT64)
        return ndarray([v2], [], FLOAT64)
    ax = _dt.normalize_axis(axis, x.ndim)
    outer = 1
    i = 0
    while i < ax:
        outer *= x.shape[i]
        i += 1
    inner = 1
    i = ax + 1
    while i < x.ndim:
        inner *= x.shape[i]
        i += 1
    dim = x.shape[ax]
    out_shape: list[int] = []
    i = 0
    while i < x.ndim:
        if i == ax:
            if keepdims:
                out_shape.append(1)
        else:
            out_shape.append(x.shape[i])
        i += 1
    res: list[float] = []
    o = 0
    while o < outer:
        q = 0
        while q < inner:
            vals = _line_vals(x, ax, outer, dim, inner, o, q)
            res.append(_line_stat(vals, mode, ddof))
            q += 1
        o += 1
    return ndarray(res, out_shape, FLOAT64)


def nansum(a, axis=None, dtype=None, out=None, keepdims: bool = False,
           initial=None, where=None) -> ndarray:
    return _reduce_nan(a, axis, keepdims, 0)


def nanprod(a, axis=None, dtype=None, out=None, keepdims: bool = False,
            initial=None, where=None) -> ndarray:
    return _reduce_nan(a, axis, keepdims, 1)


def nanmin(a, axis=None, out=None, keepdims: bool = False, initial=None,
           where=None) -> ndarray:
    return _reduce_nan(a, axis, keepdims, 2)


def nanmax(a, axis=None, out=None, keepdims: bool = False, initial=None,
           where=None) -> ndarray:
    return _reduce_nan(a, axis, keepdims, 3)


def nanmean(a, axis=None, dtype=None, out=None, keepdims: bool = False,
            where=None) -> ndarray:
    return _reduce_nan(a, axis, keepdims, 4)


def nanvar(a, axis=None, dtype=None, out=None, ddof: int = 0,
           keepdims: bool = False, where=None) -> ndarray:
    return _reduce_nan(a, axis, keepdims, 5, ddof)


def nanstd(a, axis=None, dtype=None, out=None, ddof: int = 0,
           keepdims: bool = False, where=None) -> ndarray:
    return _reduce_nan(a, axis, keepdims, 6, ddof)


def _nan_quantile_line(vals: list[float], q: float) -> float:
    c = _clean(vals)
    n = len(c)
    if n == 0:
        return float("nan")
    sv = _srt._sort_flat(c)
    if n == 1:
        return sv[0]
    pos = q * float(n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo < 0:
        lo = 0
    if hi >= n:
        hi = n - 1
    frac = pos - float(lo)
    if hi == lo:
        return sv[lo]
    return sv[lo] * (1.0 - frac) + sv[hi] * frac


def _nan_quantile(a, q, axis, keepdims: bool) -> ndarray:
    x = to_ndarray(a)
    qa = to_ndarray(q)
    if axis is None:
        flat = x.flatten().data
        if qa.ndim == 0:
            v = _nan_quantile_line(flat, float(qa.data[0]))
            if keepdims:
                sh: list[int] = []
                i = 0
                while i < x.ndim:
                    sh.append(1)
                    i += 1
                return ndarray([v], sh, FLOAT64)
            return ndarray([v], [], FLOAT64)
        out_v: list[float] = []
        i = 0
        while i < qa.size:
            out_v.append(_nan_quantile_line(flat, float(qa.data[i])))
            i += 1
        return ndarray(out_v, [qa.size], FLOAT64)
    ax = _dt.normalize_axis(axis, x.ndim)
    outer = 1
    i = 0
    while i < ax:
        outer *= x.shape[i]
        i += 1
    inner = 1
    i = ax + 1
    while i < x.ndim:
        inner *= x.shape[i]
        i += 1
    dim = x.shape[ax]
    out_shape: list[int] = []
    if qa.ndim > 0:
        out_shape.append(qa.size)
    i = 0
    while i < x.ndim:
        if i == ax:
            if keepdims:
                out_shape.append(1)
        else:
            out_shape.append(x.shape[i])
        i += 1
    res: list[float] = []
    qi = 0
    while qi < qa.size:
        qv = float(qa.data[qi])
        o = 0
        while o < outer:
            qs = 0
            while qs < inner:
                vals = _line_vals(x, ax, outer, dim, inner, o, qs)
                res.append(_nan_quantile_line(vals, qv))
                qs += 1
            o += 1
        qi += 1
    return ndarray(res, out_shape, FLOAT64)


def nanquantile(a, q, axis=None, out=None, overwrite_input: bool = False,
                method: str = "linear", keepdims: bool = False) -> ndarray:
    return _nan_quantile(a, q, axis, keepdims)


def nanpercentile(a, q, axis=None, out=None, overwrite_input: bool = False,
                  method: str = "linear", keepdims: bool = False) -> ndarray:
    qa = to_ndarray(q)
    qs: list[float] = []
    i = 0
    while i < qa.size:
        qs.append(float(qa.data[i]) / 100.0)
        i += 1
    return _nan_quantile(a, ndarray(qs, qa.shape, FLOAT64), axis, keepdims)


def nanmedian(a, axis=None, out=None, overwrite_input: bool = False,
              keepdims: bool = False) -> ndarray:
    return _nan_quantile(a, 0.5, axis, keepdims)


def _nan_arg_line(vals: list[float], find_max: bool) -> float:
    best_i = -1
    best_v = 0.0
    i = 0
    while i < len(vals):
        v = vals[i]
        if not math.isnan(v):
            if best_i < 0:
                best_i = i
                best_v = v
            elif find_max:
                if v > best_v:
                    best_v = v
                    best_i = i
            else:
                if v < best_v:
                    best_v = v
                    best_i = i
        i += 1
    if best_i < 0:
        raise ValueError("All-NaN slice encountered")
    return float(best_i)


def _nan_argreduce(a, axis, keepdims: bool, find_max: bool) -> ndarray:
    x = to_ndarray(a)
    if axis is None:
        v = _nan_arg_line(x.flatten().data, find_max)
        return ndarray([v], [], INT64)
    ax = _dt.normalize_axis(axis, x.ndim)
    outer = 1
    i = 0
    while i < ax:
        outer *= x.shape[i]
        i += 1
    inner = 1
    i = ax + 1
    while i < x.ndim:
        inner *= x.shape[i]
        i += 1
    dim = x.shape[ax]
    out_shape: list[int] = []
    i = 0
    while i < x.ndim:
        if i == ax:
            if keepdims:
                out_shape.append(1)
        else:
            out_shape.append(x.shape[i])
        i += 1
    res: list[float] = []
    o = 0
    while o < outer:
        q = 0
        while q < inner:
            vals = _line_vals(x, ax, outer, dim, inner, o, q)
            res.append(_nan_arg_line(vals, find_max))
            q += 1
        o += 1
    return ndarray(res, out_shape, INT64)


def nanargmin(a, axis=None, out=None, keepdims: bool = False) -> ndarray:
    return _nan_argreduce(a, axis, keepdims, False)


def nanargmax(a, axis=None, out=None, keepdims: bool = False) -> ndarray:
    return _nan_argreduce(a, axis, keepdims, True)


def isclose(a, b, rtol: float = 1e-05, atol: float = 1e-08,
            equal_nan: bool = False) -> ndarray:
    x = to_ndarray(a)
    y = to_ndarray(b)
    sh = _dt.broadcast_shapes(x.shape, y.shape)
    xd = _dt.broadcast_data(x.data, x.shape, sh)
    yd = _dt.broadcast_data(y.data, y.shape, sh)
    out: list[float] = []
    i = 0
    while i < len(xd):
        xv = xd[i]
        yv = yd[i]
        ok = False
        if math.isnan(xv) or math.isnan(yv):
            ok = equal_nan and math.isnan(xv) and math.isnan(yv)
        elif math.isinf(xv) or math.isinf(yv):
            ok = xv == yv
        else:
            ok = abs(xv - yv) <= atol + rtol * abs(yv)
        if ok:
            out.append(1.0)
        else:
            out.append(0.0)
        i += 1
    return ndarray(out, sh, BOOL)


def allclose(a, b, rtol: float = 1e-05, atol: float = 1e-08,
             equal_nan: bool = False) -> bool:
    c = isclose(a, b, rtol, atol, equal_nan)
    i = 0
    while i < c.size:
        if c.data[i] == 0.0:
            return False
        i += 1
    return True


def array_equal(a1, a2, equal_nan: bool = False) -> bool:
    x = to_ndarray(a1)
    y = to_ndarray(a2)
    if x.shape != y.shape:
        return False
    i = 0
    while i < x.size:
        xv = x.data[i]
        yv = y.data[i]
        if math.isnan(xv) and math.isnan(yv):
            if not equal_nan:
                return False
        elif xv != yv:
            return False
        i += 1
    return True


def array_equiv(a1, a2) -> bool:
    x = to_ndarray(a1)
    y = to_ndarray(a2)
    try:
        sh = _dt.broadcast_shapes(x.shape, y.shape)
    except ValueError:
        return False
    xd = _dt.broadcast_data(x.data, x.shape, sh)
    yd = _dt.broadcast_data(y.data, y.shape, sh)
    i = 0
    while i < len(xd):
        a = xd[i]
        b = yd[i]
        if math.isnan(a) and math.isnan(b):
            pass
        elif a != b:
            return False
        i += 1
    return True
