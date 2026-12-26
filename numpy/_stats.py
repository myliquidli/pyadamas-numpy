"""统计函数：median / quantile / percentile / average / ptp（纯 PyAdamas）。"""

import math
import _dtypes as _dt
from _ndarray import ndarray, to_ndarray, _reduce_impl, _mean_impl, _binary
from _dtypes import dtype as _DType
import _shape as _sh
import _sort as _srt

FLOAT64 = _dt.dtype("float64")
INT64 = _dt.dtype("int64")


def _axis_of(axis, ndim: int) -> int:
    return _dt.normalize_axis(axis, ndim)


def _line_vals(a: ndarray, axis: int, outer: int, dim: int, inner: int, o: int, q: int) -> list[float]:
    vals: list[float] = []
    k = 0
    while k < dim:
        vals.append(a.data[(o * dim + k) * inner + q])
        k += 1
    return vals


def _interp(vals: list[float], pos: float) -> float:
    n = len(vals)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo < 0:
        lo = 0
    if hi >= n:
        hi = n - 1
    frac = pos - float(lo)
    if hi == lo:
        return vals[lo]
    return vals[lo] * (1.0 - frac) + vals[hi] * frac


def _quantile_scalar(vals: list[float], q: float) -> float:
    sv = _srt._sort_flat(vals)
    if len(sv) == 0:
        return float("nan")
    if len(sv) == 1:
        return sv[0]
    pos = q * float(len(sv) - 1)
    return _interp(sv, pos)


def quantile(a, q, axis=None, out=None, overwrite_input: bool = False,
             method: str = "linear", keepdims: bool = False) -> ndarray:
    x = to_ndarray(a)
    qa = to_ndarray(q)
    if qa.ndim > 1:
        raise ValueError("q must be a scalar or 1-D")
    if axis is None:
        vals = x.flatten().data
        if qa.ndim == 0:
            v = _quantile_scalar(vals, float(qa.data[0]))
            if keepdims:
                sh: list[int] = []
                i = 0
                while i < x.ndim:
                    sh.append(1)
                    i += 1
                return ndarray([v], sh, FLOAT64)
            return ndarray([v], [], FLOAT64)
        out_vals: list[float] = []
        i = 0
        while i < qa.size:
            out_vals.append(_quantile_scalar(vals, float(qa.data[i])))
            i += 1
        return ndarray(out_vals, [qa.size], FLOAT64)
    ax = _axis_of(axis, x.ndim)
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
        if i != ax:
            out_shape.append(x.shape[i])
        elif keepdims:
            out_shape.append(1)
        i += 1
    if qa.ndim > 0:
        new_shape: list[int] = [qa.size]
        i = 0
        while i < x.ndim:
            if i != ax:
                new_shape.append(x.shape[i])
            i += 1
        out_shape = new_shape
    res: list[float] = []
    qi = 0
    while qi < qa.size:
        qv = float(qa.data[qi])
        o = 0
        while o < outer:
            qs = 0
            while qs < inner:
                vals = _line_vals(x, ax, outer, dim, inner, o, qs)
                res.append(_quantile_scalar(vals, qv))
                qs += 1
            o += 1
        qi += 1
    return ndarray(res, out_shape, FLOAT64)


def percentile(a, q, axis=None, out=None, overwrite_input: bool = False,
               method: str = "linear", keepdims: bool = False) -> ndarray:
    qa = to_ndarray(q)
    qs: list[float] = []
    i = 0
    while i < qa.size:
        qs.append(float(qa.data[i]) / 100.0)
        i += 1
    qn = ndarray(qs, qa.shape, FLOAT64)
    return quantile(a, qn, axis, out, overwrite_input, method, keepdims)


def median(a, axis=None, out=None, overwrite_input: bool = False,
           keepdims: bool = False) -> ndarray:
    return quantile(a, 0.5, axis, out, overwrite_input, "linear", keepdims)


def average(a, axis=None, weights=None, returned: bool = False) -> ndarray:
    if returned:
        raise ValueError("returned=True not supported by pya numpy average")
    x = to_ndarray(a)
    if weights is None:
        return _mean_impl(x, axis, False, None)
    w = to_ndarray(weights)
    if axis is None:
        if w.size != x.size:
            raise ValueError("weights must match a")
        xf = x.flatten()
        wf = w.flatten()
        num = 0.0
        den = 0.0
        i = 0
        while i < xf.size:
            num += xf.data[i] * wf.data[i]
            den += wf.data[i]
            i += 1
        return ndarray([num / den], [], FLOAT64)
    ax = _axis_of(axis, x.ndim)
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
    if w.ndim == 1 and w.size == dim:
        num_l: list[float] = []
        o = 0
        while o < outer:
            q = 0
            while q < inner:
                num = 0.0
                den = 0.0
                k = 0
                while k < dim:
                    wv = w.data[k]
                    num += x.data[(o * dim + k) * inner + q] * wv
                    den += wv
                    k += 1
                num_l.append(num / den)
                q += 1
            o += 1
        out_shape: list[int] = []
        i = 0
        while i < x.ndim:
            if i != ax:
                out_shape.append(x.shape[i])
            i += 1
        return ndarray(num_l, out_shape, FLOAT64)
    if w.size != x.size:
        raise ValueError("weights shape not supported")
    wf2 = w.flatten()
    xf2 = x.flatten()
    num2 = 0.0
    den2 = 0.0
    i = 0
    while i < xf2.size:
        num2 += xf2.data[i] * wf2.data[i]
        den2 += wf2.data[i]
        i += 1
    return ndarray([num2 / den2], [], FLOAT64)


def ptp(a, axis=None, out=None, keepdims: bool = False) -> ndarray:
    x = to_ndarray(a)
    hi = _reduce_impl(x, 3, axis, keepdims, None)
    lo = _reduce_impl(x, 2, axis, keepdims, None)
    return _binary(hi, lo, 1)


def _as_2var_rows(x, y) -> list[list[float]]:
    xa = to_ndarray(x)
    if y is not None:
        ya = to_ndarray(y)
        r1: list[float] = []
        i = 0
        while i < xa.size:
            r1.append(xa.flatten().data[i])
            i += 1
        r2: list[float] = []
        i = 0
        while i < ya.size:
            r2.append(ya.flatten().data[i])
            i += 1
        return [r1, r2]
    if xa.ndim == 1:
        r: list[float] = []
        i = 0
        while i < xa.size:
            r.append(xa.data[i])
            i += 1
        return [r]
    rows: list[list[float]] = []
    n = xa.shape[0]
    m = xa.shape[1] if xa.ndim > 1 else 1
    i = 0
    while i < n:
        row: list[float] = []
        j = 0
        while j < m:
            row.append(xa.data[i * m + j])
            j += 1
        rows.append(row)
        i += 1
    return rows


def cov(m, y=None, rowvar: bool = True, bias: bool = False, ddof=None,
        fweights=None, aweights=None) -> ndarray:
    rows = _as_2var_rows(m, y)
    nvar = len(rows)
    n = len(rows[0])
    d = n - (0 if bias else 1) if ddof is None else n - int(ddof)
    if d <= 0:
        return ndarray([float("nan")], [], FLOAT64)
    means: list[float] = []
    i = 0
    while i < nvar:
        s = 0.0
        j = 0
        while j < n:
            s += rows[i][j]
            j += 1
        means.append(s / float(n))
        i += 1
    out: list[float] = []
    if nvar == 1:
        s = 0.0
        j = 0
        while j < n:
            dv = rows[0][j] - means[0]
            s += dv * dv
            j += 1
        return ndarray([s / float(d)], [], FLOAT64)
    i = 0
    while i < nvar:
        j = 0
        while j < nvar:
            s = 0.0
            k = 0
            while k < n:
                s += (rows[i][k] - means[i]) * (rows[j][k] - means[j])
                k += 1
            out.append(s / float(d))
            j += 1
        i += 1
    return ndarray(out, [nvar, nvar], FLOAT64)


def corrcoef(x, y=None, rowvar: bool = True) -> ndarray:
    rows = _as_2var_rows(x, y)
    nvar = len(rows)
    c = cov(x, y)
    sd: list[float] = []
    i = 0
    while i < nvar:
        v = c.data[i * nvar + i]
        sd.append(math.sqrt(v))
        i += 1
    out: list[float] = []
    i = 0
    while i < nvar:
        j = 0
        while j < nvar:
            out.append(c.data[i * nvar + j] / (sd[i] * sd[j]))
            j += 1
        i += 1
    return ndarray(out, [nvar, nvar], FLOAT64)


def bincount(x, weights=None, minlength: int = 0) -> ndarray:
    a = to_ndarray(x).flatten()
    maxv = 0
    i = 0
    while i < a.size:
        v = int(a.data[i])
        if v > maxv:
            maxv = v
        i += 1
    size = maxv + 1
    if minlength > size:
        size = int(minlength)
    has_w = weights is not None
    w = None
    if has_w:
        w = to_ndarray(weights).flatten()
    out: list[float] = []
    i = 0
    while i < size:
        out.append(0.0)
        i += 1
    i = 0
    while i < a.size:
        k = int(a.data[i])
        if has_w:
            out[k] += w.data[i]
        else:
            out[k] += 1.0
        i += 1
    if has_w:
        return ndarray(out, [size], FLOAT64)
    return ndarray(out, [size], INT64)


def histogram(a, bins=10, range=None, density=None, weights=None) -> tuple:
    x = to_ndarray(a).flatten()
    w = None
    if weights is not None:
        w = to_ndarray(weights).flatten()
    lo = 0.0
    hi = 0.0
    if range is not None:
        rg = _dt.shape_tuple(range)
        lo = float(rg[0])
        hi = float(rg[1])
    else:
        if x.size == 0:
            lo = 0.0
            hi = 1.0
        else:
            lo = x.data[0]
            hi = x.data[0]
            i = 0
            while i < x.size:
                if x.data[i] < lo:
                    lo = x.data[i]
                if x.data[i] > hi:
                    hi = x.data[i]
                i += 1
    edges: list[float] = []
    if isinstance(bins, int):
        nb = int(bins)
        if nb <= 0:
            raise ValueError("bins must be positive")
        if hi == lo:
            hi = lo + 1.0
        i = 0
        while i <= nb:
            edges.append(lo + (hi - lo) * float(i) / float(nb))
            i += 1
    else:
        be = to_ndarray(bins).flatten()
        i = 0
        while i < be.size:
            edges.append(be.data[i])
            i += 1
    nbins = len(edges) - 1
    counts: list[float] = []
    i = 0
    while i < nbins:
        counts.append(0.0)
        i += 1
    i = 0
    while i < x.size:
        v = x.data[i]
        if v >= edges[0] and v <= edges[nbins]:
            # 二分定位 bin，最后一个区间左闭右闭
            l = 0
            r = nbins
            while l < r:
                mid = l + (r - l) // 2
                if v < edges[mid + 1]:
                    r = mid
                else:
                    l = mid + 1
            b = l
            if b >= nbins:
                b = nbins - 1
            if w is None:
                counts[b] += 1.0
            else:
                counts[b] += w.data[i]
        i += 1
    if density:
        total = 0.0
        i = 0
        while i < nbins:
            total += counts[i]
            i += 1
        i = 0
        while i < nbins:
            width = edges[i + 1] - edges[i]
            if total != 0.0 and width != 0.0:
                counts[i] = counts[i] / (total * width)
            i += 1
    if density or w is not None:
        hist = ndarray(counts, [nbins], FLOAT64)
    else:
        hist = ndarray(counts, [nbins], INT64)
    return (hist, ndarray(edges, [len(edges)], FLOAT64))


def trapezoid(y, x=None, dx: float = 1.0, axis: int = -1) -> ndarray:
    a = to_ndarray(y)
    if a.ndim == 0:
        return a.copy()
    ax = _dt.normalize_axis(axis, a.ndim)
    outer = 1
    i = 0
    while i < ax:
        outer *= a.shape[i]
        i += 1
    inner = 1
    i = ax + 1
    while i < a.ndim:
        inner *= a.shape[i]
        i += 1
    dim = a.shape[ax]
    xa = None
    if x is not None:
        xa = to_ndarray(x).flatten()
        if xa.size != dim:
            raise ValueError("x length must match axis length")
    out: list[float] = []
    o = 0
    while o < outer:
        q = 0
        while q < inner:
            acc = 0.0
            k = 0
            while k < dim - 1:
                v0 = a.data[(o * dim + k) * inner + q]
                v1 = a.data[(o * dim + k + 1) * inner + q]
                h = dx
                if xa is not None:
                    h = xa.data[k + 1] - xa.data[k]
                acc += 0.5 * (v0 + v1) * h
                k += 1
            out.append(acc)
            q += 1
        o += 1
    sh: list[int] = []
    i = 0
    while i < a.ndim:
        if i != ax:
            sh.append(a.shape[i])
        i += 1
    return ndarray(out, sh, FLOAT64)


def trapz(y, x=None, dx: float = 1.0, axis: int = -1) -> ndarray:
    return trapezoid(y, x, dx, axis)


def interp(x, xp, fp, left=None, right=None, period=None) -> ndarray:
    qx = to_ndarray(x)
    xv = to_ndarray(xp).flatten()
    fv = to_ndarray(fp).flatten()
    n = xv.size
    if n == 0:
        raise ValueError("xp must not be empty")
    if fv.size != n:
        raise ValueError("fp length must match xp")
    lv = fv.data[0] if left is None else _dt.scalar_to_float(left)
    rv = fv.data[n - 1] if right is None else _dt.scalar_to_float(right)
    out: list[float] = []
    i = 0
    while i < qx.size:
        t = qx.data[i]
        if period is not None:
            pv = _dt.scalar_to_float(period)
            t = (t - xv.data[0]) % pv + xv.data[0]
        if t < xv.data[0]:
            out.append(lv)
        elif t > xv.data[n - 1]:
            out.append(rv)
        elif t == xv.data[n - 1]:
            out.append(fv.data[n - 1])
        else:
            # 二分查找区间
            lo = 0
            hi = n - 1
            while hi - lo > 1:
                mid = lo + (hi - lo) // 2
                if xv.data[mid] <= t:
                    lo = mid
                else:
                    hi = mid
            x0 = xv.data[lo]
            x1 = xv.data[hi]
            if x1 == x0:
                out.append(fv.data[lo])
            else:
                frac = (t - x0) / (x1 - x0)
                out.append(fv.data[lo] * (1.0 - frac) + fv.data[hi] * frac)
        i += 1
    return ndarray(out, qx.shape, FLOAT64)


def digitize(x, bins, right: bool = False) -> ndarray:
    a = to_ndarray(x)
    b = to_ndarray(bins).flatten()
    n = b.size
    out: list[float] = []
    i = 0
    while i < a.size:
        v = a.data[i]
        lo = 0
        hi = n
        while lo < hi:
            mid = lo + (hi - lo) // 2
            if right:
                if v < b.data[mid]:
                    hi = mid
                else:
                    lo = mid + 1
            else:
                if v <= b.data[mid]:
                    hi = mid
                else:
                    lo = mid + 1
        out.append(float(lo))
        i += 1
    return ndarray(out, a.shape, INT64)


def histogram_bin_edges(a, bins=10, range=None, weights=None) -> ndarray:
    hr = histogram(a, bins, range, None, weights)
    return hr[1]
