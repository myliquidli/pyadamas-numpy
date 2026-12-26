"""多项式运算：polyval/poly/polyfit/polyadd/polysub/polymul/polydiv/polyder/polyint。"""

import _dtypes as _dt
from _ndarray import ndarray, to_ndarray
from _linalg import lstsq
from _shape_ext import vander

FLOAT64 = _dt.dtype("float64")


def _trim_leading(coeffs: list[float]) -> list[float]:
    i = 0
    while i < len(coeffs) - 1 and coeffs[i] == 0.0:
        i += 1
    out: list[float] = []
    while i < len(coeffs):
        out.append(coeffs[i])
        i += 1
    return out


def _coeff_list(p) -> list[float]:
    a = to_ndarray(p).flatten()
    out: list[float] = []
    i = 0
    while i < a.size:
        out.append(a.data[i])
        i += 1
    return out


def polyval(p, x, tensor: bool = True) -> ndarray:
    c = _coeff_list(p)
    xa = to_ndarray(x)
    rd = _dt.promote_dtypes(to_ndarray(p).dtype, xa.dtype)
    if rd.kind == "b" or rd.kind == "i":
        rd = FLOAT64 if (to_ndarray(p).dtype.kind == "f" or xa.dtype.kind == "f") else rd
    out: list[float] = []
    i = 0
    while i < xa.size:
        xv = xa.data[i]
        acc = 0.0
        j = 0
        while j < len(c):
            acc = acc * xv + c[j]
            j += 1
        out.append(_dt.cast_value(acc, rd))
        i += 1
    return ndarray(out, xa.shape, rd)


def poly(seq_of_zeros) -> ndarray:
    r = to_ndarray(seq_of_zeros).flatten()
    coeffs: list[float] = [1.0]
    i = 0
    while i < r.size:
        rt = r.data[i]
        newc: list[float] = []
        j = 0
        while j < len(coeffs) + 1:
            newc.append(0.0)
            j += 1
        j = 0
        while j < len(coeffs):
            newc[j] = newc[j] + coeffs[j]
            newc[j + 1] = newc[j + 1] - rt * coeffs[j]
            j += 1
        coeffs = newc
        i += 1
    return ndarray(coeffs, [len(coeffs)], FLOAT64)


def _align(a: list[float], b: list[float]) -> tuple:
    na = len(a)
    nb = len(b)
    n = na if na >= nb else nb
    pa: list[float] = []
    pb: list[float] = []
    i = 0
    while i < n - na:
        pa.append(0.0)
        i += 1
    i = 0
    while i < na:
        pa.append(a[i])
        i += 1
    i = 0
    while i < n - nb:
        pb.append(0.0)
        i += 1
    i = 0
    while i < nb:
        pb.append(b[i])
        i += 1
    return (pa, pb)


def polyadd(a1, a2) -> ndarray:
    pa, pb = _align(_coeff_list(a1), _coeff_list(a2))
    out: list[float] = []
    i = 0
    while i < len(pa):
        out.append(pa[i] + pb[i])
        i += 1
    return ndarray(_trim_leading(out), [len(_trim_leading(out))], FLOAT64)


def polysub(a1, a2) -> ndarray:
    pa, pb = _align(_coeff_list(a1), _coeff_list(a2))
    out: list[float] = []
    i = 0
    while i < len(pa):
        out.append(pa[i] - pb[i])
        i += 1
    tr = _trim_leading(out)
    return ndarray(tr, [len(tr)], FLOAT64)


def polymul(a1, a2) -> ndarray:
    a = _coeff_list(a1)
    b = _coeff_list(a2)
    n = len(a) + len(b) - 1
    out: list[float] = []
    i = 0
    while i < n:
        out.append(0.0)
        i += 1
    i = 0
    while i < len(a):
        j = 0
        while j < len(b):
            out[i + j] += a[i] * b[j]
            j += 1
        i += 1
    tr = _trim_leading(out)
    return ndarray(tr, [len(tr)], FLOAT64)


def polydiv(u, v) -> tuple:
    a = _coeff_list(u)
    b = _trim_leading(_coeff_list(v))
    if len(b) == 0 or b[0] == 0.0:
        raise ZeroDivisionError("polynomial division by zero")
    a = _trim_leading(a)
    if len(a) < len(b):
        q: list[float] = [0.0]
        r: list[float] = a
        return (ndarray(q, [1], FLOAT64), ndarray(r, [len(r)], FLOAT64))
    rem: list[float] = []
    i = 0
    while i < len(a):
        rem.append(a[i])
        i += 1
    nq = len(a) - len(b) + 1
    q = []
    i = 0
    while i < nq:
        q.append(0.0)
        i += 1
    i = 0
    while i < nq:
        coef = rem[i] / b[0]
        q[i] = coef
        j = 0
        while j < len(b):
            rem[i + j] -= coef * b[j]
            j += 1
        i += 1
    r: list[float] = []
    i = len(q)
    while i < len(rem):
        r.append(rem[i])
        i += 1
    if len(r) == 0:
        r = [0.0]
    q = _trim_leading(q)
    r = _trim_leading(r)
    return (ndarray(q, [len(q)], FLOAT64), ndarray(r, [len(r)], FLOAT64))


def polyder(p, m: int = 1) -> ndarray:
    c = _coeff_list(p)
    step = 0
    while step < m:
        n = len(c)
        if n <= 1:
            c = [0.0]
        else:
            out: list[float] = []
            i = 0
            while i < n - 1:
                out.append(c[i] * float(n - 1 - i))
                i += 1
            c = out
        step += 1
    tr = _trim_leading(c)
    return ndarray(tr, [len(tr)], FLOAT64)


def polyint(p, m: int = 1, k=None) -> ndarray:
    c = _coeff_list(p)
    step = 0
    kvals: list[float] = []
    if k is not None:
        ka = to_ndarray(k).flatten()
        i = 0
        while i < ka.size:
            kvals.append(ka.data[i])
            i += 1
    while step < m:
        n = len(c)
        out: list[float] = []
        i = 0
        while i < n:
            out.append(c[i] / float(n - i))
            i += 1
        kv = 0.0
        if len(kvals) > 0:
            kv = kvals[0]
            rest: list[float] = []
            i = 1
            while i < len(kvals):
                rest.append(kvals[i])
                i += 1
            kvals = rest
        out.append(kv)
        c = out
        step += 1
    return ndarray(c, [len(c)], FLOAT64)


def polyfit(x, y, deg: int, rcond=None, full: bool = False, w=None) -> ndarray:
    if full:
        raise ValueError("polyfit full=True not supported")
    xa = to_ndarray(x).flatten()
    ya = to_ndarray(y).flatten()
    V = vander(xa, int(deg) + 1)
    res = lstsq(V, ya, rcond)
    return res[0]
