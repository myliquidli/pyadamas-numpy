"""线性代数：dot/matmul/inner/outer/trace/diag/norm/solve/inv/det（纯 PyAdamas）。"""

import math
import _dtypes as _dt
from _dtypes import dtype as _DType
from _ndarray import ndarray, generic, to_ndarray
import _shape as _sh
import _shape_ext as _she
import _reduce as _rd
import _ufunc as _uf
import _creation as _cr

FLOAT64 = _dt.dtype("float64")
FLOAT32 = _dt.dtype("float32")
INT64 = _dt.dtype("int64")
INT32 = _dt.dtype("int32")
BOOL = _dt.dtype("bool")



def _matmul_2d(a: ndarray, b: ndarray) -> ndarray:
    m = a.shape[0]
    k1 = a.shape[1]
    k2 = b.shape[0]
    p = b.shape[1]
    if k1 != k2:
        raise ValueError("shapes " + _dt.fmt_ints(a.shape) + " and " + _dt.fmt_ints(b.shape) + " not aligned")
    rd = _dt.promote_dtypes(a.dtype, b.dtype)
    out: list[float] = []
    i = 0
    while i < m:
        j = 0
        while j < p:
            acc = 0.0
            t = 0
            while t < k1:
                acc += a.data[i * k1 + t] * b.data[t * p + j]
                t += 1
            out.append(_dt.cast_value(acc, rd))
            j += 1
        i += 1
    return ndarray(out, [m, p], rd)


def dot(a, b) -> ndarray:
    """NumPy dot：1D·1D 返回标量，其余返回 ndarray。"""
    x = to_ndarray(a)
    y = to_ndarray(b)
    if x.ndim == 1 and y.ndim == 1:
        if x.shape[0] != y.shape[0]:
            raise ValueError("shapes " + _dt.fmt_ints(x.shape) + " and " + _dt.fmt_ints(y.shape) + " not aligned")
        acc = 0.0
        i = 0
        while i < x.shape[0]:
            acc += x.data[i] * y.data[i]
            i += 1
        rd = _dt.promote_dtypes(x.dtype, y.dtype)
        v = _dt.cast_value(acc, rd)
        return ndarray([v], [], rd)
    if x.ndim == 1:
        if y.ndim != 2 or x.shape[0] != y.shape[0]:
            raise ValueError("shapes " + _dt.fmt_ints(x.shape) + " and " + _dt.fmt_ints(y.shape) + " not aligned")
        r = _matmul_2d(_sh.reshape(x, [1, x.shape[0]]), y)
        return _sh.reshape(r, [r.shape[1]])
    if y.ndim == 1:
        if x.ndim != 2 or x.shape[1] != y.shape[0]:
            raise ValueError("shapes " + _dt.fmt_ints(x.shape) + " and " + _dt.fmt_ints(y.shape) + " not aligned")
        r = _matmul_2d(x, _sh.reshape(y, [y.shape[0], 1]))
        return _sh.reshape(r, [r.shape[0]])
    if x.ndim == 2 and y.ndim == 2:
        r2 = _matmul_2d(x, y)
        return r2
    raise ValueError("dot supports 0-D, 1-D and 2-D operands")


def matmul(a, b) -> ndarray:
    """NumPy matmul：支持 1D/2D/3D 及批次广播（委托 ndarray 的 @）。"""
    return to_ndarray(a) @ to_ndarray(b)


def inner(a, b) -> ndarray:
    x = to_ndarray(a).ravel()
    y = to_ndarray(b).ravel()
    if x.shape[0] != y.shape[0]:
        raise ValueError("shapes not aligned for inner product")
    acc = 0.0
    i = 0
    while i < x.shape[0]:
        acc += x.data[i] * y.data[i]
        i += 1
    rd = _dt.promote_dtypes(x.dtype, y.dtype)
    return ndarray([_dt.cast_value(acc, rd)], [], rd)


def outer(a, b) -> ndarray:
    x = to_ndarray(a).ravel()
    y = to_ndarray(b).ravel()
    n = x.shape[0]
    m = y.shape[0]
    rd = _dt.promote_dtypes(x.dtype, y.dtype)
    out: list[float] = []
    i = 0
    while i < n:
        j = 0
        while j < m:
            out.append(_dt.cast_value(x.data[i] * y.data[j], rd))
            j += 1
        i += 1
    return ndarray(out, [n, m], rd)


def trace(a, offset: int = 0, axis1: int = 0, axis2: int = 1, dtype=None) -> ndarray:
    x = to_ndarray(a)
    if x.ndim < 2:
        raise ValueError("trace requires at least 2 dimensions")
    x = _sh.swapaxes(x, axis1, axis2)
    n = x.shape[0]
    m = x.shape[1]
    acc = 0.0
    i = 0
    while i < n:
        j = i + offset
        if j >= 0 and j < m:
            acc += x.data[i * m + j]
        i += 1
    rd = x.dtype if dtype is None else _dt.dtype_of(dtype)
    return ndarray([_dt.cast_value(acc, rd)], [], rd)


def diag(v, k: int = 0) -> ndarray:
    x = to_ndarray(v)
    if x.ndim == 1:
        n = x.shape[0]
        size = n + abs(k)
        out: list[float] = []
        i = 0
        while i < size:
            j = 0
            while j < size:
                if j - i == k and i < n and j < n:
                    out.append(x.data[i])
                else:
                    out.append(0.0)
                j += 1
            i += 1
        return ndarray(out, [size, size], x.dtype)
    if x.ndim == 2:
        n = x.shape[0]
        m = x.shape[1]
        out2: list[float] = []
        i = 0
        while i < n:
            j = i - k
            if j >= 0 and j < m:
                out2.append(x.data[i * m + j])
            i += 1
        return ndarray(out2, [len(out2)], x.dtype)
    raise ValueError("Input must be 1- or 2-d")


def norm(x, ord=None, axis=None, keepdims: bool = False) -> ndarray:
    a = to_ndarray(x)
    if axis is not None:
        a = _rd.sum(a * a, axis, True)
        return _uf.sqrt(a)
    if a.ndim == 1:
        if ord is None or ord == 2:
            acc = 0.0
            i = 0
            while i < a.size:
                acc += a.data[i] * a.data[i]
                i += 1
            return ndarray([math.sqrt(acc)], [], FLOAT64)
        if ord == 1:
            acc1 = 0.0
            i = 0
            while i < a.size:
                acc1 += abs(a.data[i])
                i += 1
            return ndarray([acc1], [], FLOAT64)
        if ord == float("inf"):
            mx = 0.0
            i = 0
            while i < a.size:
                if abs(a.data[i]) > mx:
                    mx = abs(a.data[i])
                i += 1
            return ndarray([mx], [], FLOAT64)
        raise ValueError("norm ord not supported")
    if a.ndim == 2:
        if ord is None or ord == "fro" or ord == 2:
            acc = 0.0
            i = 0
            while i < a.size:
                acc += a.data[i] * a.data[i]
                i += 1
            return ndarray([math.sqrt(acc)], [], FLOAT64)
        if ord == 1:
            n = a.shape[0]
            m = a.shape[1]
            best = 0.0
            j = 0
            while j < m:
                col = 0.0
                i = 0
                while i < n:
                    col += abs(a.data[i * m + j])
                    i += 1
                if col > best:
                    best = col
                j += 1
            return ndarray([best], [], FLOAT64)
        raise ValueError("norm ord not supported")
    raise ValueError("norm supports 1-D and 2-D arrays")


def solve(a: ndarray, b: ndarray) -> ndarray:
    """高斯消元（列主元）求解线性方程组 A x = B。"""
    x: ndarray = a
    y: ndarray = b
    if x.ndim != 2:
        raise ValueError("a must be 2-D")
    n: int = x.shape[0]
    if x.shape[1] != n:
        raise ValueError("a must be square")
    rhs_is_vec = y.ndim == 1
    if rhs_is_vec:
        if y.shape[0] != n:
            raise ValueError("b shape mismatch")
        B: ndarray = _sh.reshape(y, [n, 1])
    else:
        B = y
    if B.shape[0] != n:
        raise ValueError("b shape mismatch")
    nrhs: int = B.shape[1]
    stride: int = n + nrhs
    aug: list[float] = []
    r1: int = 0
    while r1 < n:
        c1: int = 0
        while c1 < n:
            aug.append(x.data[r1 * n + c1])
            c1 = c1 + 1
        c1 = 0
        while c1 < nrhs:
            aug.append(B.data[r1 * nrhs + c1])
            c1 = c1 + 1
        r1 = r1 + 1
    k: int = 0
    while k < n:
        piv: int = k
        best: float = abs(aug[k * stride + k])
        r2: int = k + 1
        while r2 < n:
            v: float = abs(aug[r2 * stride + k])
            if v > best:
                best = v
                piv = r2
            r2 = r2 + 1
        if best == 0.0:
            raise ValueError("Singular matrix")
        if piv != k:
            c2: int = k
            while c2 < stride:
                t2: float = aug[k * stride + c2]
                aug[k * stride + c2] = aug[piv * stride + c2]
                aug[piv * stride + c2] = t2
                c2 = c2 + 1
        diag: float = aug[k * stride + k]
        r3: int = k + 1
        while r3 < n:
            factor: float = aug[r3 * stride + k] / diag
            c3: int = k
            while c3 < stride:
                aug[r3 * stride + c3] = aug[r3 * stride + c3] - factor * aug[k * stride + c3]
                c3 = c3 + 1
            r3 = r3 + 1
        k = k + 1
    res: list[float] = []
    r4: int = 0
    while r4 < n:
        c4: int = 0
        while c4 < nrhs:
            res.append(0.0)
            c4 = c4 + 1
        r4 = r4 + 1
    r5: int = n - 1
    while r5 >= 0:
        c5: int = 0
        while c5 < nrhs:
            acc: float = aug[r5 * stride + n + c5]
            t5: int = r5 + 1
            while t5 < n:
                acc = acc - aug[r5 * stride + t5] * res[t5 * nrhs + c5]
                t5 = t5 + 1
            res[r5 * nrhs + c5] = acc / aug[r5 * stride + r5]
            c5 = c5 + 1
        r5 = r5 - 1
    if rhs_is_vec:
        return ndarray(res, [n], FLOAT64)
    return ndarray(res, [n, nrhs], FLOAT64)


def inv(a: ndarray) -> ndarray:
    x: ndarray = a
    if x.ndim != 2 or x.shape[0] != x.shape[1]:
        raise ValueError("a must be square")
    return solve(x, _cr.eye(x.shape[0]))


def det(a: ndarray) -> float:
    x: ndarray = a
    if x.ndim != 2 or x.shape[0] != x.shape[1]:
        raise ValueError("a must be square")
    n: int = x.shape[0]
    m: list[float] = []
    i: int = 0
    while i < n * n:
        m.append(x.data[i])
        i = i + 1
    sign: float = 1.0
    k: int = 0
    while k < n:
        piv: int = k
        best: float = abs(m[k * n + k])
        r: int = k + 1
        while r < n:
            v: float = abs(m[r * n + k])
            if v > best:
                best = v
                piv = r
            r = r + 1
        if best == 0.0:
            return 0.0
        if piv != k:
            c: int = 0
            while c < n:
                t: float = m[k * n + c]
                m[k * n + c] = m[piv * n + c]
                m[piv * n + c] = t
                c = c + 1
            sign = -sign
        diag: float = m[k * n + k]
        r2: int = k + 1
        while r2 < n:
            factor: float = m[r2 * n + k] / diag
            c2: int = k
            while c2 < n:
                m[r2 * n + c2] = m[r2 * n + c2] - factor * m[k * n + c2]
                c2 = c2 + 1
            r2 = r2 + 1
        k = k + 1
    prod: float = sign
    i2: int = 0
    while i2 < n:
        prod = prod * m[i2 * n + i2]
        i2 = i2 + 1
    return prod


def qr(a, mode: str = "reduced") -> tuple:
    """修正 Gram-Schmidt QR 分解，返回 (Q, R)。"""
    x = to_ndarray(a)
    if x.ndim != 2:
        raise ValueError("qr requires a 2-D array")
    m = x.shape[0]
    n = x.shape[1]
    if m < n:
        raise ValueError("qr requires m >= n")
    qflat: list[float] = []
    i = 0
    while i < m * n:
        qflat.append(0.0)
        i += 1
    rdata: list[float] = []
    i = 0
    while i < n * n:
        rdata.append(0.0)
        i += 1
    j = 0
    while j < n:
        v: list[float] = []
        i = 0
        while i < m:
            v.append(x.data[i * n + j])
            i += 1
        k = 0
        while k < j:
            dotv = 0.0
            i = 0
            while i < m:
                dotv += qflat[i * n + k] * v[i]
                i += 1
            rdata[k * n + j] = dotv
            i = 0
            while i < m:
                v[i] = v[i] - dotv * qflat[i * n + k]
                i += 1
            k += 1
        nrm = 0.0
        i = 0
        while i < m:
            nrm += v[i] * v[i]
            i += 1
        nrm = math.sqrt(nrm)
        rdata[j * n + j] = nrm
        if nrm != 0.0:
            i = 0
            while i < m:
                qflat[i * n + j] = v[i] / nrm
                i += 1
        else:
            i = 0
            while i < m:
                qflat[i * n + j] = 0.0
                i += 1
        j += 1
    q = ndarray(qflat, [m, n], FLOAT64)
    r = ndarray(rdata, [n, n], FLOAT64)
    return (q, r)


def cholesky(a, upper: bool = False) -> ndarray:
    x = to_ndarray(a)
    if x.ndim != 2 or x.shape[0] != x.shape[1]:
        raise ValueError("cholesky requires a square matrix")
    n = x.shape[0]
    L: list[float] = []
    i = 0
    while i < n * n:
        L.append(0.0)
        i += 1
    i = 0
    while i < n:
        j = 0
        while j <= i:
            s = x.data[i * n + j]
            k = 0
            while k < j:
                s -= L[i * n + k] * L[j * n + k]
                k += 1
            if i == j:
                if s <= 0.0:
                    raise ValueError("matrix is not positive definite")
                L[i * n + j] = math.sqrt(s)
            else:
                L[i * n + j] = s / L[j * n + j]
            j += 1
        i += 1
    if not upper:
        return ndarray(L, [n, n], FLOAT64)
    U: list[float] = []
    i = 0
    while i < n * n:
        U.append(0.0)
        i += 1
    i = 0
    while i < n:
        j = 0
        while j < n:
            U[i * n + j] = L[j * n + i]
            j += 1
        i += 1
    return ndarray(U, [n, n], FLOAT64)


def lstsq(a, b, rcond=None) -> tuple:
    """最小二乘（正规方程），返回 (x, residuals, rank, singular_values)。"""
    x = to_ndarray(a)
    y = to_ndarray(b)
    if x.ndim != 2:
        raise ValueError("lstsq requires 2-D a")
    m = x.shape[0]
    n = x.shape[1]
    # A^T A 与 A^T b
    ata: list[float] = []
    i = 0
    while i < n * n:
        ata.append(0.0)
        i += 1
    i = 0
    while i < n:
        j = 0
        while j < n:
            s = 0.0
            r = 0
            while r < m:
                s += x.data[r * n + i] * x.data[r * n + j]
                r += 1
            ata[i * n + j] = s
            j += 1
        i += 1
    if y.ndim == 1:
        atb: list[float] = []
        i = 0
        while i < n:
            s = 0.0
            r = 0
            while r < m:
                s += x.data[r * n + i] * y.data[r]
                r += 1
            atb.append(s)
            i += 1
        sol = solve(ndarray(ata, [n, n], FLOAT64), ndarray(atb, [n], FLOAT64))
        resid = 0.0
        r = 0
        while r < m:
            pred = 0.0
            j = 0
            while j < n:
                pred += x.data[r * n + j] * sol.data[j]
                j += 1
            d = y.data[r] - pred
            resid += d * d
            r += 1
        return (sol, ndarray([resid], [1], FLOAT64), n, ndarray([], [0], FLOAT64))
    p = y.shape[1]
    atb2: list[float] = []
    i = 0
    while i < n * p:
        atb2.append(0.0)
        i += 1
    i = 0
    while i < n:
        c = 0
        while c < p:
            s = 0.0
            r = 0
            while r < m:
                s += x.data[r * n + i] * y.data[r * p + c]
                r += 1
            atb2[i * p + c] = s
            c += 1
        i += 1
    sol2 = solve(ndarray(ata, [n, n], FLOAT64), ndarray(atb2, [n, p], FLOAT64))
    res: list[float] = []
    c2 = 0
    while c2 < p:
        rr = 0.0
        r = 0
        while r < m:
            pred = 0.0
            j = 0
            while j < n:
                pred += x.data[r * n + j] * sol2.data[j * p + c2]
                j += 1
            d = y.data[r * p + c2] - pred
            rr += d * d
            r += 1
        res.append(rr)
        c2 += 1
    return (sol2, ndarray(res, [p], FLOAT64), n, ndarray([], [0], FLOAT64))


def pinv(a, rcond=None) -> ndarray:
    x = to_ndarray(a)
    if x.ndim != 2:
        raise ValueError("pinv requires a 2-D array")
    m = x.shape[0]
    n = x.shape[1]
    # A (m x n) 的全秩伪逆：m <= n 用 A^T (A A^T)^-1；否则用 (A^T A)^-1 A^T
    tdata: list[float] = []
    i = 0
    while i < n * m:
        tdata.append(0.0)
        i += 1
    i = 0
    while i < m:
        j = 0
        while j < n:
            tdata[j * m + i] = x.data[i * n + j]
            j += 1
        i += 1
    xt = ndarray(tdata, [n, m], FLOAT64)
    out: list[float] = []
    if m <= n:
        aat: list[float] = []
        i = 0
        while i < m * m:
            aat.append(0.0)
            i += 1
        i = 0
        while i < m:
            j = 0
            while j < m:
                s = 0.0
                r = 0
                while r < n:
                    s += x.data[i * n + r] * x.data[j * n + r]
                    r += 1
                aat[i * m + j] = s
                j += 1
            i += 1
        inv_aat = inv(ndarray(aat, [m, m], FLOAT64))
        i = 0
        while i < n:
            j = 0
            while j < m:
                s = 0.0
                r = 0
                while r < m:
                    s += xt.data[i * m + r] * inv_aat.data[r * m + j]
                    r += 1
                out.append(s)
                j += 1
            i += 1
        return ndarray(out, [n, m], FLOAT64)
    ata: list[float] = []
    i = 0
    while i < n * n:
        ata.append(0.0)
        i += 1
    i = 0
    while i < n:
        j = 0
        while j < n:
            s = 0.0
            r = 0
            while r < m:
                s += xt.data[i * m + r] * x.data[r * n + j]
                r += 1
            ata[i * n + j] = s
            j += 1
        i += 1
    inv_ata = inv(ndarray(ata, [n, n], FLOAT64))
    i = 0
    while i < n:
        j = 0
        while j < m:
            s = 0.0
            r = 0
            while r < n:
                s += inv_ata.data[i * n + r] * xt.data[r * m + j]
                r += 1
            out.append(s)
            j += 1
        i += 1
    return ndarray(out, [n, m], FLOAT64)


def slogdet(a) -> tuple:
    d = det(a)
    sgn: float = 0.0
    lg: float = float("-inf")
    if d > 0.0:
        sgn = 1.0
        lg = math.log(abs(d))
    elif d < 0.0:
        sgn = -1.0
        lg = math.log(abs(d))
    return (ndarray([sgn], [], FLOAT64), ndarray([lg], [], FLOAT64))


def vdot(a, b) -> ndarray:
    x = to_ndarray(a).flatten()
    y = to_ndarray(b).flatten()
    if x.size != y.size:
        raise ValueError("vdot vectors must have same size")
    acc = 0.0
    i = 0
    while i < x.size:
        acc += x.data[i] * y.data[i]
        i += 1
    rd = _dt.promote_dtypes(x.dtype, y.dtype)
    return ndarray([_dt.cast_value(acc, rd)], [], rd)


def matrix_transpose(x) -> ndarray:
    a = to_ndarray(x)
    if a.ndim < 2:
        raise ValueError("matrix_transpose requires at least 2 dimensions")
    return _sh.swapaxes(a, a.ndim - 2, a.ndim - 1)


def diagonal(a, offset: int = 0, axis1: int = 0, axis2: int = 1) -> ndarray:
    return _she.diagonal(a, offset, axis1, axis2)


def matrix_rank(M, tol=None, hermitian: bool = False) -> ndarray:
    x = to_ndarray(M)
    if x.ndim == 1:
        if tol is None:
            tol = 1e-10
        if x.size > 0:
            mx = 0.0
            i = 0
            while i < x.size:
                if abs(x.data[i]) > mx:
                    mx = abs(x.data[i])
                i += 1
            if mx <= tol:
                return ndarray([0.0], [], INT64)
            return ndarray([1.0], [], INT64)
        return ndarray([0.0], [], INT64)
    if x.ndim != 2:
        raise ValueError("matrix_rank requires 1-D or 2-D array")
    m = x.shape[0]
    n = x.shape[1]
    A: list[float] = []
    i = 0
    while i < m * n:
        A.append(x.data[i])
        i += 1
    maxv = 0.0
    i = 0
    while i < m * n:
        if abs(A[i]) > maxv:
            maxv = abs(A[i])
        i += 1
    if tol is None:
        eps = 2.220446049250313e-16
        big = m if m > n else n
        tol = maxv * float(big) * eps
    rank = 0
    row = 0
    col = 0
    while row < m and col < n:
        piv = row
        best = abs(A[row * n + col])
        i = row + 1
        while i < m:
            v = abs(A[i * n + col])
            if v > best:
                best = v
                piv = i
            i += 1
        if best <= tol:
            col += 1
            continue
        if piv != row:
            j = 0
            while j < n:
                t = A[row * n + j]
                A[row * n + j] = A[piv * n + j]
                A[piv * n + j] = t
                j += 1
        diag = A[row * n + col]
        i = row + 1
        while i < m:
            factor = A[i * n + col] / diag
            j = col
            while j < n:
                A[i * n + j] = A[i * n + j] - factor * A[row * n + j]
                j += 1
            i += 1
        rank += 1
        row += 1
        col += 1
    return ndarray([float(rank)], [], INT64)


def multi_dot(arrays) -> ndarray:
    n = len(arrays)
    if n < 2:
        raise ValueError("multi_dot needs at least two arrays")
    cur = to_ndarray(arrays[0])
    i = 1
    while i < n:
        cur = matmul(cur, arrays[i])
        i += 1
    return cur


def eigh(a, UPLO: str = "L") -> tuple:
    x = to_ndarray(a)
    if x.ndim != 2 or x.shape[0] != x.shape[1]:
        raise ValueError("eigh requires a square 2-D array")
    n = x.shape[0]
    # 对称化
    A: list[float] = []
    i = 0
    while i < n * n:
        A.append(0.0)
        i += 1
    i = 0
    while i < n:
        j = 0
        while j < n:
            A[i * n + j] = 0.5 * (x.data[i * n + j] + x.data[j * n + i])
            j += 1
        i += 1
    V: list[float] = []
    i = 0
    while i < n * n:
        V.append(0.0)
        i += 1
    i = 0
    while i < n:
        V[i * n + i] = 1.0
        i += 1
    # Jacobi 旋转
    it = 0
    while it < 100:
        # 找最大非对角元
        p = 0
        q = 1
        mx = 0.0
        i = 0
        while i < n:
            j = i + 1
            while j < n:
                v = abs(A[i * n + j])
                if v > mx:
                    mx = v
                    p = i
                    q = j
                j += 1
            i += 1
        if mx < 1e-14 or n < 2:
            break
        app = A[p * n + p]
        aqq = A[q * n + q]
        apq = A[p * n + q]
        theta = 0.5 * math.atan2(2.0 * apq, aqq - app)
        c = math.cos(theta)
        s = math.sin(theta)
        i = 0
        while i < n:
            aip = A[i * n + p]
            aiq = A[i * n + q]
            A[i * n + p] = c * aip - s * aiq
            A[i * n + q] = s * aip + c * aiq
            i += 1
        j = 0
        while j < n:
            apj = A[p * n + j]
            aqj = A[q * n + j]
            A[p * n + j] = c * apj - s * aqj
            A[q * n + j] = s * apj + c * aqj
            j += 1
        i = 0
        while i < n:
            vip = V[i * n + p]
            viq = V[i * n + q]
            V[i * n + p] = c * vip - s * viq
            V[i * n + q] = s * vip + c * viq
            i += 1
        it += 1
    # 排序特征值升序并同步特征向量列
    order: list[int] = []
    i = 0
    while i < n:
        order.append(i)
        i += 1
    i = 1
    while i < n:
        cur = order[i]
        j = i - 1
        while j >= 0 and A[order[j] * n + order[j]] > A[cur * n + cur]:
            order[j + 1] = order[j]
            j -= 1
        order[j + 1] = cur
        i += 1
    w: list[float] = []
    vdata: list[float] = []
    i = 0
    while i < n * n:
        vdata.append(0.0)
        i += 1
    i = 0
    while i < n:
        w.append(A[order[i] * n + order[i]])
        i += 1
    i = 0
    while i < n:
        j = 0
        while j < n:
            vdata[i * n + j] = V[i * n + order[j]]
            j += 1
        i += 1
    return (ndarray(w, [n], FLOAT64), ndarray(vdata, [n, n], FLOAT64))


def eigvalsh(a, UPLO: str = "L") -> ndarray:
    res = eigh(a, UPLO)
    return res[0]


def cond(x, p=None) -> float:
    a = to_ndarray(x)
    if a.ndim == 2 and a.shape[0] == a.shape[1]:
        if p is None or p == 2:
            # sqrt(max eig / min eig) of A^T A
            ata = matmul(matrix_transpose(a), a)
            w = eigvalsh(ata)
            n = w.size
            mn = w.data[0]
            mxv = w.data[n - 1]
            if mn <= 0.0:
                return float("inf")
            return math.sqrt(mxv / mn)
        inva = inv(a)
        return norm(a, p) * norm(inva, p)
    if a.ndim == 2:
        ata = matmul(matrix_transpose(a), a)
        w = eigvalsh(ata)
        n = w.size
        mn = w.data[0]
        mxv = w.data[n - 1]
        if mn <= 0.0:
            return float("inf")
        return math.sqrt(mxv / mn)
    # 1-D
    mx = 0.0
    i = 0
    while i < a.size:
        if abs(a.data[i]) > mx:
            mx = abs(a.data[i])
        i += 1
    if mx == 0.0:
        return 0.0
    return float("inf")


def vecdot(x1, x2, axis=-1) -> ndarray:
    a = to_ndarray(x1)
    b = to_ndarray(x2)
    sh = _dt.broadcast_shapes(a.shape, b.shape)
    ad = _dt.broadcast_data(a.data, a.shape, sh)
    bd = _dt.broadcast_data(b.data, b.shape, sh)
    if len(sh) == 0:
        rd = _dt.promote_dtypes(a.dtype, b.dtype)
        return ndarray([_dt.cast_value(ad[0] * bd[0], rd)], [], rd)
    ax = _dt.normalize_axis(axis, len(sh))
    out_shape: list[int] = []
    i = 0
    while i < len(sh):
        if i != ax:
            out_shape.append(sh[i])
        i += 1
    # 逐输出位置求内积
    strides = _dt.strides_of(sh, 1)
    outer_total = _dt.prod(out_shape)
    dim = sh[ax]
    rd = _dt.promote_dtypes(a.dtype, b.dtype)
    out: list[float] = []
    k = 0
    while k < outer_total:
        rem = k
        off = 0
        j = len(out_shape) - 1
        # 输出坐标映射到输入偏移（跳过 ax 轴）
        axes_idx: list[int] = []
        i = 0
        while i < len(sh):
            if i != ax:
                axes_idx.append(i)
            i += 1
        j = len(out_shape) - 1
        while j >= 0:
            c = 0
            if out_shape[j] != 0:
                c = rem % out_shape[j]
                rem = rem // out_shape[j]
            off += c * strides[axes_idx[j]]
            j -= 1
        acc = 0.0
        t = 0
        while t < dim:
            pos = off + t * strides[ax]
            acc += ad[pos] * bd[pos]
            t += 1
        out.append(_dt.cast_value(acc, rd))
        k += 1
    return ndarray(out, out_shape, rd)


def tensordot(a, b, axes=2) -> ndarray:
    x = to_ndarray(a)
    y = to_ndarray(b)
    if isinstance(axes, int):
        k = int(axes)
        if k < 0 or k > x.ndim or k > y.ndim:
            raise ValueError("axes exceeds number of dimensions")
        if k == 0:
            # 外积
            sh: list[int] = []
            i = 0
            while i < x.ndim:
                sh.append(x.shape[i])
                i += 1
            i = 0
            while i < y.ndim:
                sh.append(y.shape[i])
                i += 1
            out: list[float] = []
            i = 0
            while i < x.size:
                j = 0
                while j < y.size:
                    out.append(x.data[i] * y.data[j])
                    j += 1
                i += 1
            return ndarray(out, sh, _dt.promote_dtypes(x.dtype, y.dtype))
        sa = 1
        i = 0
        while i < x.ndim - k:
            sa *= x.shape[i]
            i += 1
        sk = 1
        i = x.ndim - k
        while i < x.ndim:
            sk *= x.shape[i]
            i += 1
        sk2 = 1
        i = 0
        while i < k:
            sk2 *= y.shape[i]
            i += 1
        if sk != sk2:
            raise ValueError("shape-mismatch for sum")
        sb = 1
        i = k
        while i < y.ndim:
            sb *= y.shape[i]
            i += 1
        out_sh: list[int] = []
        i = 0
        while i < x.ndim - k:
            out_sh.append(x.shape[i])
            i += 1
        i = k
        while i < y.ndim:
            out_sh.append(y.shape[i])
            i += 1
        rd = _dt.promote_dtypes(x.dtype, y.dtype)
        res: list[float] = []
        r = 0
        while r < sa:
            c = 0
            while c < sb:
                acc = 0.0
                t = 0
                while t < sk:
                    acc += x.data[r * sk + t] * y.data[t * sb + c]
                    t += 1
                res.append(_dt.cast_value(acc, rd))
                c += 1
            r += 1
        return ndarray(res, out_sh, rd)
    # axes 为两个轴的序列（支持单个轴对）
    ax = _dt.shape_tuple(axes)
    if len(ax) == 2 and not isinstance(axes, list):
        a1 = _dt.normalize_axis(ax[0], x.ndim)
        a2 = _dt.normalize_axis(ax[1], y.ndim)
        order: list[int] = []
        i = 0
        while i < x.ndim:
            if i != a1:
                order.append(i)
            i += 1
        order.append(a1)
        xt = _sh.transpose(x, order)
        order2: list[int] = [a2]
        i = 0
        while i < y.ndim:
            if i != a2:
                order2.append(i)
            i += 1
        yt = _sh.transpose(y, order2)
        return tensordot(xt, yt, 1)
    raise ValueError("tensordot axes form not supported")


def matrix_power(a, n: int) -> ndarray:
    x = to_ndarray(a)
    if x.ndim != 2 or x.shape[0] != x.shape[1]:
        raise ValueError("matrix_power requires a square 2-D array")
    k = int(n)
    if k == 0:
        return _cr.eye(x.shape[0], dtype=x.dtype)
    if k < 0:
        x = inv(x)
        k = -k
    res = _cr.eye(x.shape[0], dtype=x.dtype)
    base = x
    while k > 0:
        if k % 2 == 1:
            res = matmul(res, base)
        k = k // 2
        if k > 0:
            base = matmul(base, base)
    return res


def matvec(x1, x2) -> ndarray:
    a = to_ndarray(x1)
    b = to_ndarray(x2)
    if a.ndim < 2 or b.ndim != 1:
        raise ValueError("matvec requires a matrix and a 1-D vector")
    return matmul(a, b)


def vecmat(x1, x2) -> ndarray:
    a = to_ndarray(x1)
    b = to_ndarray(x2)
    if a.ndim != 1 or b.ndim < 2:
        raise ValueError("vecmat requires a 1-D vector and a matrix")
    return matmul(a, b)
