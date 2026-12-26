"""排序、检索与集合操作（纯 PyAdamas，稳定归并排序）。"""

import _dtypes as _dt
from _ndarray import ndarray, to_ndarray, _reduce_impl
from _dtypes import dtype as _DType

FLOAT64 = _dt.dtype("float64")
FLOAT32 = _dt.dtype("float32")
INT64 = _dt.dtype("int64")
INT32 = _dt.dtype("int32")
BOOL = _dt.dtype("bool")




def _empty_floats() -> list[float]:
    out: list[float] = []
    return out


def _merge(vals: list[float], idx: list[int], lo: int, mid: int, hi: int,
           tmp: list[float], tidx: list[int]) -> None:
    i = lo
    j = mid
    k = lo
    while i < mid and j < hi:
        if vals[idx[i]] <= vals[idx[j]]:
            tidx[k] = idx[i]
            i += 1
        else:
            tidx[k] = idx[j]
            j += 1
        k += 1
    while i < mid:
        tidx[k] = idx[i]
        i += 1
        k += 1
    while j < hi:
        tidx[k] = idx[j]
        j += 1
        k += 1
    i = lo
    while i < hi:
        idx[i] = tidx[i]
        i += 1


def _msort_idx(vals: list[float], idx: list[int], lo: int, hi: int,
               tidx: list[int]) -> None:
    if hi - lo <= 1:
        return
    mid = lo + (hi - lo) // 2
    _msort_idx(vals, idx, lo, mid, tidx)
    _msort_idx(vals, idx, mid, hi, tidx)
    _merge(vals, idx, lo, mid, hi, vals, tidx)


def _argsort_flat(vals: list[float]) -> list[int]:
    n = len(vals)
    idx: list[int] = []
    tidx: list[int] = []
    i = 0
    while i < n:
        idx.append(i)
        tidx.append(i)
        i += 1
    _msort_idx(vals, idx, 0, n, tidx)
    return idx


def _sort_flat(vals: list[float]) -> list[float]:
    idx = _argsort_flat(vals)
    out: list[float] = []
    i = 0
    while i < len(idx):
        out.append(vals[idx[i]])
        i += 1
    return out


def _line_offsets(shape: list[int], axis: int) -> tuple[int, int, int, int]:
    """返回 (outer, axis_len, inner, total)；沿 axis 取线时基址 = o*axis_len*inner + q。"""
    outer = 1
    i = 0
    while i < axis:
        outer *= shape[i]
        i += 1
    inner = 1
    i = axis + 1
    while i < len(shape):
        inner *= shape[i]
        i += 1
    return (outer, shape[axis], inner, _dt.prod(shape))


def _sort_axis(a: ndarray, axis: int) -> tuple[ndarray, ndarray]:
    outer, dim, inner, total = _line_offsets(a.shape, axis)
    sdata: list[float] = []
    sdata.extend(a.data)
    idata: list[float] = []
    i = 0
    while i < total:
        idata.append(0.0)
        i += 1
    o = 0
    while o < outer:
        q = 0
        while q < inner:
            vals: list[float] = []
            k = 0
            while k < dim:
                vals.append(a.data[(o * dim + k) * inner + q])
                k += 1
            idx = _argsort_flat(vals)
            k = 0
            while k < dim:
                pos = (o * dim + k) * inner + q
                sdata[pos] = vals[idx[k]]
                idata[pos] = float(idx[k])
                k += 1
            q += 1
        o += 1
    return (ndarray(sdata, a.shape, a.dtype), ndarray(idata, a.shape, INT64))


def argsort(a, axis: object = "last", kind=None, order=None) -> ndarray:
    x = to_ndarray(a)
    if isinstance(axis, str):
        ax0 = x.ndim - 1
        r0 = _sort_axis(x, ax0)
        return r0[1]
    if axis is None:
        flat = x.flatten()
        idx = _argsort_flat(flat.data)
        out: list[float] = []
        i = 0
        while i < len(idx):
            out.append(float(idx[i]))
            i += 1
        return ndarray(out, [len(out)], INT64)
    ax = _dt.normalize_axis(axis, x.ndim)
    r = _sort_axis(x, ax)
    return r[1]


def sort(a, axis: object = "last", kind=None, order=None) -> ndarray:
    x = to_ndarray(a)
    if isinstance(axis, str):
        ax0 = x.ndim - 1
        r0 = _sort_axis(x, ax0)
        return r0[0]
    if axis is None:
        flat = x.flatten()
        out = _sort_flat(flat.data)
        return ndarray(out, [len(out)], x.dtype)
    ax = _dt.normalize_axis(axis, x.ndim)
    r = _sort_axis(x, ax)
    return r[0]


def searchsorted(a, v, side: str = "left", sorter=None) -> ndarray:
    x = to_ndarray(a)
    if x.ndim != 1:
        raise ValueError("searchsorted requires a 1-D array")
    if sorter is not None:
        raise ValueError("sorter not supported")
    vals = x.data
    n = len(vals)
    q = to_ndarray(v)
    left = side == "left"
    out: list[float] = []
    i = 0
    while i < q.size:
        target = q.data[i]
        lo = 0
        hi = n
        while lo < hi:
            mid = lo + (hi - lo) // 2
            if left:
                if vals[mid] < target:
                    lo = mid + 1
                else:
                    hi = mid
            else:
                if vals[mid] <= target:
                    lo = mid + 1
                else:
                    hi = mid
        out.append(float(lo))
        i += 1
    return ndarray(out, q.shape, INT64)


def unique(a, return_index: bool = False, return_inverse: bool = False,
           return_counts: bool = False, axis=None, equal_nan: bool = True) -> ndarray:
    if return_index or return_inverse or return_counts:
        raise ValueError("unique extra returns not supported by pya numpy")
    x = to_ndarray(a).flatten()
    idx = _argsort_flat(x.data)
    uniq: list[float] = []
    n = len(idx)
    i = 0
    while i < n:
        if i == 0 or x.data[idx[i]] != x.data[idx[i - 1]]:
            uniq.append(x.data[idx[i]])
        i += 1
    return ndarray(uniq, [len(uniq)], x.dtype)


def nonzero(a) -> tuple:
    x = to_ndarray(a)
    n = x.ndim
    coords: list[list[float]] = []
    i = 0
    while i < n:
        coords.append(_empty_floats())
        i += 1
    k = 0
    while k < x.size:
        if x.data[k] != 0.0:
            rem = k
            j = n - 1
            while j >= 0:
                coord = rem % x.shape[j]
                rem = rem // x.shape[j]
                coords[j].append(float(coord))
                j -= 1
        k += 1
    res: list = []
    i = 0
    while i < n:
        res.append(ndarray(coords[i], [len(coords[i])], INT64))
        i += 1
    return tuple(res)


def argwhere(a) -> ndarray:
    nz = nonzero(to_ndarray(a))
    x = to_ndarray(a)
    n = x.ndim
    cnt = 0
    if n > 0:
        cnt = len(nz[0].data)
    out: list[float] = []
    i = 0
    while i < cnt:
        j = 0
        while j < n:
            out.append(nz[j].data[i])
            j += 1
        i += 1
    return ndarray(out, [cnt, n], INT64)


def flatnonzero(a) -> ndarray:
    x = to_ndarray(a).flatten()
    out: list[float] = []
    i = 0
    while i < x.size:
        if x.data[i] != 0.0:
            out.append(float(i))
        i += 1
    return ndarray(out, [len(out)], INT64)


def _validate_kth(kth, dim: int) -> None:
    if isinstance(kth, int):
        k = int(kth)
        if k < 0:
            k += dim
        if k < 0 or k >= dim:
            raise ValueError("kth out of bounds")
        return
    ks = to_ndarray(kth)
    i = 0
    while i < ks.size:
        k2 = int(ks.data[i])
        if k2 < 0:
            k2 += dim
        if k2 < 0 or k2 >= dim:
            raise ValueError("kth out of bounds")
        i += 1


def partition(a, kth, axis: object = "last", kind=None, order=None) -> ndarray:
    x = to_ndarray(a)
    ax = x.ndim - 1 if isinstance(axis, str) else _dt.normalize_axis(axis, x.ndim)
    _validate_kth(kth, x.shape[ax])
    return sort(x, ax)


def argpartition(a, kth, axis: object = "last", kind=None, order=None) -> ndarray:
    x = to_ndarray(a)
    ax = x.ndim - 1 if isinstance(axis, str) else _dt.normalize_axis(axis, x.ndim)
    _validate_kth(kth, x.shape[ax])
    return argsort(x, ax)


def lexsort(keys, axis=-1) -> ndarray:
    n = len(keys)
    if n == 0:
        raise ValueError("need sequence of keys with len > 0")
    arrs: list[ndarray] = []
    i = 0
    while i < n:
        arrs.append(to_ndarray(keys[i]).flatten())
        i += 1
    size = arrs[0].size
    idx: list[int] = []
    i = 0
    while i < size:
        idx.append(i)
        i += 1
    # 稳定插入排序：主键是最后一个
    i = 1
    while i < size:
        cur = idx[i]
        j = i - 1
        while j >= 0:
            a = idx[j]
            less = False
            k = n - 1
            while k >= 0:
                va = arrs[k].data[cur]
                vb = arrs[k].data[a]
                if va < vb:
                    less = True
                    break
                if va > vb:
                    less = False
                    break
                k -= 1
            if less:
                idx[j + 1] = a
                j -= 1
            else:
                break
        idx[j + 1] = cur
        i += 1
    out: list[float] = []
    i = 0
    while i < size:
        out.append(float(idx[i]))
        i += 1
    return ndarray(out, [size], INT64)


def isin(element, test_elements, assume_unique: bool = False, invert: bool = False) -> ndarray:
    x = to_ndarray(element)
    t = to_ndarray(test_elements)
    out: list[float] = []
    i = 0
    while i < x.size:
        found = False
        j = 0
        while j < t.size:
            if t.data[j] == x.data[i]:
                found = True
                break
            j += 1
        if invert:
            found = not found
        if found:
            out.append(1.0)
        else:
            out.append(0.0)
        i += 1
    return ndarray(out, x.shape, BOOL)


def _contains(vals: list[float], v: float) -> bool:
    i = 0
    while i < len(vals):
        if vals[i] == v:
            return True
        i += 1
    return False


def intersect1d(ar1, ar2, assume_unique: bool = False, return_indices: bool = False) -> ndarray:
    if return_indices:
        raise ValueError("return_indices not supported")
    a = unique(to_ndarray(ar1))
    b = unique(to_ndarray(ar2))
    out: list[float] = []
    i = 0
    while i < b.size:
        if _contains(a.data, b.data[i]):
            out.append(b.data[i])
        i += 1
    return ndarray(out, [len(out)], _dt.promote_dtypes(a.dtype, b.dtype))


def union1d(ar1, ar2) -> ndarray:
    a = to_ndarray(ar1).flatten()
    b = to_ndarray(ar2).flatten()
    data: list[float] = []
    i = 0
    while i < a.size:
        data.append(a.data[i])
        i += 1
    i = 0
    while i < b.size:
        data.append(b.data[i])
        i += 1
    rd = _dt.promote_dtypes(a.dtype, b.dtype)
    return unique(ndarray(data, [len(data)], rd))


def setdiff1d(ar1, ar2, assume_unique: bool = False) -> ndarray:
    a = unique(to_ndarray(ar1))
    b = to_ndarray(ar2)
    out: list[float] = []
    i = 0
    while i < a.size:
        if not _contains(b.data, a.data[i]):
            out.append(a.data[i])
        i += 1
    return ndarray(out, [len(out)], a.dtype)


def setxor1d(ar1, ar2, assume_unique: bool = False) -> ndarray:
    a = unique(to_ndarray(ar1))
    b = unique(to_ndarray(ar2))
    data: list[float] = []
    i = 0
    while i < a.size:
        if not _contains(b.data, a.data[i]):
            data.append(a.data[i])
        i += 1
    i = 0
    while i < b.size:
        if not _contains(a.data, b.data[i]):
            data.append(b.data[i])
        i += 1
    rd = _dt.promote_dtypes(a.dtype, b.dtype)
    return unique(ndarray(data, [len(data)], rd))


def count_nonzero(a, axis=None, keepdims: bool = False) -> ndarray:
    x = to_ndarray(a)
    data: list[float] = []
    i = 0
    while i < x.size:
        if x.data[i] != 0.0:
            data.append(1.0)
        else:
            data.append(0.0)
        i += 1
    bo = ndarray(data, x.shape, BOOL)
    return _reduce_impl(bo, 0, axis, keepdims, INT64)
