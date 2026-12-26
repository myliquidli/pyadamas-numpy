"""形状扩展：atleast_*/stack 变体/broadcast/split/append/insert/delete/meshgrid/三角矩阵。"""

import _dtypes as _dt
from _dtypes import dtype as _DType
from _ndarray import ndarray, to_ndarray
from _shape import reshape, concatenate, take, swapaxes, vstack, transpose

INT64 = _dt.dtype("int64")
FLOAT64 = _dt.dtype("float64")


def atleast_1d(a) -> ndarray:
    x = to_ndarray(a)
    if x.ndim >= 1:
        return x.copy()
    return reshape(x, [1])


def atleast_2d(a) -> ndarray:
    x = to_ndarray(a)
    if x.ndim >= 2:
        return x.copy()
    if x.ndim == 1:
        return reshape(x, [1, x.shape[0]])
    return reshape(x, [1, 1])


def atleast_3d(a) -> ndarray:
    x = to_ndarray(a)
    if x.ndim >= 3:
        return x.copy()
    if x.ndim == 2:
        return reshape(x, [x.shape[0], x.shape[1], 1])
    if x.ndim == 1:
        return reshape(x, [1, x.shape[0], 1])
    return reshape(x, [1, 1, 1])


def column_stack(tup) -> ndarray:
    xs: list[ndarray] = []
    i = 0
    while i < len(tup):
        x = to_ndarray(tup[i])
        if x.ndim <= 1:
            x = reshape(x, [x.size, 1])
        xs.append(x)
        i += 1
    return concatenate(xs, 1)


def row_stack(tup) -> ndarray:
    return vstack(tup)


def dstack(tup) -> ndarray:
    xs: list[ndarray] = []
    i = 0
    while i < len(tup):
        x = to_ndarray(tup[i])
        if x.ndim <= 2:
            x = atleast_3d(x)
        xs.append(x)
        i += 1
    return concatenate(xs, 2)


def broadcast_shapes(*shapes) -> tuple:
    res: list[int] = []
    n = 0
    i = 0
    while i < len(shapes):
        s = _dt.shape_tuple(shapes[i])
        if len(s) > n:
            n = len(s)
        i += 1
    i = 0
    while i < len(shapes):
        s2 = _dt.shape_tuple(shapes[i])
        pad: list[int] = []
        j = 0
        while j < n - len(s2):
            pad.append(1)
            j += 1
        j = 0
        while j < len(s2):
            pad.append(s2[j])
            j += 1
        res = pad
        i += 1
        break
    i = 1
    while i < len(shapes):
        s3 = _dt.shape_tuple(shapes[i])
        pad2: list[int] = []
        j = 0
        while j < n - len(s3):
            pad2.append(1)
            j += 1
        j = 0
        while j < len(s3):
            pad2.append(s3[j])
            j += 1
        res = _dt.broadcast_shapes(res, pad2)
        i += 1
    out: list = []
    i = 0
    while i < len(res):
        out.append(res[i])
        i += 1
    return tuple(out)


def broadcast_to(array, shape) -> ndarray:
    x = to_ndarray(array)
    sh = _dt.shape_tuple(shape)
    if len(sh) < x.ndim:
        raise ValueError("cannot broadcast to fewer dimensions")
    if len(sh) > x.ndim:
        shape2 = _dt.broadcast_shapes(x.shape, sh)
    else:
        shape2 = sh
    if shape2 != sh:
        raise ValueError("operands could not be broadcast together with remapped shapes")
    return ndarray(_dt.broadcast_data(x.data, x.shape, sh), sh, x.dtype)


def _split_points(n: int, indices_or_sections, axis: int) -> list[int]:
    pts: list[int] = []
    if isinstance(indices_or_sections, int):
        k = int(indices_or_sections)
        if k <= 0:
            raise ValueError("number of sections must be larger than 0")
        base = n // k
        extra = n % k
        acc = 0
        i = 0
        while i < k - 1:
            step = base + (1 if i < extra else 0)
            acc += step
            pts.append(acc)
            i += 1
    else:
        src = _dt.shape_tuple(indices_or_sections)
        i = 0
        while i < len(src):
            pts.append(int(src[i]))
            i += 1
    return pts


def _split_at(a, indices_or_sections, axis: int) -> list:
    x = to_ndarray(a)
    ax = _dt.normalize_axis(axis, x.ndim)
    dim = x.shape[ax]
    pts = _split_points(dim, indices_or_sections, ax)
    bounds: list[int] = [0]
    i = 0
    while i < len(pts):
        p = pts[i]
        if p < 0:
            p = dim + p
        if p < 0:
            p = 0
        if p > dim:
            p = dim
        bounds.append(p)
        i += 1
    bounds.append(dim)
    # 依次用切片按轴切块（用 take 按索引区间构造）
    out: list = []
    bi = 0
    while bi < len(bounds) - 1:
        lo = bounds[bi]
        hi = bounds[bi + 1]
        if hi < lo:
            hi = lo
        idx_l: list[float] = []
        k = lo
        while k < hi:
            idx_l.append(float(k))
            k += 1
        idx = ndarray(idx_l, [len(idx_l)], INT64)
        out.append(take(x, idx, ax))
        bi += 1
    return out


def array_split(ary, indices_or_sections, axis: int = 0) -> list:
    return _split_at(ary, indices_or_sections, axis)


def split(ary, indices_or_sections, axis: int = 0) -> list:
    x = to_ndarray(ary)
    ax = _dt.normalize_axis(axis, x.ndim)
    dim = x.shape[ax]
    if isinstance(indices_or_sections, int):
        if dim % int(indices_or_sections) != 0:
            raise ValueError("array split does not result in an equal division")
    return _split_at(ary, indices_or_sections, ax)


def hsplit(ary, indices_or_sections) -> list:
    x = to_ndarray(ary)
    if x.ndim == 1:
        return _split_at(x, indices_or_sections, 0)
    return _split_at(x, indices_or_sections, 1)


def vsplit(ary, indices_or_sections) -> list:
    x = to_ndarray(ary)
    if x.ndim < 2:
        raise ValueError("vsplit only works on arrays of 2 or more dimensions")
    return _split_at(x, indices_or_sections, 0)


def append(arr, values, axis=None) -> ndarray:
    x = to_ndarray(arr)
    v = to_ndarray(values)
    if axis is None:
        a = x.flatten()
        b = v.flatten()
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
        return ndarray(data, [len(data)], rd)
    ax = _dt.normalize_axis(axis, x.ndim)
    va = atleast_1d(v)
    if va.ndim == 1 and x.ndim > 1:
        if ax == 0:
            va = reshape(va, [1, va.size])
        else:
            va = reshape(va, [va.size, 1])
    return concatenate([x, va], ax)


def insert(arr, obj, values, axis=None) -> ndarray:
    x = to_ndarray(arr)
    v = to_ndarray(values)
    if axis is None:
        a = x.flatten()
        total = a.size + v.size
        out: list[float] = []
        if isinstance(obj, int):
            pos = int(obj)
            if pos < 0:
                pos += a.size
            if pos < 0 or pos > a.size:
                raise IndexError("index out of bounds")
            i = 0
            while i < pos:
                out.append(a.data[i])
                i += 1
            i = 0
            while i < v.size:
                out.append(v.data[i])
                i += 1
            i = pos
            while i < a.size:
                out.append(a.data[i])
                i += 1
            return ndarray(out, [len(out)], _dt.promote_dtypes(a.dtype, v.dtype))
        raise TypeError("obj must be int")
    ax = _dt.normalize_axis(axis, x.ndim)
    dim = x.shape[ax]
    pos = int(obj)
    if pos < 0:
        pos += dim
    if pos < 0 or pos > dim:
        raise IndexError("index out of bounds")
    parts: list[ndarray] = []
    if pos > 0:
        idx_l: list[float] = []
        k = 0
        while k < pos:
            idx_l.append(float(k))
            k += 1
        parts.append(take(x, ndarray(idx_l, [len(idx_l)], INT64), ax))
    vv = atleast_1d(v)
    if vv.ndim == 1 and x.ndim > 1:
        if ax == 0:
            vv = reshape(vv, [1, vv.size])
        else:
            vv = reshape(vv, [vv.size, 1])
    parts.append(vv)
    if pos < dim:
        idx_r: list[float] = []
        k = pos
        while k < dim:
            idx_r.append(float(k))
            k += 1
        parts.append(take(x, ndarray(idx_r, [len(idx_r)], INT64), ax))
    return concatenate(parts, ax)


def delete(arr, obj, axis=None) -> ndarray:
    x = to_ndarray(arr)
    if axis is None:
        a = x.flatten()
        idxs: list[int] = []
        if isinstance(obj, int):
            k = int(obj)
            if k < 0:
                k += a.size
            if k < 0 or k >= a.size:
                raise IndexError("index out of bounds")
            idxs.append(k)
        else:
            o = to_ndarray(obj)
            i = 0
            while i < o.size:
                k2 = int(o.data[i])
                if k2 < 0:
                    k2 += a.size
                idxs.append(k2)
                i += 1
        out: list[float] = []
        i = 0
        while i < a.size:
            drop = False
            d = 0
            while d < len(idxs):
                if idxs[d] == i:
                    drop = True
                    break
                d += 1
            if not drop:
                out.append(a.data[i])
            i += 1
        return ndarray(out, [len(out)], a.dtype)
    ax = _dt.normalize_axis(axis, x.ndim)
    dim = x.shape[ax]
    idxs2: list[int] = []
    if isinstance(obj, int):
        k = int(obj)
        if k < 0:
            k += dim
        idxs2.append(k)
    else:
        o = to_ndarray(obj)
        i = 0
        while i < o.size:
            k2 = int(o.data[i])
            if k2 < 0:
                k2 += dim
            idxs2.append(k2)
            i += 1
    keep: list[float] = []
    k = 0
    while k < dim:
        drop = False
        d = 0
        while d < len(idxs2):
            if idxs2[d] == k:
                drop = True
                break
            d += 1
        if not drop:
            keep.append(float(k))
        k += 1
    return take(x, ndarray(keep, [len(keep)], INT64), ax)


def meshgrid(*xi, indexing: str = "xy", sparse: bool = False, copy: bool = True) -> list:
    n = len(xi)
    if n == 0:
        raise ValueError("meshgrid requires at least one input")
    vecs: list[ndarray] = []
    i = 0
    while i < n:
        vecs.append(to_ndarray(xi[i]).flatten())
        i += 1
    shape: list[int] = []
    i = 0
    while i < n:
        shape.append(vecs[i].size)
        i += 1
    if indexing == "xy" and n >= 2:
        t = shape[0]
        shape[0] = shape[1]
        shape[1] = t
    out: list = []
    d = 0
    while d < n:
        dd = d
        if indexing == "xy" and n >= 2:
            if d == 0:
                dd = 1
            elif d == 1:
                dd = 0
        # 构造沿 dd 轴复制 vecs[d]
        stride = 1
        k = dd + 1
        while k < n:
            stride *= shape[k]
            k += 1
        outer = 1
        k = 0
        while k < dd:
            outer *= shape[k]
            k += 1
        data: list[float] = []
        o = 0
        while o < outer:
            j = 0
            while j < shape[dd]:
                v = vecs[d].data[j]
                q = 0
                while q < stride:
                    data.append(v)
                    q += 1
                j += 1
            o += 1
        out.append(ndarray(data, shape, vecs[d].dtype))
        d += 1
    return out


def diagonal(a, offset: int = 0, axis1: int = 0, axis2: int = 1) -> ndarray:
    x = to_ndarray(a)
    if x.ndim < 2:
        raise ValueError("diagonal requires at least 2 dimensions")
    if x.ndim > 2:
        x = swapaxes(x, axis1, axis2)
        x = reshape(x, [x.shape[0], x.shape[1]])
    n = x.shape[0]
    m = x.shape[1]
    out: list[float] = []
    i = 0
    while i < n:
        j = i + offset
        if j >= 0 and j < m:
            out.append(x.data[i * m + j])
        i += 1
    return ndarray(out, [len(out)], x.dtype)


def diagflat(v, k: int = 0) -> ndarray:
    x = to_ndarray(v).flatten()
    n = x.size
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


def tri(N: int, M=None, k: int = 0, dtype=None) -> ndarray:
    cols = N if M is None else int(M)
    dt = _dt.float64 if dtype is None else _dt.dtype_of(dtype)
    out: list[float] = []
    i = 0
    while i < N:
        j = 0
        while j < cols:
            if j - i <= k:
                out.append(_dt.cast_value(1.0, dt))
            else:
                out.append(_dt.cast_value(0.0, dt))
            j += 1
        i += 1
    return ndarray(out, [N, cols], dt)


def tril(m, k: int = 0) -> ndarray:
    x = to_ndarray(m)
    if x.ndim != 2:
        raise ValueError("tril requires 2-D array")
    n = x.shape[0]
    cols = x.shape[1]
    out: list[float] = []
    i = 0
    while i < n:
        j = 0
        while j < cols:
            if j - i <= k:
                out.append(x.data[i * cols + j])
            else:
                out.append(0.0)
            j += 1
        i += 1
    return ndarray(out, x.shape, x.dtype)


def triu(m, k: int = 0) -> ndarray:
    x = to_ndarray(m)
    if x.ndim != 2:
        raise ValueError("triu requires 2-D array")
    n = x.shape[0]
    cols = x.shape[1]
    out: list[float] = []
    i = 0
    while i < n:
        j = 0
        while j < cols:
            if j - i >= k:
                out.append(x.data[i * cols + j])
            else:
                out.append(0.0)
            j += 1
        i += 1
    return ndarray(out, x.shape, x.dtype)


def vander(x, N=None, increasing: bool = False) -> ndarray:
    a = to_ndarray(x).flatten()
    n = a.size if N is None else int(N)
    out: list[float] = []
    i = 0
    while i < a.size:
        j = 0
        while j < n:
            expn = n - 1 - j
            if increasing:
                expn = j
            out.append(a.data[i] ** expn)
            j += 1
        i += 1
    return ndarray(out, [a.size, n], a.dtype)


def _empty_floats() -> list[float]:
    tmp: list[float] = []
    return tmp


def ascontiguousarray(a, dtype=None) -> ndarray:
    x = to_ndarray(a)
    dt = x.dtype if dtype is None else _dt.dtype_of(dtype)
    return ndarray(x.data, x.shape, dt)


def asfortranarray(a, dtype=None) -> ndarray:
    x = to_ndarray(a)
    dt = x.dtype if dtype is None else _dt.dtype_of(dtype)
    return ndarray(x.data, x.shape, dt)


def permute_dims(x, axes=None) -> ndarray:
    return transpose(x, axes)


def rollaxis(a, axis: int, start: int = 0) -> ndarray:
    x = to_ndarray(a)
    ax = _dt.normalize_axis(axis, x.ndim)
    st = int(start)
    if st < 0:
        st += x.ndim
    order: list[int] = []
    i = 0
    while i < x.ndim:
        if i != ax:
            order.append(i)
        i += 1
    if st < 0:
        st = 0
    if st > len(order):
        st = len(order)
    res: list[int] = []
    i = 0
    while i < st:
        res.append(order[i])
        i += 1
    res.append(ax)
    i = st
    while i < len(order):
        res.append(order[i])
        i += 1
    return transpose(x, res)


def broadcast_arrays(*args) -> list:
    n = len(args)
    if n == 0:
        return []
    xs: list[ndarray] = []
    i = 0
    while i < n:
        xs.append(to_ndarray(args[i]))
        i += 1
    sh = xs[0].shape
    i = 1
    while i < n:
        sh = _dt.broadcast_shapes(sh, xs[i].shape)
        i += 1
    out: list = []
    i = 0
    while i < n:
        out.append(ndarray(_dt.broadcast_data(xs[i].data, xs[i].shape, sh), sh, xs[i].dtype))
        i += 1
    return out


def trim_zeros(filt, trim: str = "fb") -> ndarray:
    x = to_ndarray(filt).flatten()
    lo = 0
    hi = x.size
    if trim.find("f") >= 0:
        while lo < hi and x.data[lo] == 0.0:
            lo += 1
    if trim.find("b") >= 0:
        while hi > lo and x.data[hi - 1] == 0.0:
            hi -= 1
    out: list[float] = []
    i = lo
    while i < hi:
        out.append(x.data[i])
        i += 1
    return ndarray(out, [len(out)], x.dtype)


def resize(a, new_shape) -> ndarray:
    x = to_ndarray(a).flatten()
    sh = _dt.shape_tuple(new_shape)
    total = _dt.prod(sh)
    if x.size == 0:
        raise ValueError("cannot resize an empty array")
    out: list[float] = []
    i = 0
    while i < total:
        out.append(x.data[i % x.size])
        i += 1
    return ndarray(out, sh, x.dtype)


def diag_indices(n: int, ndim: int = 2) -> tuple:
    idx: list[float] = []
    i = 0
    while i < n:
        idx.append(float(i))
        i += 1
    res: list = []
    i = 0
    while i < ndim:
        res.append(ndarray(idx, [n], INT64))
        i += 1
    return tuple(res)


def tril_indices(n: int, k: int = 0, m=None) -> tuple:
    cols = n if m is None else int(m)
    rows_l: list[float] = []
    cols_l: list[float] = []
    i = 0
    while i < n:
        j = 0
        while j < cols:
            if j - i <= k:
                rows_l.append(float(i))
                cols_l.append(float(j))
            j += 1
        i += 1
    return (ndarray(rows_l, [len(rows_l)], INT64), ndarray(cols_l, [len(cols_l)], INT64))


def triu_indices(n: int, k: int = 0, m=None) -> tuple:
    cols = n if m is None else int(m)
    rows_l: list[float] = []
    cols_l: list[float] = []
    i = 0
    while i < n:
        j = 0
        while j < cols:
            if j - i >= k:
                rows_l.append(float(i))
                cols_l.append(float(j))
            j += 1
        i += 1
    return (ndarray(rows_l, [len(rows_l)], INT64), ndarray(cols_l, [len(cols_l)], INT64))


def indices(dimensions, dtype=None, sparse: bool = False) -> ndarray:
    dims = _dt.shape_tuple(dimensions)
    n = len(dims)
    if sparse:
        raise ValueError("sparse indices not supported")
    total = _dt.prod(dims)
    out_shape: list[int] = [n]
    i = 0
    while i < n:
        out_shape.append(dims[i])
        i += 1
    dt = INT64 if dtype is None else _dt.dtype_of(dtype)
    out: list[float] = []
    # 对每个轴分别生成网格
    a = 0
    while a < n:
        step = 1
        k = a + 1
        while k < n:
            step *= dims[k]
            k += 1
        outer = 1
        k = 0
        while k < a:
            outer *= dims[k]
            k += 1
        o = 0
        while o < outer:
            j = 0
            while j < dims[a]:
                q = 0
                while q < step:
                    out.append(_dt.cast_value(float(j), dt))
                    q += 1
                j += 1
            o += 1
        a += 1
    return ndarray(out, out_shape, dt)


def ravel_multi_index(multi_index, dims, mode: str = "raise", order: str = "C") -> ndarray:
    dm = _dt.shape_tuple(dims)
    n = len(dm)
    idx_arrays: list[ndarray] = []
    i = 0
    while i < len(multi_index):
        idx_arrays.append(to_ndarray(multi_index[i]))
        i += 1
    if len(idx_arrays) != n:
        raise ValueError("multi_index length must match dims")
    aes: list[int] = []
    i = 0
    while i < n:
        aes.append(int(idx_arrays[i].size))
        i += 1
    out_shape = idx_arrays[0].shape
    total = _dt.prod(out_shape)
    strides: list[int] = []
    acc = 1
    i = n - 1
    while i >= 0:
        strides.append(acc)
        acc *= dm[i]
        i -= 1
    _dt.reverse_ints(strides)
    out: list[float] = []
    k = 0
    while k < total:
        off = 0
        i = 0
        while i < n:
            c = int(idx_arrays[i].data[k])
            if c < 0 or c >= dm[i]:
                raise ValueError("invalid entry in coordinates array")
            off += c * strides[i]
            i += 1
        out.append(float(off))
        k += 1
    return ndarray(out, out_shape, INT64)


def unravel_index(indices, shape, order: str = "C") -> tuple:
    sh = _dt.shape_tuple(shape)
    n = len(sh)
    idx = to_ndarray(indices)
    coords: list[list[float]] = []
    i = 0
    while i < n:
        coords.append(_empty_floats())
        i += 1
    strides: list[int] = []
    acc = 1
    i = n - 1
    while i >= 0:
        strides.append(acc)
        acc *= sh[i]
        i -= 1
    _dt.reverse_ints(strides)
    k = 0
    while k < idx.size:
        rem = int(idx.data[k])
        i = 0
        while i < n:
            coords[i].append(float(rem // strides[i]))
            rem = rem % strides[i]
            i += 1
        k += 1
    res: list = []
    i = 0
    while i < n:
        res.append(ndarray(coords[i], idx.shape, INT64))
        i += 1
    return tuple(res)


def put(a, ind, v, mode: str = "raise") -> None:
    x = to_ndarray(a)
    idx = to_ndarray(ind)
    vals = to_ndarray(v).flatten()
    i = 0
    while i < idx.size:
        k = int(idx.data[i])
        if k < 0:
            k += x.size
        x.data[k] = _dt.cast_value(vals.data[i % vals.size], x.dtype)
        i += 1


def putmask(a, mask, values) -> None:
    x = to_ndarray(a)
    m = to_ndarray(mask)
    sh = _dt.broadcast_shapes(x.shape, m.shape)
    md = _dt.broadcast_data(m.data, m.shape, sh)
    vals = to_ndarray(values).flatten()
    # 若 a 可广播到 mask 形状且 a 较小时，按 a 自身形状循环对齐
    xd = _dt.broadcast_data(x.data, x.shape, sh)
    j = 0
    i = 0
    while i < len(xd):
        if md[i] != 0.0:
            xd[i] = _dt.cast_value(vals.data[j % vals.size], x.dtype)
            j += 1
        i += 1
    # 回写（要求 x 形状等于广播形状或 x 为 1 维同 mask）
    if x.shape == sh:
        i = 0
        while i < len(xd):
            x.data[i] = xd[i]
            i += 1


def place(arr, mask, vals) -> None:
    x = to_ndarray(arr)
    m = to_ndarray(mask)
    if m.size != x.size:
        raise ValueError("mask size must match array")
    vals_a = to_ndarray(vals).flatten()
    j = 0
    i = 0
    while i < x.size:
        if m.data[i] != 0.0:
            x.data[i] = _dt.cast_value(vals_a.data[j % vals_a.size], x.dtype)
            j += 1
        i += 1


def compress(condition, a, axis=None) -> ndarray:
    x = to_ndarray(a)
    cond = to_ndarray(condition).flatten()
    if axis is None:
        flat = x.flatten()
        out: list[float] = []
        i = 0
        while i < flat.size and i < cond.size:
            if cond.data[i] != 0.0:
                out.append(flat.data[i])
            i += 1
        return ndarray(out, [len(out)], x.dtype)
    ax = _dt.normalize_axis(axis, x.ndim)
    dim = x.shape[ax]
    keep: list[float] = []
    i = 0
    while i < dim and i < cond.size:
        if cond.data[i] != 0.0:
            keep.append(float(i))
        i += 1
    return take(x, ndarray(keep, [len(keep)], INT64), ax)


def extract(condition, arr) -> ndarray:
    c = to_ndarray(condition).flatten()
    x = to_ndarray(arr).flatten()
    out: list[float] = []
    i = 0
    while i < x.size and i < c.size:
        if c.data[i] != 0.0:
            out.append(x.data[i])
        i += 1
    return ndarray(out, [len(out)], x.dtype)


def select(condlist, choicelist, default=0) -> ndarray:
    if len(condlist) != len(choicelist):
        raise ValueError("list of cases must be same length as list of conditions")
    if len(condlist) == 0:
        raise ValueError("select with an empty condition list is not possible")
    sh = to_ndarray(condlist[0]).shape
    i = 1
    while i < len(condlist):
        sh = _dt.broadcast_shapes(sh, to_ndarray(condlist[i]).shape)
        i += 1
    i = 0
    while i < len(choicelist):
        sh = _dt.broadcast_shapes(sh, to_ndarray(choicelist[i]).shape)
        i += 1
    dv = _dt.scalar_to_float(default)
    rd = _dt.dtype_of(default)
    i = 0
    while i < len(choicelist):
        rd = _dt.promote_dtypes(rd, to_ndarray(choicelist[i]).dtype)
        i += 1
    out: list[float] = []
    i = 0
    while i < _dt.prod(sh):
        out.append(dv)
        i += 1
    # 逆序覆盖，保证第一个为真的条件优先
    ci = len(condlist) - 1
    while ci >= 0:
        cd = _dt.broadcast_data(to_ndarray(condlist[ci]).data, to_ndarray(condlist[ci]).shape, sh)
        ch = _dt.broadcast_data(to_ndarray(choicelist[ci]).data, to_ndarray(choicelist[ci]).shape, sh)
        k = 0
        while k < len(out):
            if cd[k] != 0.0:
                out[k] = ch[k]
            k += 1
        ci -= 1
    return ndarray(out, sh, rd)


def choose(a, choices) -> ndarray:
    x = to_ndarray(a)
    n = len(choices)
    sh = x.shape
    i = 0
    while i < n:
        sh = _dt.broadcast_shapes(sh, to_ndarray(choices[i]).shape)
        i += 1
    ad = _dt.broadcast_data(x.data, x.shape, sh)
    chd: list[list[float]] = []
    i = 0
    while i < n:
        c = to_ndarray(choices[i])
        chd.append(_dt.broadcast_data(c.data, c.shape, sh))
        i += 1
    rd = to_ndarray(choices[0]).dtype
    i = 1
    while i < n:
        rd = _dt.promote_dtypes(rd, to_ndarray(choices[i]).dtype)
        i += 1
    out: list[float] = []
    k = 0
    while k < len(ad):
        idx = int(ad[k])
        if idx < 0 or idx >= n:
            raise ValueError("invalid entry in choice array")
        out.append(chd[idx][k])
        k += 1
    return ndarray(out, sh, rd)


def fill_diagonal(a, val, wrap: bool = False) -> None:
    x = to_ndarray(a)
    if x.ndim < 2:
        raise ValueError("array must be at least 2-d")
    if x.ndim > 2:
        raise ValueError("only 2-D supported")
    rows = x.shape[0]
    cols = x.shape[1]
    n = rows if rows < cols else cols
    va = to_ndarray(val).flatten()
    i = 0
    while i < n:
        x.data[i * cols + i] = _dt.cast_value(va.data[i % va.size], x.dtype)
        i += 1


def shape(a) -> tuple:
    x = to_ndarray(a)
    res: list = []
    i = 0
    while i < x.ndim:
        res.append(x.shape[i])
        i += 1
    return tuple(res)


def ndim(a) -> int:
    return to_ndarray(a).ndim


def size(a, axis=None) -> int:
    x = to_ndarray(a)
    if axis is None:
        return x.size
    return x.shape[_dt.normalize_axis(axis, x.ndim)]


def isscalar(element) -> bool:
    if isinstance(element, bool) or isinstance(element, int) or isinstance(element, float) or isinstance(element, str):
        return True
    return False


def isrealobj(x) -> bool:
    return True


def iscomplexobj(x) -> bool:
    return False


def unstack(x, axis: int = 0) -> list:
    a = to_ndarray(x)
    ax = _dt.normalize_axis(axis, a.ndim)
    dim = a.shape[ax]
    new_shape: list[int] = []
    i = 0
    while i < a.ndim:
        if i != ax:
            new_shape.append(a.shape[i])
        i += 1
    res: list = []
    k = 0
    while k < dim:
        one = ndarray([float(k)], [1], INT64)
        part = take(a, one, ax)
        res.append(reshape(part, new_shape))
        k += 1
    return res


def dsplit(ary, indices_or_sections) -> list:
    a = to_ndarray(ary)
    if a.ndim < 3:
        raise ValueError("dsplit only works on arrays of 3 or more dimensions")
    return _split_at(a, indices_or_sections, 2)


def ix_(*args) -> list:
    n = len(args)
    if n == 0:
        raise ValueError("ix_ needs at least one argument")
    arrs: list[ndarray] = []
    i = 0
    while i < n:
        arrs.append(to_ndarray(args[i]).flatten())
        i += 1
    out: list = []
    i = 0
    while i < n:
        sh: list[int] = []
        j = 0
        while j < n:
            if j == i:
                sh.append(arrs[i].size)
            else:
                sh.append(1)
            j += 1
        out.append(reshape(arrs[i], sh))
        i += 1
    return out
