"""形状与结构操作：reshape/transpose/concatenate/stack/squeeze/clip 等。"""

import _dtypes as _dt
import _format as _fmt
from _dtypes import dtype as _DType
from _ndarray import ndarray, to_ndarray, _reshape_impl, _transpose_impl, clip as _clip_impl

INT64 = _dt.dtype("int64")
FLOAT64 = _dt.dtype("float64")


def reshape(a, newshape, order: str = "C") -> ndarray:
    return _reshape_impl(a, newshape, order)

def transpose(a, axes=None) -> ndarray:
    return _transpose_impl(a, axes)

def swapaxes(a, axis1: int, axis2: int) -> ndarray:
    x = to_ndarray(a)
    ax: list[int] = []
    i = 0
    while i < x.ndim:
        ax.append(i)
        i += 1
    a1 = _dt.normalize_axis(axis1, x.ndim)
    a2 = _dt.normalize_axis(axis2, x.ndim)
    t = ax[a1]
    ax[a1] = ax[a2]
    ax[a2] = t
    return _transpose_impl(x, ax)


def moveaxis(a, source, destination) -> ndarray:
    x = to_ndarray(a)
    src = _dt.shape_from_axes(source, x.ndim)
    dst = _dt.shape_from_axes(destination, x.ndim)
    if len(src) != len(dst):
        raise ValueError("source and destination must have the same size")
    order: list[int] = []
    i = 0
    while i < x.ndim:
        order.append(i)
        i += 1
    rest: list[int] = []
    i = 0
    while i < len(order):
        if order[i] not in src:
            rest.append(order[i])
        i += 1
    out_axes: list[int] = []
    i = 0
    while i <= x.ndim:
        if i in dst:
            k = 0
            while k < len(dst):
                if dst[k] == i:
                    out_axes.append(src[k])
                    break
                k += 1
        else:
            if len(rest) > 0:
                out_axes.append(rest[0])
                rest2: list[int] = []
                k = 1
                while k < len(rest):
                    rest2.append(rest[k])
                    k += 1
                rest = rest2
        i += 1
    return _transpose_impl(x, out_axes)


def flatten(a, order: str = "C") -> ndarray:
    return to_ndarray(a).flatten(order)


def ravel(a, order: str = "C") -> ndarray:
    return to_ndarray(a).ravel(order)


def squeeze(a, axis=None) -> ndarray:
    x = to_ndarray(a)
    axes = _dt.shape_from_axes(axis, x.ndim)
    keep: list[bool] = []
    i = 0
    while i < x.ndim:
        drop = False
        if axis is None:
            drop = x.shape[i] == 1
        elif i in axes:
            if x.shape[i] != 1:
                raise ValueError("cannot select an axis to squeeze out which has size not equal to one")
            drop = True
        keep.append(not drop)
        i += 1
    new_shape: list[int] = []
    i = 0
    while i < x.ndim:
        if keep[i]:
            new_shape.append(x.shape[i])
        i += 1
    return _reshape_impl(x, new_shape)


def expand_dims(a, axis: int) -> ndarray:
    x = to_ndarray(a)
    ax = _dt.normalize_axis(axis, x.ndim + 1)
    new_shape: list[int] = []
    i = 0
    while i < ax:
        new_shape.append(x.shape[i])
        i += 1
    new_shape.append(1)
    i = ax
    while i < x.ndim:
        new_shape.append(x.shape[i])
        i += 1
    return _reshape_impl(x, new_shape)


def concatenate(arrays, axis: int = 0, out=None) -> ndarray:
    n = len(arrays)
    if n == 0:
        raise ValueError("need at least one array to concatenate")
    xs: list[ndarray] = []
    i = 0
    while i < n:
        xs.append(to_ndarray(arrays[i]))
        i += 1
    ax = _dt.normalize_axis(axis, xs[0].ndim)
    shape = xs[0].shape
    dt = xs[0].dtype
    i = 1
    while i < n:
        if xs[i].ndim != len(shape):
            raise ValueError("all the input arrays must have same number of dimensions")
        dt = _dt.promote_dtypes(dt, xs[i].dtype)
        j = 0
        while j < len(shape):
            if j != ax and xs[i].shape[j] != shape[j]:
                raise ValueError("all the input array dimensions except for the concatenation axis must match exactly")
            j += 1
        i += 1
    out_shape: list[int] = []
    i = 0
    while i < len(shape):
        out_shape.append(shape[i])
        i += 1
    total_axis = 0
    i = 0
    while i < n:
        total_axis += xs[i].shape[ax]
        i += 1
    out_shape[ax] = total_axis
    out_data: list[float] = []
    k = 0
    while k < _dt.prod(out_shape):
        out_data.append(0.0)
        k += 1
    outer = 1
    i = 0
    while i < ax:
        outer *= out_shape[i]
        i += 1
    inner = 1
    i = ax + 1
    while i < len(out_shape):
        inner *= out_shape[i]
        i += 1
    o = 0
    while o < outer:
        q = 0
        while q < inner:
            off = 0
            i = 0
            while i < n:
                dim = xs[i].shape[ax]
                base = (o * total_axis) * inner + q
                j = 0
                while j < dim:
                    out_data[base + (off + j) * inner] = _dt.cast_value(xs[i].data[(o * dim + j) * inner + q], dt)
                    j += 1
                off += dim
                i += 1
            q += 1
        o += 1
    return ndarray(out_data, out_shape, dt)


def stack(arrays, axis: int = 0, out=None) -> ndarray:
    n = len(arrays)
    if n == 0:
        raise ValueError("need at least one array to stack")
    xs: list[ndarray] = []
    i = 0
    while i < n:
        xs.append(expand_dims(to_ndarray(arrays[i]), axis))
        i += 1
    return concatenate(xs, axis)


def vstack(tup) -> ndarray:
    xs: list[ndarray] = []
    i = 0
    while i < len(tup):
        x = to_ndarray(tup[i])
        if x.ndim == 1:
            x = reshape(x, [1, x.shape[0]])
        xs.append(x)
        i += 1
    return concatenate(xs, 0)


def hstack(tup) -> ndarray:
    xs: list[ndarray] = []
    i = 0
    while i < len(tup):
        x = to_ndarray(tup[i])
        if x.ndim == 1:
            x = reshape(x, [x.shape[0], 1])
        xs.append(x)
        i += 1
    return concatenate(xs, 1)


def clip(a, amin=None, amax=None, out=None) -> ndarray:
    return _clip_impl(a, amin, amax)



def _row_strides(shape: list[int]) -> list[int]:
    return _dt.strides_of(shape, 1)


def flip(m, axis=None) -> ndarray:
    x = to_ndarray(m)
    if x.ndim == 0:
        return x.copy()
    axes: list[int] = []
    if axis is None:
        i = 0
        while i < x.ndim:
            axes.append(i)
            i += 1
    else:
        axes = _dt.shape_from_axes(axis, x.ndim)
    strides = _row_strides(x.shape)
    out: list[float] = []
    k = 0
    total = x.size
    while k < total:
        rem = k
        off = 0
        i = x.ndim - 1
        coords: list[int] = []
        while i >= 0:
            coords.append(0)
            i -= 1
        i = x.ndim - 1
        while i >= 0:
            c = 0
            if x.shape[i] != 0:
                c = rem % x.shape[i]
                rem = rem // x.shape[i]
            coords[i] = c
            i -= 1
        i = 0
        while i < x.ndim:
            c2 = coords[i]
            if i in axes:
                c2 = x.shape[i] - 1 - c2
            off += c2 * strides[i]
            i += 1
        out.append(x.data[off])
        k += 1
    return ndarray(out, x.shape, x.dtype)


def fliplr(m) -> ndarray:
    x = to_ndarray(m)
    if x.ndim < 2:
        raise ValueError("Input must be >= 2-d.")
    return flip(x, 1)


def flipud(m) -> ndarray:
    x = to_ndarray(m)
    if x.ndim < 1:
        raise ValueError("Input must be >= 1-d.")
    return flip(x, 0)


def roll(a, shift, axis=None) -> ndarray:
    x = to_ndarray(a)
    if x.ndim == 0:
        return x.copy()
    if axis is None:
        sh = int(shift)
        n = x.size
        out0: list[float] = []
        i = 0
        while i < n:
            src = (i - sh) % n
            out0.append(x.data[src])
            i += 1
        return ndarray(out0, x.shape, x.dtype)
    ax = _dt.normalize_axis(axis, x.ndim)
    sh2 = int(shift)
    dim = x.shape[ax]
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
    out: list[float] = []
    k = 0
    while k < x.size:
        out.append(0.0)
        k += 1
    o = 0
    while o < outer:
        q = 0
        while q < inner:
            t = 0
            while t < dim:
                src = (t - sh2) % dim
                out[(o * dim + t) * inner + q] = x.data[(o * dim + src) * inner + q]
                t += 1
            q += 1
        o += 1
    return ndarray(out, x.shape, x.dtype)


def rot90(m, k: int = 1, axes=None) -> ndarray:
    x = to_ndarray(m)
    if axes is None:
        ax = [0, 1]
    else:
        ax = _dt.shape_tuple(axes)
    if len(ax) != 2:
        raise ValueError("axes must have length 2")
    a1 = _dt.normalize_axis(ax[0], x.ndim)
    a2 = _dt.normalize_axis(ax[1], x.ndim)
    kk = k % 4
    if kk == 0:
        return x.copy()
    if kk == 1:
        t = swapaxes(x, a1, a2)
        return flip(t, a1)
    if kk == 2:
        t = flip(x, a1)
        return flip(t, a2)
    t = swapaxes(x, a1, a2)
    return flip(t, a2)


def tile(A, reps) -> ndarray:
    x = to_ndarray(A)
    r = _dt.shape_tuple(reps)
    if len(r) == 0:
        raise ValueError("reps cannot be empty")
    n = len(r)
    if x.ndim > n:
        n = x.ndim
    sshape: list[int] = []
    i = 0
    while i < n - x.ndim:
        sshape.append(1)
        i += 1
    i = 0
    while i < x.ndim:
        sshape.append(x.shape[i])
        i += 1
    rshape: list[int] = []
    i = 0
    while i < n - len(r):
        rshape.append(1)
        i += 1
    i = 0
    while i < len(r):
        rshape.append(r[i])
        i += 1
    out_shape: list[int] = []
    i = 0
    while i < n:
        out_shape.append(sshape[i] * rshape[i])
        i += 1
    total = _dt.prod(out_shape)
    out: list[float] = []
    k = 0
    while k < total:
        rem = k
        off = 0
        i = n - 1
        stride = 1
        xdata = x.data
        while i >= 0:
            c = 0
            if out_shape[i] != 0:
                c = rem % out_shape[i]
                rem = rem // out_shape[i]
            if sshape[i] != 0:
                off += (c % sshape[i]) * stride
            stride *= sshape[i]
            i -= 1
        out.append(xdata[off])
        k += 1
    return ndarray(out, out_shape, x.dtype)


def repeat(a, repeats, axis=None) -> ndarray:
    x = to_ndarray(a)
    if axis is None:
        flat = x.flatten()
        rlist: list[int] = []
        if isinstance(repeats, int):
            i = 0
            while i < flat.size:
                rlist.append(int(repeats))
                i += 1
        else:
            rt = to_ndarray(repeats)
            i = 0
            while i < rt.size:
                rlist.append(int(rt.data[i]))
                i += 1
            if len(rlist) == 1:
                r = rlist[0]
                rlist = []
                i = 0
                while i < flat.size:
                    rlist.append(r)
                    i += 1
            elif len(rlist) != flat.size:
                raise ValueError("repeats length must match array")
        out: list[float] = []
        i = 0
        while i < flat.size:
            j = 0
            while j < rlist[i]:
                out.append(flat.data[i])
                j += 1
            i += 1
        return ndarray(out, [len(out)], x.dtype)
    ax = _dt.normalize_axis(axis, x.ndim)
    dim = x.shape[ax]
    rl: list[int] = []
    if isinstance(repeats, int):
        i = 0
        while i < dim:
            rl.append(int(repeats))
            i += 1
    else:
        rt2 = to_ndarray(repeats)
        if rt2.size == 1:
            i = 0
            while i < dim:
                rl.append(int(rt2.data[0]))
                i += 1
        else:
            i = 0
            while i < rt2.size:
                rl.append(int(rt2.data[i]))
                i += 1
            if len(rl) != dim:
                raise ValueError("repeats length must match axis length")
    new_dim = 0
    i = 0
    while i < len(rl):
        new_dim += rl[i]
        i += 1
    out_shape: list[int] = []
    i = 0
    while i < x.ndim:
        if i == ax:
            out_shape.append(new_dim)
        else:
            out_shape.append(x.shape[i])
        i += 1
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
    out2: list[float] = []
    k = 0
    while k < _dt.prod(out_shape):
        out2.append(0.0)
        k += 1
    o = 0
    while o < outer:
        q = 0
        while q < inner:
            dst = 0
            src = 0
            while src < dim:
                c = 0
                while c < rl[src]:
                    out2[(o * new_dim + dst) * inner + q] = x.data[(o * dim + src) * inner + q]
                    dst += 1
                    c += 1
                src += 1
            q += 1
        o += 1
    return ndarray(out2, out_shape, x.dtype)


def _pad_pair(pw, ndim: int) -> list[int]:
    """把 pad_width 归一为长度 2*ndim 的 [before0, after0, before1, ...]。"""
    if isinstance(pw, int):
        out: list[int] = []
        i = 0
        while i < ndim:
            out.append(int(pw))
            out.append(int(pw))
            i += 1
        return out
    p = _dt.shape_tuple(pw)
    if len(p) == 2 and ndim != 1 and len(p) == 2:
        # 兼容 (before, after) 作为所有轴统一值或单轴
        if ndim == 1:
            return [p[0], p[1]]
        out2: list[int] = []
        i = 0
        while i < ndim:
            out2.append(p[0])
            out2.append(p[1])
            i += 1
        return out2
    if len(p) == 2 * ndim:
        return p
    if len(p) == ndim:
        out3: list[int] = []
        i = 0
        while i < ndim:
            out3.append(p[i])
            out3.append(p[i])
            i += 1
        return out3
    raise ValueError("pad_width not supported")


def pad(array, pad_width, mode: str = "constant", constant_values=0) -> ndarray:
    x = to_ndarray(array)
    if mode != "constant":
        raise ValueError("only mode='constant' supported")
    pw = _pad_pair(pad_width, x.ndim)
    out_shape: list[int] = []
    i = 0
    while i < x.ndim:
        out_shape.append(x.shape[i] + pw[2 * i] + pw[2 * i + 1])
        i += 1
    out: list[float] = []
    k = 0
    while k < _dt.prod(out_shape):
        out.append(0.0)
        k += 1
    cv = _dt.scalar_to_float(constant_values)
    cv = _dt.cast_value(cv, x.dtype)
    k = 0
    while k < _dt.prod(out_shape):
        rem = k
        off = 0
        stride = 1
        ok = True
        i = x.ndim - 1
        while i >= 0:
            dim = out_shape[i]
            c = 0
            if dim != 0:
                c = rem % dim
                rem = rem // dim
            src = c - pw[2 * i]
            if src < 0 or src >= x.shape[i]:
                ok = False
                break
            off += src * stride
            stride *= x.shape[i]
            i -= 1
        if ok:
            out[k] = x.data[off]
        else:
            out[k] = cv
        k += 1
    return ndarray(out, out_shape, x.dtype)


def take(a, indices, axis=None) -> ndarray:
    x = to_ndarray(a)
    idx = to_ndarray(indices)
    if axis is None:
        flat = x.flatten()
        out: list[float] = []
        i = 0
        while i < idx.size:
            k = int(idx.data[i])
            if k < 0:
                k += flat.size
            if k < 0 or k >= flat.size:
                raise IndexError("index out of bounds")
            out.append(flat.data[k])
            i += 1
        return ndarray(out, idx.shape, x.dtype)
    ax = _dt.normalize_axis(axis, x.ndim)
    dim = x.shape[ax]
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
    new_shape: list[int] = []
    i = 0
    while i < x.ndim:
        if i == ax:
            j = 0
            while j < idx.ndim:
                new_shape.append(idx.shape[j])
                j += 1
        else:
            new_shape.append(x.shape[i])
        i += 1
    out2: list[float] = []
    o = 0
    while o < outer:
        j = 0
        while j < idx.size:
            k = int(idx.data[j])
            if k < 0:
                k += dim
            if k < 0 or k >= dim:
                raise IndexError("index out of bounds")
            q = 0
            while q < inner:
                out2.append(x.data[(o * dim + k) * inner + q])
                q += 1
            j += 1
        o += 1
    return ndarray(out2, new_shape, x.dtype)


def diff(a, n: int = 1, axis=-1) -> ndarray:
    x = to_ndarray(a)
    if n == 0:
        return x.copy()
    if n < 0:
        raise ValueError("order must be non-negative")
    ax = _dt.normalize_axis(axis, x.ndim)
    cur = x
    step = 0
    while step < n:
        dim = cur.shape[ax]
        if dim <= 1:
            ns: list[int] = []
            i = 0
            while i < cur.ndim:
                if i == ax:
                    ns.append(0)
                else:
                    ns.append(cur.shape[i])
                i += 1
            return ndarray([], ns, cur.dtype)
        new_shape: list[int] = []
        i = 0
        while i < cur.ndim:
            if i == ax:
                new_shape.append(dim - 1)
            else:
                new_shape.append(cur.shape[i])
            i += 1
        outer = 1
        i = 0
        while i < ax:
            outer *= cur.shape[i]
            i += 1
        inner = 1
        i = ax + 1
        while i < cur.ndim:
            inner *= cur.shape[i]
            i += 1
        out: list[float] = []
        o = 0
        while o < outer:
            k = 0
            while k < dim - 1:
                q = 0
                while q < inner:
                    out.append(_dt.cast_value(cur.data[(o * dim + k + 1) * inner + q] - cur.data[(o * dim + k) * inner + q], cur.dtype))
                    q += 1
                k += 1
            o += 1
        cur = ndarray(out, new_shape, cur.dtype)
        step += 1
    return cur


