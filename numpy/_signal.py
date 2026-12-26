"""信号/差值工具：convolve / correlate / cross / gradient / ediff1d（纯 PyAdamas）。"""

import _dtypes as _dt
from _ndarray import ndarray, to_ndarray

FLOAT64 = _dt.dtype("float64")
INT64 = _dt.dtype("int64")


def _conv_full(a: list[float], b: list[float]) -> list[float]:
    n = len(a)
    m = len(b)
    out: list[float] = []
    k = 0
    while k < n + m - 1:
        acc = 0.0
        i = 0
        while i < n:
            j = k - i
            if j >= 0 and j < m:
                acc += a[i] * b[j]
            i += 1
        out.append(acc)
        k += 1
    return out


def _mode_slice(full: list[float], n: int, m: int, mode: str) -> list[float]:
    total = len(full)
    if mode == "full":
        return full
    if mode == "same":
        out_len = n if n >= m else m
        start = (total - out_len) // 2
        res: list[float] = []
        i = 0
        while i < out_len:
            res.append(full[start + i])
            i += 1
        return res
    if mode == "valid":
        out_len = total - (2 * (n if n < m else m) - 1)
        # full = n+m-1; valid = |n-m|+1
        sm = n if n < m else m
        lg = m if n < m else n
        out_len = lg - sm + 1
        start = sm - 1
        res2: list[float] = []
        i = 0
        while i < out_len:
            res2.append(full[start + i])
            i += 1
        return res2
    raise ValueError("mode must be 'full', 'same' or 'valid'")


def convolve(a, v, mode: str = "full") -> ndarray:
    x = to_ndarray(a).flatten()
    y = to_ndarray(v).flatten()
    if x.size == 0 or y.size == 0:
        raise ValueError("convolve inputs must not be empty")
    full = _conv_full(x.data, y.data)
    res = _mode_slice(full, x.size, y.size, mode)
    return ndarray(res, [len(res)], _dt.promote_dtypes(x.dtype, y.dtype))


def correlate(a, v, mode: str = "valid") -> ndarray:
    x = to_ndarray(a).flatten()
    y = to_ndarray(v).flatten()
    if x.size == 0 or y.size == 0:
        raise ValueError("correlate inputs must not be empty")
    yr: list[float] = []
    i = y.size - 1
    while i >= 0:
        yr.append(y.data[i])
        i -= 1
    full = _conv_full(x.data, yr)
    res = _mode_slice(full, x.size, y.size, mode)
    return ndarray(res, [len(res)], _dt.promote_dtypes(x.dtype, y.dtype))


def ediff1d(ary, to_end=None, to_begin=None) -> ndarray:
    x = to_ndarray(ary).flatten()
    out: list[float] = []
    if to_begin is not None:
        tb = to_ndarray(to_begin).flatten()
        i = 0
        while i < tb.size:
            out.append(tb.data[i])
            i += 1
    i = 1
    while i < x.size:
        out.append(x.data[i] - x.data[i - 1])
        i += 1
    if to_end is not None:
        te = to_ndarray(to_end).flatten()
        i = 0
        while i < te.size:
            out.append(te.data[i])
            i += 1
    return ndarray(out, [len(out)], x.dtype)


def cross(a, b, axisa: int = -1, axisb: int = -1, axisc: int = -1, axis=None) -> ndarray:
    x = to_ndarray(a)
    y = to_ndarray(b)
    if x.ndim < 1 or y.ndim < 1:
        raise ValueError("cross requires at least 1-D inputs")
    # 仅支持末轴为向量分量，且 x/y 形状末尾长度 2 或 3
    dx = x.shape[x.ndim - 1]
    dy = y.shape[y.ndim - 1]
    if (dx != 2 and dx != 3) or (dy != 2 and dy != 3):
        raise ValueError("incompatible dimensions for cross product")
    if x.ndim != 2 or y.ndim != 2:
        # 仅支持 1-D 与 2-D 批量
        if x.ndim > 2 or y.ndim > 2:
            raise ValueError("cross supports up to 2-D inputs")
    nx = 1 if x.ndim == 1 else x.shape[0]
    ny = 1 if y.ndim == 1 else y.shape[0]
    nb = nx if nx >= ny else ny
    if nx != ny and nx != 1 and ny != 1:
        raise ValueError("cross batch shapes not broadcastable")
    out: list[float] = []
    if dx == 2 and dy == 2:
        # 标量叉积 z 分量
        i = 0
        while i < nb:
            ix = 0 if nx == 1 else i
            iy = 0 if ny == 1 else i
            ax0 = x.data[ix * 2]
            ax1 = x.data[ix * 2 + 1]
            by0 = y.data[iy * 2]
            by1 = y.data[iy * 2 + 1]
            out.append(ax0 * by1 - ax1 * by0)
            i += 1
        rd = _dt.promote_dtypes(x.dtype, y.dtype)
        if x.ndim == 1 and y.ndim == 1:
            return ndarray(out, [], rd)
        return ndarray(out, [nb], rd)
    if dx != 3 or dy != 3:
        raise ValueError("incompatible dimensions for cross product")
    i = 0
    while i < nb:
        ix = 0 if nx == 1 else i
        iy = 0 if ny == 1 else i
        ax0 = x.data[ix * 3]
        ax1 = x.data[ix * 3 + 1]
        ax2 = x.data[ix * 3 + 2]
        by0 = y.data[iy * 3]
        by1 = y.data[iy * 3 + 1]
        by2 = y.data[iy * 3 + 2]
        out.append(ax1 * by2 - ax2 * by1)
        out.append(ax2 * by0 - ax0 * by2)
        out.append(ax0 * by1 - ax1 * by0)
        i += 1
    rd = _dt.promote_dtypes(x.dtype, y.dtype)
    if x.ndim == 1 and y.ndim == 1:
        return ndarray(out, [3], rd)
    return ndarray(out, [nb, 3], rd)


def _grad_axis(x: ndarray, ax: int, spacing: list[float]) -> ndarray:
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
    out: list[float] = []
    o = 0
    while o < outer:
        k = 0
        while k < dim:
            q = 0
            while q < inner:
                pos = (o * dim + k) * inner + q
                if dim <= 1:
                    v = 0.0
                elif k == 0:
                    v1 = x.data[(o * dim + 1) * inner + q]
                    v = (v1 - x.data[pos]) / spacing[0]
                elif k == dim - 1:
                    v0 = x.data[(o * dim + dim - 2) * inner + q]
                    v = (x.data[pos] - v0) / spacing[dim - 2]
                else:
                    va = x.data[(o * dim + k - 1) * inner + q]
                    vb = x.data[(o * dim + k + 1) * inner + q]
                    v = (vb - va) / (spacing[k - 1] + spacing[k])
                out.append(v)
                q += 1
            k += 1
        o += 1
    return ndarray(out, x.shape, FLOAT64)


def _spaces(dim: int, dxa: ndarray) -> list[float]:
    spacing: list[float] = []
    if dxa.size == 1:
        i = 0
        while i < dim:
            spacing.append(dxa.data[0])
            i += 1
    elif dxa.size == dim:
        i = 0
        while i < dim:
            spacing.append(dxa.data[i])
            i += 1
    else:
        raise ValueError("spacing length must match axis")
    return spacing


def _ones_spaces(dim: int) -> list[float]:
    spacing: list[float] = []
    i = 0
    while i < dim:
        spacing.append(1.0)
        i += 1
    return spacing


def gradient(f, dx: object = None, dy: object = None, dz: object = None,
             axis: object = None) -> ndarray:
    x = to_ndarray(f)
    if x.ndim == 0:
        raise ValueError("gradient requires at least 1-D input")
    sp_args: list = []
    if dx is not None:
        sp_args.append(dx)
    if dy is not None:
        sp_args.append(dy)
    if dz is not None:
        sp_args.append(dz)
    axes: list[int] = []
    if axis is None:
        i = 0
        while i < x.ndim:
            axes.append(i)
            i += 1
    elif isinstance(axis, int):
        axes.append(_dt.normalize_axis(axis, x.ndim))
    else:
        axes = _dt.shape_from_axes(axis, x.ndim)
    allout: list[float] = []
    ai = 0
    while ai < len(axes):
        ax = axes[ai]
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
        sp: list[float] = []
        if ai < len(sp_args):
            dxa = to_ndarray(sp_args[ai]).flatten()
            j = 0
            while j < dim:
                sp.append(dxa.data[j % dxa.size])
                j += 1
        else:
            j = 0
            while j < dim:
                sp.append(1.0)
                j += 1
        o = 0
        while o < outer:
            k = 0
            while k < dim:
                q = 0
                while q < inner:
                    pos = (o * dim + k) * inner + q
                    if dim <= 1:
                        v = 0.0
                    elif k == 0:
                        v1 = x.data[(o * dim + 1) * inner + q]
                        v = (v1 - x.data[pos]) / sp[0]
                    elif k == dim - 1:
                        v0 = x.data[(o * dim + dim - 2) * inner + q]
                        v = (x.data[pos] - v0) / sp[dim - 2]
                    else:
                        va = x.data[(o * dim + k - 1) * inner + q]
                        vb = x.data[(o * dim + k + 1) * inner + q]
                        v = (vb - va) / (sp[k - 1] + sp[k])
                    allout.append(v)
                    q += 1
                k += 1
            o += 1
        ai += 1
    if len(axes) == 1:
        return ndarray(allout, x.shape, FLOAT64)
    sh: list[int] = [len(axes)]
    i = 0
    while i < x.ndim:
        sh.append(x.shape[i])
        i += 1
    return ndarray(allout, sh, FLOAT64)
