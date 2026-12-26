"""嵌套 repr / tolist 与 Fortran 序重排。"""

import _dtypes as _dt
from _dtypes import dtype as _DType


def format_scalar(v: float, dt: _DType) -> str:
    if dt.kind == "b":
        return "True" if v != 0.0 else "False"
    if dt.kind == "i":
        return str(int(v))
    return str(v)


def format_nested(data: list[float], shape: list[int], off: int, dt: _DType) -> str:
    if len(shape) == 1:
        s = "["
        i = 0
        while i < shape[0]:
            if i > 0:
                s += ", "
            s += format_scalar(data[off + i], dt)
            i += 1
        return s + "]"
    step = 1
    i = 1
    while i < len(shape):
        step *= shape[i]
        i += 1
    s = "["
    i = 0
    while i < shape[0]:
        if i > 0:
            s += ", "
        s += format_nested(data, shape[1:], off + i * step, dt)
        i += 1
    return s + "]"


def _nested_bool(data: list[float], shape: list[int], off: int) -> list:
    out: list = []
    if len(shape) == 1:
        i = 0
        while i < shape[0]:
            out.append(data[off + i] != 0.0)
            i += 1
        return out
    step = 1
    i = 1
    while i < len(shape):
        step *= shape[i]
        i += 1
    i = 0
    while i < shape[0]:
        out.append(_nested_bool(data, shape[1:], off + i * step))
        i += 1
    return out


def _nested_int(data: list[float], shape: list[int], off: int) -> list:
    out: list = []
    if len(shape) == 1:
        i = 0
        while i < shape[0]:
            out.append(int(data[off + i]))
            i += 1
        return out
    step = 1
    i = 1
    while i < len(shape):
        step *= shape[i]
        i += 1
    i = 0
    while i < shape[0]:
        out.append(_nested_int(data, shape[1:], off + i * step))
        i += 1
    return out


def _nested_float(data: list[float], shape: list[int], off: int) -> list:
    out: list = []
    if len(shape) == 1:
        i = 0
        while i < shape[0]:
            out.append(data[off + i])
            i += 1
        return out
    step = 1
    i = 1
    while i < len(shape):
        step *= shape[i]
        i += 1
    i = 0
    while i < shape[0]:
        out.append(_nested_float(data, shape[1:], off + i * step))
        i += 1
    return out


def nested_list(data: list[float], shape: list[int], off: int, dt: _DType):
    if len(shape) == 0:
        return _dt.scalar_out(data[off], dt)
    if dt.kind == "b":
        return _nested_bool(data, shape, off)
    if dt.kind == "i":
        return _nested_int(data, shape, off)
    return _nested_float(data, shape, off)


def fortran_order(data: list[float], shape: list[int]) -> list[float]:
    n = len(shape)
    rs = _dt.strides_of(shape, 1)
    coord: list[int] = []
    i = 0
    while i < n:
        coord.append(0)
        i += 1
    out: list[float] = []
    total = len(data)
    k = 0
    while k < total:
        off = 0
        i = 0
        while i < n:
            off += coord[i] * rs[i]
            i += 1
        out.append(data[off])
        i = 0
        while i < n:
            coord[i] += 1
            if coord[i] < shape[i]:
                break
            coord[i] = 0
            i += 1
        k += 1
    return out
