"""ndarray 核心类：C 序存储、索引、广播算术、标量转换。"""

import math
import _dtypes as _dt
import _format as _fmt
from _dtypes import dtype as _DType

FLOAT64 = _dt.dtype("float64")
FLOAT32 = _dt.dtype("float32")
INT64 = _dt.dtype("int64")
INT32 = _dt.dtype("int32")
BOOL = _dt.dtype("bool")



class generic:
    """NumPy 标量对象（np.int64/np.float64/np.bool_）的兼容门面。"""

    value: float
    dtype: _DType
    shape: list[int]
    strides: list[int]
    ndim: int
    size: int

    def __init__(self, value: float, dt: _DType = FLOAT64) -> None:
        self.dtype = dt
        self.value = _dt.cast_value(value, dt)
        self.shape = []
        self.strides = []
        self.ndim = 0
        self.size = 1

    @property
    def T(self) -> "generic":
        return self

    def __str__(self) -> str:
        return _fmt.format_scalar(self.value, self.dtype)

    def __repr__(self) -> str:
        return self.__str__()

    def __int__(self) -> int:
        return int(self.value)

    def __float__(self) -> float:
        return self.value

    def __bool__(self) -> bool:
        return self.value != 0.0

    def __len__(self) -> int:
        raise TypeError("len() of unsized object")

    def astype(self, dt, copy: bool = True) -> "generic":
        return generic(self.value, _dt.dtype_of(dt))

    def item(self):
        return self.tolist()

    def tolist(self):
        return _dt.scalar_out(self.value, self.dtype)

    def copy(self) -> "generic":
        return generic(self.value, self.dtype)

    def __add__(self, other) -> "generic":
        return _scalar_binary(self, other, 0)

    def __radd__(self, other) -> "generic":
        return _scalar_binary(other, self, 0)

    def __sub__(self, other) -> "generic":
        return _scalar_binary(self, other, 1)

    def __rsub__(self, other) -> "generic":
        return _scalar_binary(other, self, 1)

    def __mul__(self, other) -> "generic":
        return _scalar_binary(self, other, 2)

    def __rmul__(self, other) -> "generic":
        return _scalar_binary(other, self, 2)

    def __truediv__(self, other) -> "generic":
        return _scalar_binary(self, other, 3)

    def __rtruediv__(self, other) -> "generic":
        return _scalar_binary(other, self, 3)

    def __floordiv__(self, other) -> "generic":
        return _scalar_binary(self, other, 4)

    def __rfloordiv__(self, other) -> "generic":
        return _scalar_binary(other, self, 4)

    def __mod__(self, other) -> "generic":
        return _scalar_binary(self, other, 5)

    def __rmod__(self, other) -> "generic":
        return _scalar_binary(other, self, 5)

    def __pow__(self, other) -> "generic":
        return _scalar_binary(self, other, 6)

    def __rpow__(self, other) -> "generic":
        return _scalar_binary(other, self, 6)

    def __neg__(self) -> "generic":
        return generic(-self.value, self.dtype if self.dtype.kind != "b" else INT64)

    def __pos__(self) -> "generic":
        return generic(self.value, self.dtype)


def _scalar_binary(a, b, op: int) -> "generic":
    x = to_ndarray(a)
    y = to_ndarray(b)
    r = _binary(x, y, op)
    return generic(r.data[0], r.dtype)


class ndarray:
    """定长、行主序连续数组；dtype 决定逻辑类型与 strides。"""

    data: list[float]
    shape: list[int]
    strides: list[int]
    ndim: int
    size: int
    dtype: _DType

    def __init__(self, data: list[float], shape: list[int], dt: _DType = FLOAT64) -> None:
        self.dtype = dt
        self.shape = []
        i = 0
        while i < len(shape):
            if shape[i] < 0:
                raise ValueError("negative dimensions are not allowed")
            self.shape.append(int(shape[i]))
            i += 1
        self.ndim = len(self.shape)
        self.size = _dt.prod(self.shape)
        if self.size != len(data):
            raise ValueError("data length does not match shape")
        self.strides = _dt.strides_of(self.shape, dt.itemsize)
        self.data = []
        i = 0
        while i < len(data):
            self.data.append(_dt.cast_value(data[i], dt))
            i += 1

    @property
    def T(self) -> "ndarray":
        return _transpose_impl(self)

    def __len__(self) -> int:
        if self.ndim == 0:
            raise TypeError("len() of unsized object")
        return self.shape[0]

    def __str__(self) -> str:
        if self.ndim == 0:
            return "array(" + _fmt.format_scalar(self.data[0], self.dtype) + ")"
        return "array(" + _fmt.format_nested(self.data, self.shape, 0, self.dtype) + ", dtype=" + self.dtype.name + ")"

    def __repr__(self) -> str:
        return self.__str__()

    def _flat_index(self, key: list[int]) -> int:
        if len(key) > self.ndim:
            raise IndexError("too many indices for array")
        off = 0
        i = 0
        while i < len(key):
            k = int(key[i])
            dim = self.shape[i]
            if k < 0:
                k += dim
            if k < 0 or k >= dim:
                raise IndexError("index out of bounds for axis " + str(i) + " with size " + str(dim))
            step = 1
            j = i + 1
            while j < self.ndim:
                step *= self.shape[j]
                j += 1
            off += k * step
            i += 1
        return off

    def __getitem__(self, key):
        if isinstance(key, slice):
            if self.ndim == 0:
                raise IndexError("too many indices for array: array is 0-dimensional")
            idxs = _slice_indices(self.shape[0], key)
            if self.ndim == 1:
                vals: list[float] = []
                i = 0
                while i < len(idxs):
                    vals.append(self.data[idxs[i]])
                    i += 1
                return ndarray(vals, [len(vals)], self.dtype)
            sub_size = self.size // self.shape[0] if self.shape[0] != 0 else 0
            rows: list[float] = []
            i = 0
            while i < len(idxs):
                k = idxs[i] * sub_size
                j = 0
                while j < sub_size:
                    rows.append(self.data[k + j])
                    j += 1
                i += 1
            sub_shape: list[int] = [len(idxs)]
            i = 1
            while i < self.ndim:
                sub_shape.append(self.shape[i])
                i += 1
            return ndarray(rows, sub_shape, self.dtype)
        if isinstance(key, int):
            if self.ndim == 0:
                raise IndexError("too many indices for array: array is 0-dimensional")
            k = int(key)
            dim = self.shape[0]
            if k < 0:
                k += dim
            if k < 0 or k >= dim:
                raise IndexError("index out of bounds for axis 0 with size " + str(dim))
            sub_size = self.size // dim if dim != 0 else 0
            if self.ndim == 1:
                return generic(self.data[k], self.dtype)
            sub_shape: list[int] = []
            i = 1
            while i < self.ndim:
                sub_shape.append(self.shape[i])
                i += 1
            sub_data: list[float] = []
            i = 0
            while i < sub_size:
                sub_data.append(self.data[k * sub_size + i])
                i += 1
            return ndarray(sub_data, sub_shape, self.dtype)
        if isinstance(key, list) or isinstance(key, tuple):
            idx: list[int] = []
            i = 0
            while i < len(key):
                idx.append(int(key[i]))
                i += 1
            off = self._flat_index(idx)
            if len(idx) == self.ndim:
                return generic(self.data[off], self.dtype)
            sub_shape2: list[int] = []
            i = len(idx)
            while i < self.ndim:
                sub_shape2.append(self.shape[i])
                i += 1
            sub_size2 = _dt.prod(sub_shape2)
            sub_data2: list[float] = []
            i = 0
            while i < sub_size2:
                sub_data2.append(self.data[off + i])
                i += 1
            return ndarray(sub_data2, sub_shape2, self.dtype)
        raise IndexError("unsupported index type")

    def __setitem__(self, key, value) -> None:
        v: float = _dt.scalar_to_float(_value_to_float(value))
        if isinstance(key, slice):
            if self.ndim == 0:
                raise IndexError("too many indices for array: array is 0-dimensional")
            idxs = _slice_indices(self.shape[0], key)
            if self.ndim == 1:
                i = 0
                while i < len(idxs):
                    self.data[idxs[i]] = _dt.cast_value(v, self.dtype)
                    i += 1
                return
            sub_size = self.size // self.shape[0] if self.shape[0] != 0 else 0
            i = 0
            while i < len(idxs):
                k = idxs[i] * sub_size
                j = 0
                while j < sub_size:
                    self.data[k + j] = _dt.cast_value(v, self.dtype)
                    j += 1
                i += 1
            return
        if isinstance(key, int) and self.ndim <= 1:
            k = int(key)
            dim = self.size
            if k < 0:
                k += dim
            if k < 0 or k >= dim:
                raise IndexError("index out of bounds for axis 0 with size " + str(dim))
            self.data[k] = _dt.cast_value(v, self.dtype)
            return
        idx: list[int] = []
        if isinstance(key, list) or isinstance(key, tuple):
            i = 0
            while i < len(key):
                idx.append(int(key[i]))
                i += 1
        else:
            raise IndexError("unsupported index type")
        off = self._flat_index(idx)
        if len(idx) == self.ndim:
            self.data[off] = _dt.cast_value(v, self.dtype)
            return
        dim = self.shape[len(idx)]
        sub_size = 1
        i = len(idx) + 1
        while i < self.ndim:
            sub_size *= self.shape[i]
            i += 1
        i = 0
        while i < dim:
            j = 0
            while j < sub_size:
                self.data[off + i * sub_size + j] = _dt.cast_value(v, self.dtype)
                j += 1
            i += 1

    def __add__(self, other: int | float | "ndarray") -> "ndarray":
        return _dunder_binary(self, other, 0)

    def __radd__(self, other: int | float | "ndarray") -> "ndarray":
        return _dunder_binary(other, self, 0)

    def __sub__(self, other: int | float | "ndarray") -> "ndarray":
        return _dunder_binary(self, other, 1)

    def __rsub__(self, other: int | float | "ndarray") -> "ndarray":
        return _dunder_binary(other, self, 1)

    def __mul__(self, other: int | float | "ndarray") -> "ndarray":
        return _dunder_binary(self, other, 2)

    def __rmul__(self, other: int | float | "ndarray") -> "ndarray":
        return _dunder_binary(other, self, 2)

    def __truediv__(self, other: int | float | "ndarray") -> "ndarray":
        return _dunder_binary(self, other, 3)

    def __rtruediv__(self, other: int | float | "ndarray") -> "ndarray":
        return _dunder_binary(other, self, 3)

    def __floordiv__(self, other: int | float | "ndarray") -> "ndarray":
        return _dunder_binary(self, other, 4)

    def __rfloordiv__(self, other: int | float | "ndarray") -> "ndarray":
        return _dunder_binary(other, self, 4)

    def __mod__(self, other: int | float | "ndarray") -> "ndarray":
        return _dunder_binary(self, other, 5)

    def __rmod__(self, other: int | float | "ndarray") -> "ndarray":
        return _dunder_binary(other, self, 5)

    def __pow__(self, other: int | float | "ndarray") -> "ndarray":
        return _dunder_binary(self, other, 6)

    def __rpow__(self, other: int | float | "ndarray") -> "ndarray":
        return _dunder_binary(other, self, 6)

    def __neg__(self) -> "ndarray":
        return _unary(self, 0)

    def __pos__(self) -> "ndarray":
        return _unary(self, 1)

    def __matmul__(self, other: "ndarray") -> "ndarray":
        if isinstance(other, ndarray):
            return _matmul_impl(self, other)
        raise TypeError("unsupported operand type(s) for @")

    def __rmatmul__(self, other: "ndarray") -> "ndarray":
        if isinstance(other, ndarray):
            return _matmul_impl(other, self)
        raise TypeError("unsupported operand type(s) for @")

    def astype(self, dt, copy: bool = True) -> "ndarray":
        target = _dt.dtype_of(dt)
        if not copy and target.name == self.dtype.name:
            return self
        return ndarray(self.data, self.shape, target)

    def copy(self, order: str = "C") -> "ndarray":
        return ndarray(self.data, self.shape, self.dtype)

    def flatten(self, order: str = "C") -> "ndarray":
        if order == "F":
            return ndarray(_fmt.fortran_order(self.data, self.shape), [self.size], self.dtype)
        return ndarray(self.data, [self.size], self.dtype)

    def ravel(self, order: str = "C") -> "ndarray":
        return self.flatten(order)

    def tolist(self):
        return _fmt.nested_list(self.data, self.shape, 0, self.dtype)

    def item(self, *args):
        if self.size != 1:
            raise ValueError("can only convert an array of size 1 to a Python scalar")
        return _dt.scalar_out(self.data[0], self.dtype)

    def reshape(self, *newshape) -> "ndarray":
        return _reshape_impl(self, newshape)

    def transpose(self, *axes) -> "ndarray":
        if len(axes) == 0:
            return _transpose_impl(self)
        if len(axes) == 1 and (isinstance(axes[0], list) or isinstance(axes[0], tuple)):
            return _transpose_impl(self, axes[0])
        ax: list[int] = []
        i = 0
        while i < len(axes):
            ax.append(int(axes[i]))
            i += 1
        return _transpose_impl(self, ax)

    def swapaxes(self, axis1: int, axis2: int) -> "ndarray":
        ax: list[int] = []
        i = 0
        while i < self.ndim:
            ax.append(i)
            i += 1
        t = ax[axis1]
        ax[axis1] = ax[axis2]
        ax[axis2] = t
        return _transpose_impl(self, ax)

    def sum(self, axis=None, keepdims: bool = False, dtype=None):
        return _wrap0(_reduce_impl(self, 0, axis, keepdims, dtype))

    def prod(self, axis=None, keepdims: bool = False, dtype=None):
        return _wrap0(_reduce_impl(self, 1, axis, keepdims, dtype))

    def mean(self, axis=None, keepdims: bool = False, dtype=None):
        return _wrap0(_mean_impl(self, axis, keepdims, dtype))

    def var(self, axis=None, dtype=None, ddof: int = 0, keepdims: bool = False):
        return _wrap0(_var_impl(self, axis, dtype, ddof, keepdims))

    def std(self, axis=None, dtype=None, ddof: int = 0, keepdims: bool = False):
        return _wrap0(_std_impl(self, axis, dtype, ddof, keepdims))

    def min(self, axis=None, keepdims: bool = False) -> "ndarray":
        return _wrap0(_reduce_impl(self, 2, axis, keepdims, None))

    def max(self, axis=None, keepdims: bool = False) -> "ndarray":
        return _wrap0(_reduce_impl(self, 3, axis, keepdims, None))

    def argmin(self, axis=None, keepdims: bool = False):
        return _wrap0(_argreduce_impl(self, 0, axis, keepdims))

    def argmax(self, axis=None, keepdims: bool = False):
        return _wrap0(_argreduce_impl(self, 1, axis, keepdims))

    def any(self, axis=None, keepdims: bool = False):
        return _wrap0(_reduce_impl(self, 4, axis, keepdims, None))

    def all(self, axis=None, keepdims: bool = False):
        return _wrap0(_reduce_impl(self, 5, axis, keepdims, None))

    def cumsum(self, axis=None, dtype=None) -> "ndarray":
        return _cumulative_impl(self, 0, axis, dtype)

    def cumprod(self, axis=None, dtype=None) -> "ndarray":
        return _cumulative_impl(self, 1, axis, dtype)

    def clip(self, amin=None, amax=None) -> "ndarray":
        return clip(self, amin, amax)



def _slice_indices(n: int, sl: slice) -> list[int]:
    step: int = 1
    sv = sl.step
    if sv is not None:
        step = int(sv)
    if step == 0:
        raise ValueError("slice step cannot be zero")
    out: list[int] = []
    if step > 0:
        start: int = 0
        stv = sl.start
        if stv is not None:
            start = int(stv)
        if start < 0:
            start += n
        if start < 0:
            start = 0
        stop: int = n
        spv = sl.stop
        if spv is not None:
            stop = int(spv)
        if stop < 0:
            stop += n
        if stop > n:
            stop = n
        i = start
        while i < stop:
            out.append(i)
            i += step
    else:
        start2: int = n - 1
        stv2 = sl.start
        if stv2 is not None:
            start2 = int(stv2)
        if start2 < 0:
            start2 += n
        if start2 >= n:
            start2 = n - 1
        stop2: int = -1
        spv2 = sl.stop
        if spv2 is not None:
            stop2 = int(spv2)
            if stop2 < 0:
                stop2 += n
        if stop2 < -1:
            stop2 = -1
        i = start2
        while i > stop2:
            out.append(i)
            i += step
    return out


def _wrap0(r: ndarray) -> ndarray:
    return r


def _value_to_float(value) -> float:
    if isinstance(value, generic):
        return value.value
    if isinstance(value, ndarray):
        if value.size == 1:
            return value.data[0]
        raise TypeError("only size-1 arrays can be converted to Python scalars")
    return _dt.scalar_to_float(value)


def to_ndarray(x) -> ndarray:
    if isinstance(x, ndarray):
        return x
    return array(x)


def as_pair(a, b) -> tuple[ndarray, ndarray]:
    x = to_ndarray(a)
    y = to_ndarray(b)
    sh = _dt.broadcast_shapes(x.shape, y.shape)
    return (ndarray(_dt.broadcast_data(x.data, x.shape, sh), sh, x.dtype),
            ndarray(_dt.broadcast_data(y.data, y.shape, sh), sh, y.dtype))


def apply_op(x: float, y: float, op: int) -> float:
    if op == 0:
        return x + y
    if op == 1:
        return x - y
    if op == 2:
        return x * y
    if op == 3:
        return x / y
    if op == 4:
        return math.floor(x / y) + 0.0
    if op == 5:
        return x % y
    if op == 6:
        return x ** y
    raise ValueError("unknown op")


def _binary(a, b, op: int) -> ndarray:
    x = to_ndarray(a)
    y = to_ndarray(b)
    sh = _dt.broadcast_shapes(x.shape, y.shape)
    ad = _dt.broadcast_data(x.data, x.shape, sh)
    bd = _dt.broadcast_data(y.data, y.shape, sh)
    if op == 3 or op == 4 or op == 6:
        rd = FLOAT64
    else:
        rd = _dt.promote_dtypes(x.dtype, y.dtype)
    out: list[float] = []
    i = 0
    while i < len(ad):
        out.append(_dt.cast_value(apply_op(ad[i], bd[i], op), rd))
        i += 1
    return ndarray(out, sh, rd)


def _unary(a: ndarray, op: int) -> ndarray:
    out: list[float] = []
    i = 0
    while i < len(a.data):
        v = a.data[i]
        if op == 0:
            out.append(-v)
        elif op == 1:
            out.append(v)
        elif op == 2:
            out.append(math.sqrt(v))
        i += 1
    rd = a.dtype
    if op == 0 and rd.kind == "b":
        rd = INT64
    if op == 2:
        rd = FLOAT64
    return ndarray(out, a.shape, rd)


def array(object, dtype=None, copy: bool = True, order: str = "K",
          subok: bool = False, ndmin: int = 0) -> ndarray:
    """按 NumPy 签名构造数组，支持标量、嵌套 list 与已有 ndarray。"""
    dt: _DType = FLOAT64
    shape: list[int] = []
    flat: list[float] = []
    if isinstance(object, generic):
        dt = object.dtype
        shape = []
        flat = [object.value]
    elif isinstance(object, ndarray):
        dt = object.dtype
        shape = object.shape
        flat = object.data
    elif isinstance(object, bool):
        dt = BOOL
        shape = []
        flat = [1.0 if object else 0.0]
    elif isinstance(object, int):
        dt = INT64
        shape = []
        flat = [object + 0.0]
    elif isinstance(object, float):
        dt = FLOAT64
        shape = []
        flat = [object]
    elif isinstance(object, list) or isinstance(object, tuple):
        dt, shape, flat = _sequence_to_array(object)
    else:
        raise TypeError("unsupported object for array()")
    if dtype is not None:
        dt = _dt.dtype_of(dtype)
    if ndmin > len(shape):
        pad = ndmin - len(shape)
        i = 0
        while i < pad:
            shape.insert(0, 1)
            i += 1
    return ndarray(flat, shape, dt)


def _sequence_to_array(seq) -> tuple[_DType, list[int], list[float]]:
    nested = len(seq) > 0 and (isinstance(seq[0], list) or isinstance(seq[0], tuple))
    if not nested:
        dt = BOOL
        has_int = False
        has_float = False
        flat: list[float] = []
        i = 0
        while i < len(seq):
            v = seq[i]
            if isinstance(v, bool):
                flat.append(1.0 if v else 0.0)
            elif isinstance(v, int):
                has_int = True
                flat.append(v + 0.0)
            elif isinstance(v, float):
                has_float = True
                flat.append(v)
            else:
                raise ValueError("setting an array element with a sequence of unsupported type")
            i += 1
        if has_float:
            dt = FLOAT64
        elif has_int:
            dt = INT64
        return (dt, [len(seq)], flat)
    sub_dt = BOOL
    sub_shape: list[int] = []
    flat2: list[float] = []
    i = 0
    while i < len(seq):
        d, sh, vals = _sequence_to_array(seq[i])
        if i == 0:
            sub_dt = d
            sub_shape = sh
        else:
            sub_dt = _dt.promote_dtypes(sub_dt, d)
            if sh != sub_shape:
                raise ValueError("setting an array element with a sequence of inhomogeneous shape")
        j = 0
        while j < len(vals):
            flat2.append(vals[j])
            j += 1
        i += 1
    shape: list[int] = [len(seq)]
    j = 0
    while j < len(sub_shape):
        shape.append(sub_shape[j])
        j += 1
    return (sub_dt, shape, flat2)


def asarray(a, dtype=None, order: str = "K") -> ndarray:
    return array(a, dtype, False, order)


def asanyarray(a, dtype=None, order: str = "K") -> ndarray:
    return array(a, dtype, False, order)


def _reshape_impl(a, newshape, order: str = "C") -> ndarray:
    x = to_ndarray(a)
    raw = _dt.shape_tuple(newshape)
    if len(raw) == 0:
        raise ValueError("cannot reshape into empty shape")
    known = 1
    infer_at = -1
    i = 0
    while i < len(raw):
        d = raw[i]
        if d == -1:
            if infer_at >= 0:
                raise ValueError("can only specify one unknown dimension")
            infer_at = i
        elif d < 0:
            raise ValueError("negative dimensions are not allowed")
        else:
            known *= d
        i += 1
    if infer_at >= 0:
        if known == 0 or x.size == 0 or x.size % known != 0:
            raise ValueError("cannot reshape array of size " + str(x.size) + " into shape " + _dt.fmt_ints(raw))
        raw[infer_at] = x.size // known
    if _dt.prod(raw) != x.size:
        raise ValueError("cannot reshape array of size " + str(x.size) + " into shape " + _dt.fmt_ints(raw))
    src = _fmt.fortran_order(x.data, x.shape) if order == "F" else x.data
    return ndarray(src, raw, x.dtype)


def _transpose_impl(a, axes=None) -> ndarray:
    x = to_ndarray(a)
    n = x.ndim
    ax: list[int] = []
    if axes is None:
        i = n - 1
        while i >= 0:
            ax.append(i)
            i -= 1
    else:
        src = _dt.shape_tuple(axes)
        if len(src) != n:
            raise ValueError("axes don't match array")
        seen: list[bool] = []
        i = 0
        while i < n:
            seen.append(False)
            i += 1
        i = 0
        while i < n:
            v = _dt.normalize_axis(src[i], n)
            if seen[v]:
                raise ValueError("repeated axis in transpose")
            seen[v] = True
            ax.append(v)
            i += 1
    new_shape: list[int] = []
    new_strides: list[int] = []
    i = 0
    while i < n:
        new_shape.append(x.shape[ax[i]])
        new_strides.append(x.strides[ax[i]])
        i += 1
    out: list[float] = []
    total = x.size
    k = 0
    while k < total:
        rem = k
        off = 0
        i = n - 1
        while i >= 0:
            coord = 0
            if new_shape[i] != 0:
                coord = rem % new_shape[i]
                rem = rem // new_shape[i]
            off += coord * new_strides[i] // x.dtype.itemsize
            i -= 1
        out.append(x.data[off])
        k += 1
    return ndarray(out, new_shape, x.dtype)


def clip(a, amin=None, amax=None, out=None) -> ndarray:
    x = to_ndarray(a)
    lo = None
    hi = None
    if amin is not None:
        lo = to_ndarray(amin)
    if amax is not None:
        hi = to_ndarray(amax)
    sh = x.shape
    if lo is not None:
        sh = _dt.broadcast_shapes(sh, lo.shape)
        x = ndarray(_dt.broadcast_data(x.data, x.shape, sh), sh, x.dtype)
        lo = ndarray(_dt.broadcast_data(lo.data, lo.shape, sh), sh, lo.dtype)
    if hi is not None:
        sh = _dt.broadcast_shapes(sh, hi.shape)
        x = ndarray(_dt.broadcast_data(x.data, x.shape, sh), sh, x.dtype)
        hi = ndarray(_dt.broadcast_data(hi.data, hi.shape, sh), sh, hi.dtype)
    res: list[float] = []
    i = 0
    while i < x.size:
        v = x.data[i]
        if lo is not None and v < lo.data[i]:
            v = lo.data[i]
        if hi is not None and v > hi.data[i]:
            v = hi.data[i]
        res.append(_dt.cast_value(v, x.dtype))
        i += 1
    return ndarray(res, sh, x.dtype)


def _reduce_impl(a: ndarray, op: int, axis, keepdims: bool, dt) -> ndarray:
    axes = _dt.shape_from_axes(axis, a.ndim)
    rd = a.dtype
    if dt is not None:
        rd = _dt.dtype_of(dt)
    elif (op == 0 or op == 1) and (rd.kind == "b" or rd.name == "int32"):
        rd = INT64
    if op == 4 or op == 5:
        rd = BOOL
    if len(axes) == 0:
        acc = 0.0
        if op == 1 or op == 5:
            acc = 1.0
        elif op == 2 or op == 3:
            acc = a.data[0] if a.size > 0 else 0.0
        i = 0
        while i < a.size:
            v = a.data[i]
            if op == 0:
                acc += v
            elif op == 1:
                acc *= v
            elif op == 2:
                if v < acc:
                    acc = v
            elif op == 3:
                if v > acc:
                    acc = v
            elif op == 4:
                if v != 0.0:
                    acc = 1.0
            elif op == 5:
                if v == 0.0:
                    acc = 0.0
            i += 1
        return ndarray([_dt.cast_value(acc, rd)], [], rd)
    keep: list[bool] = []
    i = 0
    while i < a.ndim:
        keep.append(True)
        i += 1
    i = 0
    while i < len(axes):
        keep[axes[i]] = False
        i += 1
    out_shape: list[int] = []
    full_strides = _dt.strides_of(a.shape, 1)
    out_stride: list[int] = []
    i = 0
    while i < a.ndim:
        if keep[i]:
            out_shape.append(a.shape[i])
            out_stride.append(full_strides[i])
        i += 1
    red_stride: list[int] = []
    i = 0
    while i < len(axes):
        red_stride.append(full_strides[axes[i]])
        i += 1
    nred = 1
    i = 0
    while i < len(axes):
        nred *= a.shape[axes[i]]
        i += 1
    out: list[float] = []
    total = _dt.prod(out_shape)
    k = 0
    while k < total:
        rem = k
        off = 0
        i = len(out_shape) - 1
        while i >= 0:
            coord = 0
            if out_shape[i] != 0:
                coord = rem % out_shape[i]
                rem = rem // out_shape[i]
            off += coord * out_stride[i]
            i -= 1
        acc = 0.0
        if op == 1 or op == 5:
            acc = 1.0
        first = True
        r = 0
        while r < nred:
            rem2 = r
            elem_off = off
            j = len(axes) - 1
            while j >= 0:
                dim = a.shape[axes[j]]
                coord = 0
                if dim != 0:
                    coord = rem2 % dim
                    rem2 = rem2 // dim
                elem_off += coord * red_stride[j]
                j -= 1
            v = a.data[elem_off]
            if first and (op == 2 or op == 3):
                acc = v
            first = False
            if op == 0:
                acc += v
            elif op == 1:
                acc *= v
            elif op == 2:
                if v < acc:
                    acc = v
            elif op == 3:
                if v > acc:
                    acc = v
            elif op == 4:
                if v != 0.0:
                    acc = 1.0
            elif op == 5:
                if v == 0.0:
                    acc = 0.0
            r += 1
        if op == 4 and nred == 0:
            acc = 0.0
        if op == 5 and nred == 0:
            acc = 1.0
        out.append(_dt.cast_value(acc, rd))
        k += 1
    final_shape = out_shape
    if keepdims:
        final_shape = []
        i = 0
        while i < a.ndim:
            final_shape.append(1 if not keep[i] else a.shape[i])
            i += 1
    return ndarray(out, final_shape, rd)


def _axis_size(a: ndarray, axis) -> int:
    axes = _dt.shape_from_axes(axis, a.ndim)
    n = 1
    i = 0
    while i < len(axes):
        n *= a.shape[axes[i]]
        i += 1
    return n


def _mean_impl(a, axis=None, keepdims: bool = False, dtype=None, out=None) -> ndarray:
    x = to_ndarray(a)
    dt = FLOAT64 if dtype is None else _dt.dtype_of(dtype)
    n = x.size if axis is None else _axis_size(x, axis)
    s = _reduce_impl(x, 0, axis, keepdims, dt)
    if n == 0:
        return ndarray([float("nan")], s.shape, FLOAT64)
    return s / float(n)


def _var_impl(a, axis=None, dtype=None, ddof: int = 0, keepdims: bool = False, out=None) -> ndarray:
    x = to_ndarray(a)
    dt = FLOAT64 if dtype is None else _dt.dtype_of(dtype)
    m = _mean_impl(x, axis, True, dt)
    d = (x - m)
    d = d * d
    s = _reduce_impl(d, 0, axis, keepdims, dt)
    n = x.size if axis is None else _axis_size(x, axis)
    denom = n - ddof
    if denom <= 0:
        return ndarray([float("nan")], s.shape, FLOAT64)
    return s / float(denom)


def _std_impl(a, axis=None, dtype=None, ddof: int = 0, keepdims: bool = False, out=None) -> ndarray:
    return _std_sqrt(_var_impl(a, axis, dtype, ddof, keepdims))


def _argreduce_impl(a: ndarray, op: int, axis, keepdims: bool) -> ndarray:
    if axis is None:
        if a.size == 0:
            raise ValueError("attempt to get argmin/argmax of an empty sequence")
        best_i = 0
        best_v = a.data[0]
        i = 1
        while i < a.size:
            v = a.data[i]
            if (op == 0 and v < best_v) or (op == 1 and v > best_v):
                best_v = v
                best_i = i
            i += 1
        return ndarray([best_i + 0.0], [], INT64)
    ax = _dt.normalize_axis(axis, a.ndim)
    out_shape: list[int] = []
    i = 0
    while i < a.ndim:
        if i != ax:
            out_shape.append(a.shape[i])
        i += 1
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
    if dim == 0:
        raise ValueError("attempt to get argmin/argmax of an empty sequence")
    out: list[float] = []
    o = 0
    while o < outer:
        q = 0
        while q < inner:
            best_i = 0
            best_v = a.data[(o * dim) * inner + q]
            k = 1
            while k < dim:
                v = a.data[(o * dim + k) * inner + q]
                if (op == 0 and v < best_v) or (op == 1 and v > best_v):
                    best_v = v
                    best_i = k
                k += 1
            out.append(best_i + 0.0)
            q += 1
        o += 1
    final_shape = out_shape
    if keepdims:
        final_shape = []
        i = 0
        while i < a.ndim:
            final_shape.append(1 if i == ax else a.shape[i])
            i += 1
    return ndarray(out, final_shape, INT64)


def _cumulative_impl(a: ndarray, op: int, axis, dtype) -> ndarray:
    rd = a.dtype if dtype is None else _dt.dtype_of(dtype)
    if axis is None:
        flat = a.flatten()
        out: list[float] = []
        acc = 0.0 if op == 0 else 1.0
        i = 0
        while i < len(flat.data):
            if op == 0:
                acc += flat.data[i]
            else:
                acc *= flat.data[i]
            out.append(_dt.cast_value(acc, rd))
            i += 1
        return ndarray(out, [len(out)], rd)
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
    out2: list[float] = []
    i = 0
    while i < a.size:
        out2.append(0.0)
        i += 1
    o = 0
    while o < outer:
        q = 0
        while q < inner:
            acc = 0.0 if op == 0 else 1.0
            k = 0
            while k < dim:
                v = a.data[(o * dim + k) * inner + q]
                if op == 0:
                    acc += v
                else:
                    acc *= v
                out2[(o * dim + k) * inner + q] = _dt.cast_value(acc, rd)
                k += 1
            q += 1
        o += 1
    return ndarray(out2, a.shape, rd)

def _std_sqrt(a: ndarray) -> ndarray:
    out: list[float] = []
    i = 0
    while i < a.size:
        out.append(math.sqrt(a.data[i]))
        i += 1
    return ndarray(out, a.shape, FLOAT64)


def _dunder_binary(a, other, op: int) -> ndarray:
    if isinstance(a, ndarray):
        if isinstance(other, ndarray):
            return _binary(a, other, op)
        if isinstance(other, float):
            return _binary(a, other, op)
        if isinstance(other, int):
            return _binary(a, _dt.scalar_to_float(other), op)
    elif isinstance(a, float):
        if isinstance(other, ndarray):
            return _binary(a, other, op)
    elif isinstance(a, int):
        if isinstance(other, ndarray):
            return _binary(_dt.scalar_to_float(a), other, op)
    raise TypeError("unsupported operand type(s) for binary operator")


def _matmul_impl(x: ndarray, y: ndarray) -> ndarray:
    if x.ndim == 0 or y.ndim == 0:
        raise ValueError("matmul: Input operand does not have enough dimensions")
    if x.ndim <= 2 and y.ndim <= 2:
        if x.ndim == 1 and y.ndim == 1:
            acc0 = 0.0
            i0 = 0
            while i0 < x.shape[0]:
                acc0 += x.data[i0] * y.data[i0]
                i0 += 1
            return ndarray([acc0], [], _dt.promote_dtypes(x.dtype, y.dtype))
        if x.ndim == 1:
            r = _matmul_2d_inner(_reshape_impl(x, [1, x.shape[0]]), y)
            return _reshape_impl(r, [r.shape[1]])
        if y.ndim == 1:
            r = _matmul_2d_inner(x, _reshape_impl(y, [y.shape[0], 1]))
            return _reshape_impl(r, [r.shape[0]])
        return _matmul_2d_inner(x, y)
    if x.ndim == 3 and y.ndim == 3:
        bx, m, k = x.shape[0], x.shape[1], x.shape[2]
        by, k2, p = y.shape[0], y.shape[1], y.shape[2]
        if bx != by and bx != 1 and by != 1:
            raise ValueError("matmul: batch dimensions not broadcastable")
        if k != k2:
            raise ValueError("matmul: inner dimensions not aligned")
        nb = bx if bx >= by else by
        out: list[float] = []
        bi = 0
        while bi < nb:
            i = 0 if bx == 1 else bi
            j = 0 if by == 1 else bi
            xa = _reshape_impl(x, [bx, m, k]).data
            yb = y.data
            ii = 0
            while ii < m:
                jj = 0
                while jj < p:
                    acc = 0.0
                    t = 0
                    while t < k:
                        acc += xa[(i * m + ii) * k + t] * yb[(j * k + t) * p + jj]
                        t += 1
                    out.append(_dt.cast_value(acc, _dt.promote_dtypes(x.dtype, y.dtype)))
                    jj += 1
                ii += 1
            bi += 1
        return ndarray(out, [nb, m, p], _dt.promote_dtypes(x.dtype, y.dtype))
    raise ValueError("matmul supports 1-D, 2-D and 3-D operands")


def _matmul_2d_inner(a: ndarray, b: ndarray) -> ndarray:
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
