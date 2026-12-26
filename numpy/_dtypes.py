"""dtype、标量转换与形状/广播基础工具（纯 PyAdamas）。"""


class dtype:
    """与 NumPy dtype 的 name/itemsize/kind 对齐的类型描述符。"""

    name: str
    itemsize: int
    kind: str

    def __init__(self, spec: str = "float64") -> None:
        if spec == "float64" or spec == "f8" or spec == "double" or spec == "float":
            self.name = "float64"
            self.itemsize = 8
            self.kind = "f"
        elif spec == "int64" or spec == "i8" or spec == "long" or spec == "int" or spec == "int_":
            self.name = "int64"
            self.itemsize = 8
            self.kind = "i"
        elif spec == "float32" or spec == "f4" or spec == "single":
            self.name = "float32"
            self.itemsize = 4
            self.kind = "f"
        elif spec == "int32" or spec == "i4":
            self.name = "int32"
            self.itemsize = 4
            self.kind = "i"
        elif spec == "bool" or spec == "bool_" or spec == "?" or spec == "b1":
            self.name = "bool"
            self.itemsize = 1
            self.kind = "b"
        else:
            raise TypeError("data type '" + spec + "' not understood")

    def __str__(self) -> str:
        return self.name

    def __eq__(self, other: "dtype") -> bool:
        if isinstance(other, dtype):
            return self.name == other.name
        if isinstance(other, str):
            return self.name == other
        return False


float64 = dtype("float64")
float32 = dtype("float32")
int64 = dtype("int64")
int32 = dtype("int32")
bool_ = dtype("bool")


def dtype_of(x) -> dtype:
    """把 dtype / str / float / int / bool 说明转成 dtype 对象。"""
    if isinstance(x, dtype):
        return x
    if isinstance(x, str):
        return dtype(x)
    if isinstance(x, bool):
        return bool_
    if isinstance(x, int):
        return int64
    if isinstance(x, float):
        return float64
    raise TypeError("cannot interpret '" + str(x) + "' as a data type")


def scalar_to_float(value) -> float:
    """把任意受支持的 Python 标量归一成 float；返回值经函数签名收敛为 float ABI。"""
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, int):
        return value + 0.0
    if isinstance(value, float):
        return value
    raise TypeError("cannot convert scalar to float64")


def cast_value(v: float, dt: dtype) -> float:
    if dt.kind == "i":
        return float(int(v))
    if dt.kind == "b":
        if v != 0.0:
            return 1.0
        return 0.0
    return v


def scalar_out(v: float, dt: dtype):
    """按 dtype 返回 bool / int / float 标量。"""
    if dt.kind == "b":
        return v != 0.0
    if dt.kind == "i":
        return int(v)
    return v


def promote_dtypes(a: dtype, b: dtype) -> dtype:
    if a.name == "float64" or b.name == "float64":
        return float64
    if a.name == "float32" or b.name == "float32":
        return float32
    if a.name == "int64" or b.name == "int64":
        return int64
    if a.name == "int32" or b.name == "int32":
        return int32
    if a.name == "bool" and b.name == "bool":
        return bool_
    return float64


def fmt_ints(xs: list[int]) -> str:
    s = "("
    i = 0
    while i < len(xs):
        if i > 0:
            s += ", "
        s += str(xs[i])
        i += 1
    return s + ")"


def prod(xs: list[int]) -> int:
    r = 1
    i = 0
    while i < len(xs):
        r *= xs[i]
        i += 1
    return r


def reverse_ints(xs: list[int]) -> None:
    i = 0
    j = len(xs) - 1
    while i < j:
        t = xs[i]
        xs[i] = xs[j]
        xs[j] = t
        i += 1
        j -= 1


def strides_of(shape: list[int], itemsize: int) -> list[int]:
    n = len(shape)
    out: list[int] = []
    acc = itemsize
    i = n - 1
    while i >= 0:
        out.append(acc)
        acc *= shape[i]
        i -= 1
    reverse_ints(out)
    return out


def shape_tuple(x) -> list[int]:
    """把 int / list[int] / tuple / None 归一成形状列表（允许 -1 供 reshape 推断）。"""
    if isinstance(x, int):
        return [int(x)]
    if isinstance(x, list):
        out: list[int] = []
        i = 0
        while i < len(x):
            if not isinstance(x[i], int):
                raise TypeError("'int' object cannot be interpreted as an integer")
            out.append(int(x[i]))
            i += 1
        return out
    if isinstance(x, tuple):
        out2: list[int] = []
        i = 0
        while i < len(x):
            if not isinstance(x[i], int):
                raise TypeError("'int' object cannot be interpreted as an integer")
            out2.append(int(x[i]))
            i += 1
        return out2
    if x is None:
        return []
    raise TypeError("shape must be an int or a sequence of ints")


def normalize_axis(axis, ndim: int) -> int:
    ax = int(axis)
    if ax < 0:
        ax += ndim
    if ax < 0 or ax >= ndim:
        raise ValueError("axis " + str(axis) + " is out of bounds for array of dimension " + str(ndim))
    return ax


def shape_from_axes(axis, ndim: int) -> list[int]:
    if axis is None:
        return []
    if isinstance(axis, int):
        return [normalize_axis(axis, ndim)]
    if isinstance(axis, list):
        out: list[int] = []
        i = 0
        while i < len(axis):
            out.append(normalize_axis(axis[i], ndim))
            i += 1
        return out
    if isinstance(axis, tuple):
        out2: list[int] = []
        i = 0
        while i < len(axis):
            out2.append(normalize_axis(axis[i], ndim))
            i += 1
        return out2
    raise TypeError("axis must be None, an int or a sequence of ints")


def broadcast_shapes(a: list[int], b: list[int]) -> list[int]:
    na = len(a)
    nb = len(b)
    n = na if na > nb else nb
    pad_a = n - na
    pad_b = n - nb
    out: list[int] = []
    i = 0
    while i < n:
        da = 1
        if i >= pad_a:
            da = a[i - pad_a]
        db = 1
        if i >= pad_b:
            db = b[i - pad_b]
        if da == db or da == 1:
            out.append(db)
        elif db == 1:
            out.append(da)
        else:
            raise ValueError("operands could not be broadcast together with shapes " + fmt_ints(a) + " " + fmt_ints(b))
        i += 1
    return out


def broadcast_data(data: list[float], src: list[int], dst: list[int]) -> list[float]:
    """按 NumPy 广播规则把 C 序 src 数据展开成 dst 形状。"""
    n = len(dst)
    pad = n - len(src)
    stride: list[int] = []
    acc = 1
    i = n - 1
    while i >= 0:
        dim = 1
        if i >= pad:
            dim = src[i - pad]
        if dim == 1:
            stride.append(0)
        else:
            stride.append(acc)
            acc *= dim
        i -= 1
    reverse_ints(stride)
    total = prod(dst)
    out: list[float] = []
    i = 0
    while i < total:
        rem = i
        off = 0
        j = n - 1
        while j >= 0:
            coord = 0
            if dst[j] != 0:
                coord = rem % dst[j]
                rem = rem // dst[j]
            off += coord * stride[j]
            j -= 1
        out.append(data[off])
        i += 1
    return out
