"""伪随机数：NumPy random 调用签名兼容，纯 PyAdamas xorshift64* 引擎。"""

import math
import _dtypes as _dt
from _ndarray import ndarray
import _creation as _cr

FLOAT64 = _dt.dtype("float64")
FLOAT32 = _dt.dtype("float32")
INT64 = _dt.dtype("int64")
INT32 = _dt.dtype("int32")
BOOL = _dt.dtype("bool")



_state: int = 88172645463325252


def seed(s=None) -> None:
    global _state
    if s is None:
        _state = 88172645463325252
    else:
        v = int(s)
        if v < 1:
            v = 1
        _state = v


def _next_u64() -> int:
    global _state
    x = _state
    x = x ^ ((x << 13) & 0x7FFFFFFFFFFFFFFF)
    x = x ^ (x >> 7)
    x = x ^ ((x << 17) & 0x7FFFFFFFFFFFFFFF)
    x = x & 0x7FFFFFFFFFFFFFFF
    if x == 0:
        x = 88172645463325252
    _state = x
    return x


def _next_f64() -> float:
    return (_next_u64() % 9007199254740992) / 9007199254740992.0


def random(size=None) -> float:
    return _next_f64()


def rand(dims=None) -> ndarray:
    sh: list[int] = []
    if dims is not None:
        sh = _dt.shape_tuple(dims)
    if len(sh) == 0:
        return ndarray([_next_f64()], [], FLOAT64)
    n = _dt.prod(sh)
    out: list[float] = []
    i = 0
    while i < n:
        out.append(_next_f64())
        i += 1
    return ndarray(out, sh, FLOAT64)


def uniform(low: float = 0.0, high: float = 1.0, size=None) -> ndarray:
    if size is None:
        return ndarray([low + (high - low) * _next_f64()], [], FLOAT64)
    sh = _dt.shape_tuple(size)
    n = _dt.prod(sh)
    out: list[float] = []
    i = 0
    while i < n:
        out.append(low + (high - low) * _next_f64())
        i += 1
    return ndarray(out, sh, FLOAT64)


def randint(low: int, high=None, size=None, dtype=None) -> ndarray:
    lo = 0
    hi = int(low)
    if high is not None:
        lo = int(low)
        hi = int(high)
    if hi <= lo:
        raise ValueError("high <= low")
    span = hi - lo
    sh: list[int] = [] if size is None else _dt.shape_tuple(size)
    n = _dt.prod(sh)
    out: list[float] = []
    i = 0
    while i < n:
        out.append(float(lo + int(_next_u64() % span)))
        i += 1
    dt = INT64 if dtype is None else _dt.dtype_of(dtype)
    return ndarray(out, sh, dt)


def normal(loc: float = 0.0, scale: float = 1.0, size=None) -> ndarray:
    sh: list[int] = [] if size is None else _dt.shape_tuple(size)
    n = _dt.prod(sh)
    out: list[float] = []
    i = 0
    while i < n:
        u1 = _next_f64()
        if u1 == 0.0:
            u1 = 1e-16
        u2 = _next_f64()
        z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
        out.append(loc + scale * z)
        i += 1
    return ndarray(out, sh, FLOAT64)


def randn(dims=None) -> ndarray:
    sh: list[int] = []
    if dims is not None:
        sh = _dt.shape_tuple(dims)
    return normal(0.0, 1.0, sh)


def choice(a, size=None, replace: bool = True, p=None) -> ndarray:
    x = _cr.array(a).ravel()
    n = x.shape[0]
    if n == 0:
        raise ValueError("a must be non-empty")
    sh: list[int] = [] if size is None else _dt.shape_tuple(size)
    if not replace and _dt.prod(sh) > n:
        raise ValueError("Cannot take a larger sample than population when replace=False")
    total = _dt.prod(sh)
    out: list[float] = []
    i = 0
    while i < total:
        out.append(x.data[int(_next_u64() % n)])
        i += 1
    return ndarray(out, sh, x.dtype)


def _perm(n: int) -> list[int]:
    arr: list[int] = []
    i = 0
    while i < n:
        arr.append(i)
        i += 1
    i = n - 1
    while i > 0:
        j = int(_next_u64() % (i + 1))
        t = arr[i]
        arr[i] = arr[j]
        arr[j] = t
        i -= 1
    return arr


def permutation(x=None) -> ndarray:
    if isinstance(x, int):
        n = int(x)
        p = _perm(n)
        out: list[float] = []
        i = 0
        while i < n:
            out.append(float(p[i]))
            i += 1
        return ndarray(out, [n], INT64)
    arr = _cr.array(x).ravel()
    p = _perm(arr.size)
    out2: list[float] = []
    i = 0
    while i < arr.size:
        out2.append(arr.data[p[i]])
        i += 1
    return ndarray(out2, [arr.size], arr.dtype)


def shuffle(x: ndarray) -> None:
    if isinstance(x, ndarray):
        n = x.size
        i = n - 1
        while i > 0:
            j = int(_next_u64() % (i + 1))
            t = x.data[i]
            x.data[i] = x.data[j]
            x.data[j] = t
            i -= 1
        return
    raise TypeError("shuffle only supports ndarray")


def permuted(x: ndarray, axis=None, out=None) -> ndarray:
    return permutation(x)


def _randn1() -> float:
    u1 = _next_f64()
    if u1 == 0.0:
        u1 = 1e-16
    u2 = _next_f64()
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def standard_normal(size=None) -> ndarray:
    sh: list[int] = [] if size is None else _dt.shape_tuple(size)
    n = _dt.prod(sh)
    out: list[float] = []
    i = 0
    while i < n:
        out.append(_randn1())
        i += 1
    return ndarray(out, sh, FLOAT64)


def exponential(scale: float = 1.0, size=None) -> ndarray:
    sh: list[int] = [] if size is None else _dt.shape_tuple(size)
    n = _dt.prod(sh)
    out: list[float] = []
    i = 0
    while i < n:
        u = 1.0 - _next_f64()
        if u <= 0.0:
            u = 1e-16
        out.append(-scale * math.log(u))
        i += 1
    return ndarray(out, sh, FLOAT64)


def binomial(n: int, p: float, size=None) -> ndarray:
    sh: list[int] = [] if size is None else _dt.shape_tuple(size)
    total = _dt.prod(sh)
    nn = int(n)
    out: list[float] = []
    i = 0
    while i < total:
        succ = 0
        t = 0
        while t < nn:
            if _next_f64() < p:
                succ += 1
            t += 1
        out.append(float(succ))
        i += 1
    return ndarray(out, sh, INT64)


def poisson(lam: float = 1.0, size=None) -> ndarray:
    sh: list[int] = [] if size is None else _dt.shape_tuple(size)
    total = _dt.prod(sh)
    out: list[float] = []
    i = 0
    while i < total:
        L = math.exp(-lam)
        k = 0
        p = 1.0
        done = False
        while not done:
            k += 1
            p = p * _next_f64()
            if p <= L:
                done = True
        out.append(float(k - 1))
        i += 1
    return ndarray(out, sh, INT64)


def _gamma1(shape: float) -> float:
    if shape < 1.0:
        u = _next_f64()
        if u == 0.0:
            u = 1e-16
        return _gamma1(shape + 1.0) * (u ** (1.0 / shape))
    d = shape - 0.3333333333333333
    c = 1.0 / math.sqrt(9.0 * d)
    while True:
        x = _randn1()
        v = 1.0 + c * x
        if v <= 0.0:
            continue
        v = v * v * v
        u = _next_f64()
        if u < 1.0 - 0.0331 * x * x * x * x:
            return d * v
        if math.log(u) < 0.5 * x * x + d * (1.0 - v + math.log(v)):
            return d * v


def gamma(shape: float, scale: float = 1.0, size=None) -> ndarray:
    sh: list[int] = [] if size is None else _dt.shape_tuple(size)
    total = _dt.prod(sh)
    out: list[float] = []
    i = 0
    while i < total:
        out.append(_gamma1(shape) * scale)
        i += 1
    return ndarray(out, sh, FLOAT64)


def beta(a: float, b: float, size=None) -> ndarray:
    sh: list[int] = [] if size is None else _dt.shape_tuple(size)
    total = _dt.prod(sh)
    out: list[float] = []
    i = 0
    while i < total:
        x = _gamma1(a)
        y = _gamma1(b)
        out.append(x / (x + y))
        i += 1
    return ndarray(out, sh, FLOAT64)


def random_sample(size=None) -> ndarray:
    sh: list[int] = [] if size is None else _dt.shape_tuple(size)
    n = _dt.prod(sh)
    out: list[float] = []
    i = 0
    while i < n:
        out.append(_next_f64())
        i += 1
    return ndarray(out, sh, FLOAT64)


def sample(size=None) -> ndarray:
    return random_sample(size)
