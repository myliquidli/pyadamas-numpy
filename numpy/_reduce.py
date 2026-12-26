"""规约与累积运算：sum/mean/min/max/prod/var/std/argmin/argmax/any/all/cumsum。"""

import _dtypes as _dt
from _ndarray import (ndarray, to_ndarray, _wrap0, _reduce_impl, _mean_impl,
                      _var_impl, _std_impl, _argreduce_impl, _cumulative_impl)


def _nd(x) -> ndarray:
    return to_ndarray(x)


def sum(a, axis=None, keepdims: bool = False, dtype=None, out=None, initial=None):
    return _wrap0(_reduce_impl(_nd(a), 0, axis, keepdims, dtype))


def prod(a, axis=None, keepdims: bool = False, dtype=None, out=None, initial=None):
    return _wrap0(_reduce_impl(_nd(a), 1, axis, keepdims, dtype))


def min(a, axis=None, keepdims: bool = False, out=None, initial=None, where=None):
    return _wrap0(_reduce_impl(_nd(a), 2, axis, keepdims, None))


def max(a, axis=None, keepdims: bool = False, out=None, initial=None, where=None):
    return _wrap0(_reduce_impl(_nd(a), 3, axis, keepdims, None))


def any(a, axis=None, out=None, keepdims: bool = False, where=None):
    return _wrap0(_reduce_impl(_nd(a), 4, axis, keepdims, None))


def all(a, axis=None, out=None, keepdims: bool = False, where=None):
    return _wrap0(_reduce_impl(_nd(a), 5, axis, keepdims, None))


def mean(a, axis=None, keepdims: bool = False, dtype=None, out=None):
    return _wrap0(_mean_impl(_nd(a), axis, keepdims, dtype))


def var(a, axis=None, dtype=None, ddof: int = 0, keepdims: bool = False, out=None):
    return _wrap0(_var_impl(_nd(a), axis, dtype, ddof, keepdims))


def std(a, axis=None, dtype=None, ddof: int = 0, keepdims: bool = False, out=None):
    return _wrap0(_std_impl(_nd(a), axis, dtype, ddof, keepdims))


def argmin(a, axis=None, out=None, keepdims: bool = False):
    return _wrap0(_argreduce_impl(_nd(a), 0, axis, keepdims))


def argmax(a, axis=None, out=None, keepdims: bool = False):
    return _wrap0(_argreduce_impl(_nd(a), 1, axis, keepdims))


def cumsum(a, axis=None, dtype=None, out=None) -> ndarray:
    return _cumulative_impl(_nd(a), 0, axis, dtype)


def cumprod(a, axis=None, dtype=None, out=None) -> ndarray:
    return _cumulative_impl(_nd(a), 1, axis, dtype)


def amax(a, axis=None, keepdims: bool = False, out=None, initial=None, where=None) -> ndarray:
    return _wrap0(_reduce_impl(_nd(a), 3, axis, keepdims, None))


def amin(a, axis=None, keepdims: bool = False, out=None, initial=None, where=None) -> ndarray:
    return _wrap0(_reduce_impl(_nd(a), 2, axis, keepdims, None))


def cumulative_sum(a, axis=None, dtype=None, out=None) -> ndarray:
    return cumsum(a, axis, dtype, out)


def cumulative_prod(a, axis=None, dtype=None, out=None) -> ndarray:
    return cumprod(a, axis, dtype, out)
