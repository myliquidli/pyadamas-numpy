"""PyAdamas 上的 NumPy 兼容子集（纯 PyAdamas，无 C 胶水）。"""

import math
import _dtypes as _dt
from _dtypes import dtype
from _ndarray import ndarray, generic
from _creation import (array, asarray, asanyarray, zeros, ones, empty, full,
                       zeros_like, ones_like, empty_like, full_like,
                       arange, linspace, logspace, geomspace, eye, identity, copy)
from _reduce import (sum, prod, min, max, amax, amin, mean, var, std, argmin, argmax,
                     any, all, cumsum, cumprod, cumulative_sum, cumulative_prod)
from _shape import (reshape, transpose, swapaxes, moveaxis, flatten, ravel,
                    squeeze, expand_dims, concatenate, stack, vstack, hstack, clip,
                    flip, fliplr, flipud, roll, rot90, tile, repeat, pad, take, diff)
from _shape_ext import (atleast_1d, atleast_2d, atleast_3d, column_stack, row_stack,
                        dstack, broadcast_to, broadcast_shapes, array_split, split,
                        hsplit, vsplit, append, insert, delete, meshgrid, diagonal,
                        diagflat, tri, tril, triu, vander,
                        ascontiguousarray, asfortranarray, permute_dims, rollaxis,
                        broadcast_arrays, trim_zeros, resize, diag_indices,
                        tril_indices, triu_indices, indices, ravel_multi_index,
                        unravel_index, put, putmask, place, compress, extract,
                        select, choose, fill_diagonal, shape, ndim, size, isscalar,
                        isrealobj, iscomplexobj, unstack, dsplit, ix_)
from _ufunc import (absolute, fabs, sqrt, exp, log, log10, sin, cos, tan,
                    floor, ceil, negative, square, sign, reciprocal,
                    arcsin, arccos, arctan, sinh, cosh, tanh, round,
                    equal, not_equal, less, less_equal, greater, greater_equal,
                    isnan, isinf, isfinite,
                    add, subtract, multiply, divide, power, mod,
                    maximum, minimum, where,
                    remainder, fmod, logical_and, logical_or, logical_xor, logical_not,
                    arctan2, atan2, hypot, exp2, log2, log1p, trunc, rint,
                    deg2rad, rad2deg, signbit, positive, around,
                    cbrt, expm1, sinc, nan_to_num, isposinf, isneginf, isreal, iscomplex,
                    real, imag, conj, conjugate, angle, fix, floor_divide, true_divide,
                    float_power, copysign, nextafter, left_shift, right_shift,
                    bitwise_and, bitwise_or, bitwise_xor, bitwise_not, invert,
                    gcd, lcm, divmod, modf, frexp, ldexp,
                    arcsinh, asinh, arccosh, acosh, arctanh, atanh, fmax, fmin,
                    logaddexp, logaddexp2, heaviside, degrees, radians, pow,
                    bitwise_left_shift, bitwise_right_shift, bitwise_invert,
                    spacing, real_if_close)
from _linalg import (dot, matmul, inner, outer, trace, diag, norm, solve, inv, det,
                     qr, cholesky, lstsq, pinv, slogdet, vdot, matrix_transpose,
                     matrix_rank, multi_dot, eigh, eigvalsh, cond,
                     vecdot, tensordot, matrix_power, matvec, vecmat)
from _sort import (sort, argsort, searchsorted, unique, nonzero, argwhere, flatnonzero,
                   partition, argpartition, lexsort, isin, intersect1d, union1d,
                   setdiff1d, setxor1d, count_nonzero)
from _stats import (median, quantile, percentile, average, ptp, cov, corrcoef,
                    bincount, histogram, trapezoid, trapz, interp, digitize,
                    histogram_bin_edges)
from _nan import (nansum, nanprod, nanmin, nanmax, nanmean, nanvar, nanstd,
                  nanmedian, nanpercentile, nanquantile, nanargmin, nanargmax,
                  isclose, allclose, array_equal, array_equiv)
from _poly import (polyval, poly, polyfit, polyadd, polysub, polymul, polydiv,
                   polyder, polyint)
from _signal import convolve, correlate, cross, gradient, ediff1d
import _linalg as _la
import _random as _rnd
from _random import (seed, rand, randn, randint, uniform, normal, choice,
                     permutation, shuffle, permuted, standard_normal, exponential,
                     binomial, poisson, gamma, beta, random_sample, sample)


class linalg:
    """NumPy np.linalg 命名空间的门面。"""

    @classmethod
    def dot(cls, a, b) -> ndarray:
        return _la.dot(a, b)

    @classmethod
    def matmul(cls, a, b) -> ndarray:
        return _la.matmul(a, b)

    @classmethod
    def inner(cls, a, b) -> ndarray:
        return _la.inner(a, b)

    @classmethod
    def outer(cls, a, b) -> ndarray:
        return _la.outer(a, b)

    @classmethod
    def trace(cls, a, offset: int = 0, axis1: int = 0, axis2: int = 1, dtype=None) -> ndarray:
        return _la.trace(a, offset, axis1, axis2, dtype)

    @classmethod
    def diag(cls, v, k: int = 0) -> ndarray:
        return _la.diag(v, k)

    @classmethod
    def norm(cls, x, ord=None, axis=None, keepdims: bool = False) -> ndarray:
        return _la.norm(x, ord, axis, keepdims)

    @classmethod
    def solve(cls, a, b) -> ndarray:
        return _la.solve(a, b)

    @classmethod
    def inv(cls, a) -> ndarray:
        return _la.inv(a)

    @classmethod
    def det(cls, a) -> float:
        return _la.det(a)

    @classmethod
    def qr(cls, a, mode: str = "reduced") -> tuple:
        return _la.qr(a, mode)

    @classmethod
    def cholesky(cls, a, upper: bool = False) -> ndarray:
        return _la.cholesky(a, upper)

    @classmethod
    def lstsq(cls, a, b, rcond=None) -> tuple:
        return _la.lstsq(a, b, rcond)

    @classmethod
    def pinv(cls, a, rcond=None) -> ndarray:
        return _la.pinv(a, rcond)

    @classmethod
    def slogdet(cls, a) -> tuple:
        return _la.slogdet(a)

    @classmethod
    def vdot(cls, a, b) -> ndarray:
        return _la.vdot(a, b)

    @classmethod
    def matrix_transpose(cls, x) -> ndarray:
        return _la.matrix_transpose(x)

    @classmethod
    def matrix_rank(cls, M, tol=None, hermitian: bool = False) -> ndarray:
        return _la.matrix_rank(M, tol, hermitian)

    @classmethod
    def multi_dot(cls, arrays) -> ndarray:
        return _la.multi_dot(arrays)

    @classmethod
    def eigh(cls, a, UPLO: str = "L") -> tuple:
        return _la.eigh(a, UPLO)

    @classmethod
    def eigvalsh(cls, a, UPLO: str = "L") -> ndarray:
        return _la.eigvalsh(a, UPLO)

    @classmethod
    def cond(cls, x, p=None) -> float:
        return _la.cond(x, p)

    @classmethod
    def matrix_power(cls, a, n: int) -> ndarray:
        return _la.matrix_power(a, n)

    @classmethod
    def vecdot(cls, x1, x2, axis=-1) -> ndarray:
        return _la.vecdot(x1, x2, axis)

    @classmethod
    def matvec(cls, x1, x2) -> ndarray:
        return _la.matvec(x1, x2)

    @classmethod
    def vecmat(cls, x1, x2) -> ndarray:
        return _la.vecmat(x1, x2)


class random:
    """NumPy np.random 命名空间的门面；PRNG 为纯 PyAdamas xorshift64*。"""

    @classmethod
    def seed(cls, s=None) -> None:
        _rnd.seed(s)

    @classmethod
    def random(cls, size=None) -> float:
        return _rnd.random(size)

    @classmethod
    def rand(cls, *dims):
        return _rnd.rand(dims)

    @classmethod
    def randn(cls, *dims):
        return _rnd.randn(dims)

    @classmethod
    def randint(cls, low: int, high=None, size=None, dtype=None):
        return _rnd.randint(low, high, size, dtype)

    @classmethod
    def uniform(cls, low: float = 0.0, high: float = 1.0, size=None):
        return _rnd.uniform(low, high, size)

    @classmethod
    def normal(cls, loc: float = 0.0, scale: float = 1.0, size=None):
        return _rnd.normal(loc, scale, size)

    @classmethod
    def choice(cls, a, size=None, replace: bool = True, p=None):
        return _rnd.choice(a, size, replace, p)

    @classmethod
    def permutation(cls, x=None) -> ndarray:
        return _rnd.permutation(x)

    @classmethod
    def shuffle(cls, x) -> None:
        _rnd.shuffle(x)

    @classmethod
    def permuted(cls, x, axis=None, out=None) -> ndarray:
        return _rnd.permuted(x, axis, out)

    @classmethod
    def standard_normal(cls, size=None) -> ndarray:
        return _rnd.standard_normal(size)

    @classmethod
    def exponential(cls, scale: float = 1.0, size=None) -> ndarray:
        return _rnd.exponential(scale, size)

    @classmethod
    def binomial(cls, n: int, p: float, size=None) -> ndarray:
        return _rnd.binomial(n, p, size)

    @classmethod
    def poisson(cls, lam: float = 1.0, size=None) -> ndarray:
        return _rnd.poisson(lam, size)

    @classmethod
    def gamma(cls, shape: float, scale: float = 1.0, size=None) -> ndarray:
        return _rnd.gamma(shape, scale, size)

    @classmethod
    def beta(cls, a: float, b: float, size=None) -> ndarray:
        return _rnd.beta(a, b, size)

    @classmethod
    def random_sample(cls, size=None) -> ndarray:
        return _rnd.random_sample(size)

    @classmethod
    def sample(cls, size=None) -> ndarray:
        return _rnd.sample(size)


FLOAT64 = _dt.dtype("float64")
FLOAT32 = _dt.dtype("float32")
INT64 = _dt.dtype("int64")
INT32 = _dt.dtype("int32")
BOOL = _dt.dtype("bool")

float64 = FLOAT64
float32 = FLOAT32
int64 = INT64
int32 = INT32
bool_ = BOOL

pi = math.pi
e = math.e
inf = 1.0 / 0.0
nan = 0.0 / 0.0
