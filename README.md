# PyAdamas NumPy

面向 [PyAdamas](https://pyadamas.orionarm.top) 的 NumPy 兼容子集。全部代码使用 PyAdamas 源码实现，不依赖 C 扩展，也不依赖 CPython 运行时。

## 覆盖范围

- `ndarray` 与 `dtype` 基础类型、步长、形状与广播
- 数组创建：`array`、`zeros`、`ones`、`arange`、`linspace`、`eye` 等
- 形状变换与拼接：`reshape`、`transpose`、`concatenate`、`stack`、`split`、`pad` 等
- ufunc 与数学函数：`sqrt`、`exp`、`log`、三角函数、比较与位运算等
- 线性代数：`dot`、`matmul`、`solve`、`inv`、`det`、`qr`、`cholesky`、`eigh` 等
- 排序与集合：`sort`、`argsort`、`unique`、`searchsorted`、`nonzero` 等
- 统计与直方图：`mean`、`var`、`std`、`median`、`quantile`、`histogram` 等
- NaN 处理：`nansum`、`nanmean`、`nanstd`、`isclose`、`allclose` 等
- 多项式、信号处理与随机数模块

## 目录结构

```text
numpy/
  __init__.py      公开 API 汇总
  _ndarray.py      数组对象
  _dtypes.py       类型系统
  _creation.py     数组创建
  _shape.py        形状变换
  _shape_ext.py    扩展形状操作
  _ufunc.py        逐元素运算
  _reduce.py       规约操作
  _linalg.py       线性代数
  _sort.py         排序与集合
  _stats.py        统计
  _nan.py          NaN 处理
  _poly.py         多项式
  _signal.py       信号处理
  _random.py       随机数
  _format.py       格式化
pyadamas.toml      包清单
pyadamas.lock      锁文件
test_numpy.py      与 CPython NumPy 对拍的测试脚本
```

## 运行验证

需要先安装 PyAdamas 编译器。仓库已提交 `pyadamas.toml` 与 `pyadamas.lock`，在仓库根目录直接运行：

```bash
pyadamas run test_numpy.py
```

修改 `pyadamas.toml` 后需要重新执行 `pyadamas resolve` 更新锁文件。清单通过 `[modules]` 声明提供 `numpy` 模块，其他项目将其作为 git 依赖引入后可以直接 `import numpy`。脚本会在 CPython 与 PyAdamas 两个环境下分别运行，输出需逐行一致；随机数部分只比较形状。

## 已知边界

本项目覆盖常用科学计算子集，不是完整的 NumPy 实现。行为以 PyAdamas 的静态类型规则为准，与 CPython 的动态语义存在差异；具体支持范围以 `test_numpy.py` 和仓库实际代码为准。

## 许可证

MIT，详见 [LICENSE](LICENSE)。
