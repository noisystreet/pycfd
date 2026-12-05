"""网格几何的 f32 / f64 一致性（AGENTS.md §2.4 的后端矩阵用例）。

为什么需要这组断言
------------------
``cell_centroid_from_faces`` 用「以坐标原点为锥顶」的散度公式累加形心：

    单项   |x|·A      ≈ 6e-08
    合成   V·C        ≈ 5e-13        ⇒ 相消约 5e3 倍

float32 的相对精度是 1.2e-07，经这一次相消后放大的绝对误差可达 ``~1e-04``。
对尺寸 ``~1e-04`` 的单元来说，这意味着**形心误差与单元本身同量级**：

- ``|d|``（形心连线长度）可以差出数倍，``d̂`` 方向随之翻转；
- 非正交修正项、LSQ 梯度权重全部建立在 ``d̂`` 上，因此全部失效。

所以几何（面几何 + 体积 + 形心）**一律在 f64 下算完再降到目标精度**。
本文件把这条约定钉成断言，避免后人「优化」成直接用目标精度的 ``faces``。
"""

from __future__ import annotations

import torch

from pycfd.core.runtime import Runtime
from pycfd.mesh.loaders import build_structured

F64 = Runtime.from_spec("float64", "cpu")
F32 = Runtime.from_spec("float32", "cpu")


def _relative(a: torch.Tensor, b: torch.Tensor) -> float:
    """两套几何量的最大相对差（按逐分量比较，分母取 f64 参考值）。"""
    a64 = a.to(torch.float64)
    b64 = b.to(torch.float64)
    scale = b64.abs().amax().clamp_min(torch.finfo(torch.float64).tiny)
    return float((a64 - b64).abs().amax() / scale)


def test_face_geometry_matches_between_dtypes() -> None:
    """面面积 / 法向 / 面心在 f32 与 f64 间一致（相对差 < 1e-6）。"""
    shape = (4, 3, 2)
    bounds = ((0.0, 1.0), (0.0, 0.5), (0.0, 0.25))
    m64 = build_structured(shape, bounds, F64)
    m32 = build_structured(shape, bounds, F32)

    assert _relative(m32.faces.area, m64.faces.area) < 1e-6
    assert _relative(m32.faces.normal, m64.faces.normal) < 1e-6
    assert _relative(m32.faces.center, m64.faces.center) < 1e-6


def test_cell_geometry_matches_between_dtypes() -> None:
    """体积 / 形心在 f32 与 f64 间一致（相对差 < 1e-6）。

    这是本文件的**核心断言**。配置必须让坐标远离原点：

        相消比 ≈ |x| / 单元尺度

    原点附近的网格这个比值只有 ~7e2，旧路径误差也就 2e-4（相对单元尺度），
    测不出问题。真实 CGNS 单元坐标 ~0.16、尺度 ~1e-4（比值 ~1.6e3），旧路径
    形心误差达单元尺度的 5% —— 足以让 ``|d|`` 差数倍。这里用同一比值。

    修复前该用例的 ``center`` 相对差约 ``3e-5``，修复后 ``~3e-8``（f32 表示极限）。
    """
    shape = (4, 3, 2)
    bounds = ((0.1573, 0.1573 + 4e-4), (0.0, 3e-4), (0.0, 2e-4))
    m64 = build_structured(shape, bounds, F64)
    m32 = build_structured(shape, bounds, F32)

    assert _relative(m32.cells.volume, m64.cells.volume) < 1e-6
    assert _relative(m32.cells.center, m64.cells.center) < 1e-6


def test_thin_cells_centroid_stays_accurate_in_f32() -> None:
    """远原点 + 薄单元（最坏情形）：f32 形心仍达 f32 表示极限。

    薄单元体积小、坐标不算小，是相消最严重的情形 —— 正是实际 CGNS 网格里
    毁掉 ``|d|`` 的那类单元。2x2x2 的解析形心 x ∈ {0.15735, 0.15745}。
    """
    bounds = ((0.1573, 0.1573 + 2e-4), (0.0, 2e-4), (0.0, 2e-4))
    m32 = build_structured((2, 2, 2), bounds, F32)
    m64 = build_structured((2, 2, 2), bounds, F64)

    # 解析形心落在各自半区中心上（f32 表示极限内）
    got_x = sorted({round(float(v), 6) for v in m32.cells.center[:, 0]})
    assert got_x == [0.15735, 0.15745]

    # 与 f64 参考的相对差应远小于 1e-6。
    # 修复前这里约 3e-5 —— 形心差出单元尺度的 5%，``|d|`` 随之失真。
    assert _relative(m32.cells.center, m64.cells.center) < 1e-6


def test_centroid_dtype_follows_runtime() -> None:
    """体积/形心内部按 f64 算，但产出仍遵守 runtime 的 dtype 契约。"""
    m32 = build_structured((2, 2, 2), ((0.0, 1.0),) * 3, F32)
    assert m32.cells.center.dtype is torch.float32
    assert m32.cells.volume.dtype is torch.float32

    m64 = build_structured((2, 2, 2), ((0.0, 1.0),) * 3, F64)
    assert m64.cells.center.dtype is torch.float64
    assert m64.cells.volume.dtype is torch.float64


def test_total_volume_matches_analytic_in_both_dtypes() -> None:
    """总体积等于解析值：相消若失控，这里会第一个暴露。"""
    bounds = ((0.0, 2.0), (0.0, 0.5), (0.0, 0.25))
    expected = 2.0 * 0.5 * 0.25

    for rt in (F32, F64):
        mesh = build_structured((3, 2, 2), bounds, rt)
        total = float(mesh.cells.volume.sum())
        assert abs(total - expected) / expected < 1e-6
