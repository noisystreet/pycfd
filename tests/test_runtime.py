"""`Runtime` 契约测试（docs/DATA_MODEL.md §3、§7.3）。

重点覆盖三类容易静默出错的行为：整数被误降为浮点、bool 掩码被整数化、
输出未保证 C 连续。
"""

from __future__ import annotations

import dataclasses

import pytest
import torch

from pycfd.core.runtime import ALLOWED_DTYPES, DEFAULT_RUNTIME, Runtime


def _runtime(dtype: torch.dtype = torch.float64, device: str = "cpu") -> Runtime:
    """构造测试用 Runtime（device 用字符串书写更贴近调用方习惯）。"""
    return Runtime(dtype=dtype, device=torch.device(device))


def test_default_runtime_is_cpu_float64() -> None:
    """默认组合必须是 cpu + float64（精度优先，f32 需显式开启）。"""
    assert DEFAULT_RUNTIME.dtype is torch.float64
    assert DEFAULT_RUNTIME.device.type == "cpu"


def test_allowed_dtypes_are_exactly_f64_and_f32() -> None:
    """契约只允许两种浮点精度，多一个都算违约。"""
    assert set(ALLOWED_DTYPES) == {torch.float64, torch.float32}


def test_float_input_uses_runtime_dtype() -> None:
    """浮点输入按 Runtime.dtype 落地：f32 运行时得到 f32。"""
    tensor = _runtime(torch.float32).tensor([1.0, 2.0, 3.0])
    assert tensor.dtype is torch.float32


def test_float_input_defaults_to_float64() -> None:
    """默认运行时的浮点输入是 f64，不受 torch 全局默认影响。"""
    assert DEFAULT_RUNTIME.tensor([1.0, 2.0]).dtype is torch.float64


def test_integer_input_stays_int64_even_on_float32_runtime() -> None:
    """整数输入恒为 int64 —— 索引精度不得随浮点档位变化。"""
    tensor = _runtime(torch.float32).tensor([0, 1, 2])
    assert tensor.dtype is torch.int64


def test_bool_input_stays_bool() -> None:
    """bool 输入保持 bool：边界掩码依赖它，转成整数会破坏语义。"""
    assert DEFAULT_RUNTIME.tensor([True, False, True]).dtype is torch.bool


def test_explicit_dtype_overrides_runtime() -> None:
    """显式 dtype 优先，用于确有必要的单点覆盖。"""
    tensor = DEFAULT_RUNTIME.tensor([1.0, 2.0], dtype=torch.float32)
    assert tensor.dtype is torch.float32


def test_non_contiguous_input_is_made_contiguous() -> None:
    """转置后的非连续张量必须被规整为 C 连续。

    SoA 布局与 index_add_ 的性能契约都依赖 C 连续（docs/DATA_MODEL.md §1）。
    """
    transposed = torch.arange(12, dtype=torch.float64).reshape(3, 4).t()
    assert not transposed.is_contiguous()
    assert DEFAULT_RUNTIME.tensor(transposed).is_contiguous()


def test_preserves_shape_and_values() -> None:
    """构造过程不得改变形状与数值。"""
    source = [1.0, -2.5, 3.25]
    tensor = DEFAULT_RUNTIME.tensor(source)
    assert tuple(tensor.shape) == (3,)
    assert torch.equal(tensor, torch.tensor(source, dtype=torch.float64))


@pytest.mark.parametrize("bad_dtype", [torch.float16, torch.bfloat16, torch.int32])
def test_rejects_dtype_outside_contract(bad_dtype: torch.dtype) -> None:
    """契约外的 dtype 必须在构造时被拒绝，不能溜进求解流程。"""
    with pytest.raises(ValueError, match="dtype 只允许"):
        Runtime(dtype=bad_dtype, device=torch.device("cpu"))


def test_rejects_unsupported_device_type() -> None:
    """非 cpu/cuda 的设备类型直接拒绝。"""
    with pytest.raises(ValueError, match="device 只允许"):
        Runtime(dtype=torch.float64, device=torch.device("meta"))


def test_from_spec_parses_case_strings() -> None:
    """算例里的字符串经 from_spec 解析为规范化对象。"""
    runtime = Runtime.from_spec("float32", "cpu")
    assert runtime.dtype is torch.float32
    assert runtime.device.type == "cpu"


def test_from_spec_accepts_indexed_cuda_device() -> None:
    """``cuda:N`` 写法要保留序号，不能丢成笼统的 cuda。"""
    runtime = Runtime.from_spec("float64", "cuda:1")
    assert runtime.device.type == "cuda"
    assert runtime.device.index == 1


def test_from_spec_rejects_unknown_dtype_name() -> None:
    """dtype 名字不在契约内时，报错要列出合法取值。"""
    with pytest.raises(ValueError, match="dtype 只允许"):
        Runtime.from_spec("float16", "cpu")


def test_from_spec_rejects_unparsable_device() -> None:
    """无法解析的设备字符串必须当场报 ValueError，不能让错误延后爆发。"""
    with pytest.raises(ValueError, match="无法解析 device"):
        Runtime.from_spec("float64", "not-a-real-device")


def test_runtime_is_frozen() -> None:
    """Runtime 不可变：改 dtype 只能新建对象，避免运行中被中途改档。"""
    with pytest.raises(dataclasses.FrozenInstanceError):
        DEFAULT_RUNTIME.dtype = torch.float32  # type: ignore[misc]


@pytest.mark.gpu
def test_cuda_runtime_places_tensor_on_device() -> None:
    """CUDA 运行时把张量真正放到显存（默认 just test 会跳过本用例）。"""
    if not torch.cuda.is_available():
        pytest.skip("当前环境无 CUDA 设备")
    tensor = Runtime(dtype=torch.float32, device=torch.device("cuda:0")).tensor([1.0, 2.0])
    assert tensor.device.type == "cuda"
    assert tensor.dtype is torch.float32
