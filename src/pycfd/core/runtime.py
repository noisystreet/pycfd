"""`Runtime`：dtype 与 device 的唯一来源（docs/DATA_MODEL.md §3）。

铁律：浮点张量一律经 ``Runtime.tensor()`` 构造。代码里不得出现
``torch.set_default_dtype(...)`` 这类全局默认值，也不得在函数内部偷偷 ``.to(...)``。
好处是「换精度 / 换设备」只需要换一个对象，不必去每个函数里找隐式默认。

本模块是**唯一**允许出现默认 dtype/device 的地方（``DEFAULT_RUNTIME``）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import torch

#: 契约允许的浮点精度。f32 是显式开启的加速档，不是默认值（AGENTS.md §2.4）。
ALLOWED_DTYPES: Final = (torch.float64, torch.float32)

#: 契约允许的设备类型。
ALLOWED_DEVICE_TYPES: Final = ("cpu", "cuda")

#: 算例 TOML 里的 dtype 名字到 torch.dtype 的映射（docs/CASE_FORMAT.md §3）。
_DTYPE_BY_NAME: Final[dict[str, torch.dtype]] = {
    "float64": torch.float64,
    "float32": torch.float32,
}


def _format_dtypes() -> str:
    """把允许的 dtype 拼成人类可读列表，供报错消息使用。"""
    return " / ".join(repr(dtype) for dtype in ALLOWED_DTYPES)


@dataclass(frozen=True, slots=True)
class Runtime:
    """精度与设备的显式组合。

    校验放在构造时完成：非法 dtype/device 不允许进入求解流程，避免错误在
    时间步内以「某处静默降低精度」的形式出现。

    字段始终是已规范化的 ``torch`` 对象。算例 TOML 里写的是字符串
    （``"cpu"`` / ``"cuda:0"`` / ``"float64"``），解析集中在 :meth:`from_spec`：
    这样字段类型保持精确，而不是被得成 ``torch.device | str`` 而让每个
    访问 ``.type`` 的地方都丢失类型信息。

    Raises:
        ValueError: ``dtype`` 不是 float64/float32，或 ``device`` 类型不在
            cpu/cuda 之内。
    """

    dtype: torch.dtype
    device: torch.device

    def __post_init__(self) -> None:
        if self.dtype not in ALLOWED_DTYPES:
            raise ValueError(f"dtype 只允许 {_format_dtypes()}，收到 {self.dtype!r}")
        if self.device.type not in ALLOWED_DEVICE_TYPES:
            allowed = " / ".join(ALLOWED_DEVICE_TYPES)
            raise ValueError(f"device 只允许 {allowed}，收到 {self.device!r}")

    @classmethod
    def from_spec(cls, dtype: str, device: str) -> Runtime:
        """从算例里的字符串构造（docs/CASE_FORMAT.md §3 的 ``[compute]`` 段）。

        Args:
            dtype: ``"float64"`` 或 ``"float32"``。
            device: ``"cpu"`` / ``"cuda"`` / ``"cuda:N"``。

        Raises:
            ValueError: dtype 名字不在允许集合内，或 device 字符串无法解析。
        """
        resolved = _DTYPE_BY_NAME.get(dtype)
        if resolved is None:
            allowed = " / ".join(_DTYPE_BY_NAME)
            raise ValueError(f"dtype 只允许 {allowed}，收到 {dtype!r}")
        try:
            parsed_device = torch.device(device)
        except (RuntimeError, ValueError) as exc:
            raise ValueError(f"无法解析 device {device!r}：{exc}") from exc
        return cls(dtype=resolved, device=parsed_device)

    def tensor(self, data: object, *, dtype: torch.dtype | None = None) -> torch.Tensor:
        """构造张量的唯一入口：统一 dtype/device，并保证 C 连续。

        dtype 的推导规则（docs/DATA_MODEL.md §3）：

        - 显式传入 ``dtype`` 时以它为准；
        - 布尔输入保持 ``bool``（边界面掩码依赖它，不能被转成整数）；
        - 浮点输入用 ``self.dtype``；
        - 其余（整数）一律 ``int64`` —— 索引与拓扑不受浮点精度影响。

        Args:
            data: 任意可被 ``torch.as_tensor`` 接受的数据（列表、ndarray、Tensor）。
            dtype: 显式覆盖精度；通常留空。

        Returns:
            位于 ``self.device``、dtype 按上述规则确定、C 连续的新张量。
        """
        source = torch.as_tensor(data)
        target = self._resolve_dtype(source, dtype)
        if not isinstance(data, torch.Tensor):
            # as_tensor 对 list / Python float 按 torch 默认 dtype（float32）推断，
            # 再 .to(float64) 精度已经永久丢失：0.7071067811865475 → 0.7071067690849304。
            # 因此对非张量输入直接用目标 dtype 构造，不让它先过一趟 f32。
            source = torch.as_tensor(data, dtype=target)
        return source.to(dtype=target, device=self.device).contiguous()

    def _resolve_dtype(self, source: torch.Tensor, dtype: torch.dtype | None) -> torch.dtype:
        """按契约推导目标 dtype（见 ``tensor`` 的说明）。"""
        if dtype is not None:
            return dtype
        if source.dtype == torch.bool:
            return torch.bool
        if source.is_floating_point():
            return self.dtype
        return torch.int64


#: 默认组合：cpu + float64。精度优先于速度，f32 需显式开启（docs/DATA_MODEL.md §7.2）。
DEFAULT_RUNTIME: Final = Runtime(dtype=torch.float64, device=torch.device("cpu"))
