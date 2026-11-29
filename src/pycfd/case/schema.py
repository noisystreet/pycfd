"""算例配置容器（docs/CASE_FORMAT.md）。

解析结果一律用 frozen dataclass 表达，**不向下游传 dict**：`mesh/` 与 `solver/`
不该知道 TOML 长什么样（AGENTS §2.2 的「模块边界只传冻结容器」）。

这些容器只承载**配置**，不承载状态。张量在 :mod:`pycfd.case.build` 里由
``Runtime`` 按目标 dtype/device 创建。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pycfd.mesh.boundary import BoundaryKind


@dataclass(frozen=True, slots=True)
class ComputeConfig:
    """``[compute]`` —— 精度与设备。"""

    device: str = "cpu"
    dtype: str = "float64"


@dataclass(frozen=True, slots=True)
class MeshConfig:
    """``[mesh]`` —— 网格来源。

    ``kind == "structured"`` 时用 ``shape`` / ``bounds``；``kind == "file"`` 时用
    ``path`` / ``format``。
    """

    kind: str
    dim: int
    shape: tuple[int, ...]
    bounds: tuple[tuple[float, float], ...]
    path: Path | None = None
    format: str = "auto"
    #: 长度缩放因子，仅 ``kind = "file"`` 生效。建模单位不是米时用它换算
    #: （mm → m 写 ``0.001``）。
    scale: float = 1.0


@dataclass(frozen=True, slots=True)
class PhysicsConfig:
    """``[physics]`` —— 物性与 EOS。"""

    model: str = "euler"
    gamma: float = 1.4
    gas_constant: float = 287.0
    mu: float | None = None
    prandtl: float = 0.72


@dataclass(frozen=True, slots=True)
class StateSpec:
    """一个原始量状态：``rho, u, v, w, p``。

    只接受原始量，不接受守恒量 —— 用户写错分量的概率远低于写错 ``rho*E``
    的换算（CASE_FORMAT §6）。
    """

    rho: float
    u: float
    v: float
    w: float
    p: float


@dataclass(frozen=True, slots=True)
class InitialConfig:
    """``[initial]`` —— 初场。"""

    kind: str
    uniform: StateSpec | None = None
    left: StateSpec | None = None
    right: StateSpec | None = None
    split: float | None = None
    path: Path | None = None


@dataclass(frozen=True, slots=True)
class BoundarySpec:
    """一个 ``[boundary.<name>]`` 段。"""

    name: str
    kind: BoundaryKind
    state: StateSpec | None = None
    pressure: float | None = None
    pair: str | None = None


@dataclass(frozen=True, slots=True)
class FreestreamConfig:
    """``[freestream]`` —— 决定是否做无量纲归一化（CASE_FORMAT §5.2）。"""

    mach: float
    pressure: float
    temperature: float


@dataclass(frozen=True, slots=True)
class TimeConfig:
    """``[time]`` —— 时间推进。

    Note:
        ``t_end`` 与 ``max_steps`` 至少给一个，这是**配置层的不变量**，由
        ``__post_init__`` 在构造期强制。类型上两者都是 ``float | None``
        （确实可能缺一个），所以下游取用时仍要用 ``assert ... is not None``
        做类型收窄 —— 不变量能保证断言不会失败，但类型检查器读不懂它。
    """

    scheme: str
    cfl: float
    t_end: float | None = None
    max_steps: int | None = None
    residual_tol: float = 1e-8
    output_interval: int = 100

    def __post_init__(self) -> None:
        if self.t_end is None and self.max_steps is None:
            raise ValueError("t_end 与 max_steps 至少给一个，当前两者均为 None")


@dataclass(frozen=True, slots=True)
class NumericsConfig:
    """``[numerics]`` —— 空间离散。"""

    flux: str = "hllc"
    reconstruction: str = "first_order"
    limiter: str = "minmod"
    #: 非结构网格的梯度格式（``green_gauss`` 默认 / ``lsq``）。结构化网格走逐轴差分，
    #: 不使用本字段 —— 显式给出时 `parse.py` 会直接报错。
    gradient: str = "green_gauss"


@dataclass(frozen=True, slots=True)
class OutputConfig:
    """``[output]`` —— 输出。"""

    dir: Path
    format: str = "vts"
    fields: tuple[str, ...] = ("rho", "u", "p")
    residual_csv: bool = True
    pvd: bool = True
    #: 每隔多少步输出一次场快照；``None`` 表示只在末态输出。
    #: 与 ``format`` 配合：``vts`` 只对结构化网格有效，``vtu`` 需要网格保留原始几何。
    every: int | None = None


@dataclass(frozen=True, slots=True)
class Case:
    """一个已校验的算例。

    Attributes:
        name: 算例名，仅用于日志与输出目录命名。
        source: 算例文件路径，用于报错定位与相对路径解析。
        freestream: ``None`` 表示算例数值**已经是无量纲值**（Sod 等经典算例）。
    """

    name: str
    source: Path
    compute: ComputeConfig
    mesh: MeshConfig
    physics: PhysicsConfig
    initial: InitialConfig
    boundaries: tuple[BoundarySpec, ...]
    time: TimeConfig
    numerics: NumericsConfig
    output: OutputConfig
    freestream: FreestreamConfig | None = None
