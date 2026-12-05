"""算例配置容器（docs/CASE_FORMAT.md）。

解析结果一律用 frozen dataclass 表达，**不向下游传 dict**：`mesh/` 与 `solver/`
不该知道 TOML 长什么样（AGENTS §2.2 的「模块边界只传冻结容器」）。

这些容器只承载**配置**，不承载状态。张量在 :mod:`pycfd.case.build` 里由
``Runtime`` 按目标 dtype/device 创建。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pycfd.core.scaling import ReferenceScales
from pycfd.mesh.boundary import BoundaryKind
from pycfd.solver.viscosity import SUTHERLAND_AIR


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
    """``[physics]`` —— 物性与 EOS。

    Attributes:
        model: ``"euler"`` / ``"navier_stokes"``。
        gamma: 比热比。
        gas_constant: 有量纲气体常数 ``R``，J/(kg·K)。
        reynolds: 雷诺数 ``Re = rho_∞ a_∞ L_ref / mu_ref``（``L_ref ≡ 1``）。**只对
            ``navier_stokes`` 有意义**；它已唯一确定 ``mu_ref``，所以算例**不再**填
            Pa·s 的 ``mu``（超定会静默二选一）。
        viscosity: ``"sutherland"``（默认，μ 随温度变）或 ``"constant"``（μ ≡ μ_ref）。
        sutherland: 有量纲 Sutherland 常数 ``S``，K。归一化后 ``S* = S / T_ref``，
            ``T_ref = T_∞`` 由 ``[freestream]`` 给出。仅在 ``viscosity = "sutherland"``
            时使用。
        prandtl: 普朗特数，粘性流动使用。

    Note:
        ``mu`` 字段已在 M2 移除：``reynolds`` 与 ``mu`` 只能二选一（见
        :mod:`pycfd.solver.viscosity` 模块文档末节）。
    """

    model: str = "euler"
    gamma: float = 1.4
    gas_constant: float = 287.0
    reynolds: float | None = None
    viscosity: str = "sutherland"
    sutherland: float = SUTHERLAND_AIR
    prandtl: float = 0.72


@dataclass(frozen=True, slots=True)
class StateSpec:
    """一个原始量状态：``rho, u, v, w, p``。

    单位是 **SI**：密度 kg/m³、速度 m/s、静压 Pa（CASE_FORMAT §6）。给了
    ``[freestream]`` 时由 :mod:`pycfd.case.build` 除以 ``rho_ref`` / ``U_ref`` /
    ``p_ref``；没给时数值本身已是无量纲值。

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
    """一个 ``[boundary.<name>]`` 段。

    三个传递数值的属性（``state`` / ``pressure`` / ``temperature``）口径一致：有
    ``[freestream]`` 时按 **SI** 写（kg/m³、m/s、Pa、K），由
    :func:`pycfd.case.build.build_boundary_regions` 用同一套参考量归一到求解器口径；
    没有时按无量纲值读。

    Attributes:
        state: ``inlet`` / ``farfield`` 的来流状态，SI 原始量 ``rho, u, v, w, p``。
        pressure: ``outlet`` 的静压，Pa。**会真的生效** —— 必须与当地初始压力一致，
            否则边界上凭空出现压力阶跃、波反射回计算域（CASE_FORMAT §7）。
        temperature: 壁面温度。``wall_no_slip`` 用：给出即**等温壁**，不给则绝热。
            口径与其它输入一致 —— 有 ``[freestream]`` 时是 K（由 ``case/`` 归一到
            ``T_ref = T_∞``），没有时按无量纲 ``T_hat`` 读。归一化在
            :func:`pycfd.case.build.build_boundary_regions` 里做，求解器只看见 ``T_hat``。
    """

    name: str
    kind: BoundaryKind
    state: StateSpec | None = None
    pressure: float | None = None
    pair: str | None = None
    temperature: float | None = None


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
    #: 每 N 步写一帧的**等价写法**（与 ``[output] every`` 同义）。
    #:
    #: 默认 ``None`` 表示「不设」，不是 100 —— 早期版本给的是默认 100，但 CLI 从未
    #: 消费它，于是「文档说每 100 步输出、实际只写末态」。默认 None 后，只有显式写了
    #: 这个键才会开启逐帧输出，不会让既有算例突然开始写一堆文件。
    output_interval: int | None = None
    #: 局部时间步长（稳态加速）。每个单元走自己的 ``V_i / Σ(|u·n|+a)_f A_f``，
    #: 远场大单元不再被边界层密单元拖慢。**时间精度丢失** —— 只能用于求稳态。
    local_stepping: bool = False
    #: 隐式（``scheme = "euler"``）的稳定化放大系数 ω_g，必须在 ``[1, 2)`` 内。
    #:
    #: 从面通量 Jacobian 的谱半径上再乘 ω 且取绝对值，等价于给算子加一条阻尼：
    #: 1 是逐点无阻尼（对边界层里 10⁵ 长宽比的单元，病态的 A⁻ 不够稳），2 越过
    #: 射流分裂点会让双扫不再耗散。默认 1.5。显式格式读不到它。
    omega: float | None = None
    #: 隐式 Jacobian 的重建间隔 N：每 N 步重建一次 ``V/Δt + Aⁿ``，中间复用。
    #:
    #: 1 = 每步重建（最稳、最慢）；20 实测精度不降而墙钟降 3.3%。显式格式不用它。
    jacobian_every: int = 1
    #: CFL 爬坡（**仅隐式伪时间**）：从 ``cfl_ramp_start`` 几何增长到 ``cfl_ramp_end``，
    #: 用 ``cfl_ramp_steps`` 步走完，之后固定在上限。默认 ``0.01 → 10`` / 1000 步。
    #: ``cfl_ramp_steps <= 0`` 关闭，退回 :attr:`cfl` 定值。
    cfl_ramp_start: float = 0.01
    cfl_ramp_end: float = 10.0
    cfl_ramp_steps: int = 1000

    def __post_init__(self) -> None:
        if self.t_end is None and self.max_steps is None:
            raise ValueError("t_end 与 max_steps 至少给一个，当前两者均为 None")
        if self.omega is not None and not 1.0 <= self.omega < 2.0:
            raise ValueError(f"omega 必须在 [1, 2) 内，收到 {self.omega}")
        if self.jacobian_every <= 0:
            raise ValueError(f"jacobian_every 必须 > 0，收到 {self.jacobian_every}")
        if self.cfl_ramp_start <= 0.0 or self.cfl_ramp_end <= 0.0:
            raise ValueError(
                f"cfl_ramp 的起止值必须 > 0，收到 {self.cfl_ramp_start} → {self.cfl_ramp_end}"
            )
        if self.cfl_ramp_steps < 0:
            raise ValueError(f"cfl_ramp_steps 必须 >= 0，收到 {self.cfl_ramp_steps}")


@dataclass(frozen=True, slots=True)
class NumericsConfig:
    """``[numerics]`` —— 空间离散。"""

    flux: str = "hllc"
    reconstruction: str = "first_order"
    limiter: str = "minmod"
    #: 非结构网格的梯度格式（``green_gauss`` 默认 / ``lsq``）。结构化网格走逐轴差分，
    #: 不使用本字段 —— 显式给出时 `parse.py` 会直接报错。
    gradient: str = "lsq"
    #: 是否用 ``torch.compile`` 编译热路径（``off`` 默认 / ``all``）。
    #: ``all`` 把 EOS、粘性通量、残差装配合进**同一个** graph，实测每步 145→42 ms；
    #: 单独编某一项反而更慢，所以只暴露开关式的两档。代价是**不再逐位可复现**
    #: （见 `solver/torch_compile.py` 模块文档）。
    compile: str = "off"
    #: 方案 F（ADR 0006 §5 D5）：隐式单步解增量的相对变化上限。``None`` = 关闭（默认）。
    #: 给定时逐点缩放 ``ΔU``，使 ``max(|Δρ|/ρ, |e_new−e_old|/|e_old|) ≤ 该值``；
    #: SU2 的默认值是 0.2。**只在隐式生效** —— 显式路径没有 ΔU 可缩放。
    max_update_fraction: float | None = None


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
        scales: 由 ``[freestream]`` 推出的无量纲参考量；``freestream`` 为空时同为
            ``None``。它是**派生量**：``T_ref`` 只能是 ``T_∞``（ADR 0003 要求
            ``R* = 1/gamma``），所以算例不单独声明参考量。

    Note:
        ``scales`` 有三处用途：（a）打印参考量摘要；（b）给 Sutherland 提供 ``T_ref``
        （``S* = S/T_ref``）；（c）把算例里按 **SI** 写的输入（``[initial]`` 的状态、
        ``[boundary.inlet/farfield].state``、``[boundary.outlet].p``、等温壁
        ``temperature``、``[time].t_end``）除以参考量归一成求解器口径 —— 换算集中在
        `pycfd.case.build`（``t_end`` 在 `pycfd.case.parse`，因为它是标量配置），
        下游拿到的仍是无量纲量。

        仍未换算的只有一类，见 CASE_FORMAT §5.2：``[initial] kind = "file"`` 的
        ``.npz`` 守恒量（本身就是无量纲量）。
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
    scales: ReferenceScales | None = None
