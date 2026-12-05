# pycfd 数据模型与张量契约

> 状态：M0（契约先行，实现待补）。本文档定义的形状、dtype、单位与不变量**属于契约**，变更需人工确认（见 [AGENTS.md](../AGENTS.md) §4）。
> 相关：[ARCHITECTURE.md](ARCHITECTURE.md) · [CASE_FORMAT.md](CASE_FORMAT.md) · [TESTING.md](TESTING.md)

---

## 1. 三条铁律

Python 没有编译期的内存布局约束，**本文档就是这里的类型系统**。三条不可绕过：

1. **SoA 且布局固定**：场量一律 `shape = (n_cells, n_vars)`，C 连续。禁止 `(n_vars, n_cells)`。理由：`index_add_` 与稀疏算子沿第 0 维散射/切片，布局换了就会静默退化成跨步访存。
2. **边界只传冻结容器**：模块间只传本文定义的 `@dataclass(frozen=True, slots=True)`；禁止裸 `dict` / `tuple` / `np.ndarray`。
3. **dtype / device 显式**：不读全局默认值，不在函数内部偷偷 `.to(...)`。唯一来源是 `Runtime`。

## 2. 单位与量纲

> 本节经 [ADR 0003](adr/0003-nondimensional-formulation.md) 修订：原规定「内部统一有量纲 SI、
> M1–M4 不启用无量纲化」，现改为**求解器内部使用无量纲量**。

- **求解器内部一律无量纲**。`mesh/` 与 `solver/` 只见无量纲量；有量纲只出现在
  `case/`（输入）与 `postprocess/`（输出）两个边界。
- **参考量由 `[freestream]` 自动推出**，算例不显式声明：`L_ref = 1`、
  `U_ref = a_inf`（来流声速）、`T_ref = T_inf`、`rho_ref = rho_inf`，
  导出 `p_ref = rho_ref * U_ref^2 = gamma * p_inf` 与 `t_ref = L_ref / U_ref`。
  由此无量纲来流为 `rho* = 1`、`T* = 1`、`p* = 1/gamma`。
- **无量纲气体常数** `R* = R * T_ref / U_ref^2 = 1/gamma`，与上述来流值自洽
  （用 `rho* = p* / (R* T*)` 反算得 1）。
- **Sod 等以无量纲形式定义的算例不做缩放**：其经典初值已按声速与长度归一。
- **禁止隐式换算**：转换必须显式发生在上述两个边界。漏转会让用户拿到无量纲数却以为是 SI。

## 3. `Runtime` —— 精度与设备的唯一来源

```python
# core/runtime.py
@dataclass(frozen=True, slots=True)
class Runtime:
    dtype: torch.dtype          # torch.float64（默认）或 torch.float32
    device: torch.device        # cpu（默认）或 cuda:N

    def tensor(self, data, *, dtype: torch.dtype | None = None) -> torch.Tensor:
        """唯一允许的张量构造入口：统一 dtype/device，保证 C 连续。"""

DEFAULT_RUNTIME = Runtime(dtype=torch.float64, device=torch.device("cpu"))
```

| 属性 | 规则 |
|------|------|
| `dtype` | 只允许 `torch.float64` / `torch.float32`。整数张量一律 `torch.int64`，**不受** `dtype` 影响。 |
| `device` | `cpu` 或 `cuda:N`。所有浮点张量、索引张量必须同 device。 |
| 构造 | 所有浮点张量经 `Runtime.tensor()`（或 `torch.empty(..., dtype=rt.dtype, device=rt.device)`）。 |
| 禁止 | `torch.set_default_dtype(...)` 全局修改；函数内部 `.to(device)`；跨 dtype 隐式提升。 |

算例文件里的字符串经 `Runtime.from_spec(dtype, device)` 解析；`Runtime` 的字段本身
始终是已规范化的 `torch.dtype` / `torch.device`，不接受字符串。

## 4. 网格容器（`mesh/`）

### 4.1 `Faces` —— 面拓扑与几何

| 字段 | shape | dtype | 单位 | 不变量 |
|------|-------|-------|------|--------|
| `owner` | `(n_faces,)` | int64 | — | `0 <= owner < n_cells` |
| `neighbor` | `(n_faces,)` | int64 | — | 内部面 `0 <= neighbor < n_cells`；边界面**恒为 `-1`** |
| `area` | `(n_faces,)` | real | m² | `> 0` |
| `normal` | `(n_faces, 3)` | real | —（单位法向） | `‖n‖ = 1`；方向定义见 §4.4 |
| `center` | `(n_faces, 3)` | real | m | 面心坐标 |
| `is_boundary` | `(n_faces,)` | bool | — | 等价于 `neighbor == -1`，为便于掩码预计算而冗余存储 |

```python
@dataclass(frozen=True, slots=True)
class Faces:
    owner: torch.Tensor       # (nf,)    int64
    neighbor: torch.Tensor    # (nf,)    int64, 边界面为 -1
    area: torch.Tensor        # (nf,)    real
    normal: torch.Tensor      # (nf, 3)  real
    center: torch.Tensor      # (nf, 3)  real
    is_boundary: torch.Tensor # (nf,)    bool
```

**约定**：
- 面按「内部面在前、边界面在后」排序。此约定是**性能契约**：内部面可以用 `[:n_interior]` 无掩码切片处理，避免每步生成布尔掩码。`mesh/check.py` 负责校验该顺序。
- 2D 问题仍用 3 分量 `normal`，`z` 分量为 0。**不做 2D/3D 两套结构**，避免代码分叉。

### 4.2 `Cells` —— 单元几何

| 字段 | shape | dtype | 单位 | 不变量 |
|------|-------|-------|------|--------|
| `volume` | `(n_cells,)` | real | m³ | `> 0` |
| `center` | `(n_cells, 3)` | real | m | 单元形心 |

**精度约定（易错，与 dtype 无关）**：`volume` 与 `center` 由散度定理从面几何
累加得到（`mesh.metrics.cell_centroid_from_faces`）。该公式的单项 `|x_f|·A_f`
比合成量 `V·C` 大 3～5 个数量级，**存在严重相消**，因此几何一律在 `float64`
下算完再降到 `runtime.dtype`（`mesh/loaders.py::_assemble`）。

在 `float32` 下累加会让形心绝对误差达到单元尺度的 5%～70%，`|d|` 可以差出
数倍，`d̂` 的方向随之翻转 —— 非正交修正项与 LSQ 权重全部建立在 `d̂` 上，
于是整条离散链路失效却**不会报错**。`tests/test_mesh_geometry_precision.py`
钉住这条；写相关用例时配置需让 `|x| / 单元尺度 ≳ 1e3`，否则复现不出来。

### 4.3 `BoundaryPatch` —— 边界分组

| 字段 | shape | dtype | 说明 |
|------|-------|-------|------|
| `name` | — | `str` | 与算例 TOML 的 `[boundary.<name>]` 对应 |
| `kind` | — | `BoundaryKind` | `wall` / `farfield` / `inlet` / `outlet` / `symmetry` / `periodic` |
| `face_index` | `(n_patch_faces,)` | int64 | 指向 `Faces` 的全局面编号 |

`mesh/boundary.py` **只做分类与几何**；`kind` 对应的 ghost 构造与通量处理在 `solver/`（属于离散格式，见 ARCHITECTURE.md §4.3）。

**`kind` 的来源**：算例 TOML 的 `[boundary.<name>.kind]` 是权威来源。从 CGNS 读网格时
（`mesh/cgns_bc.py`），只有 family 名可用，因此按 `wall` / `symm` / `in` / `out` / `farfield` /
`periodic` 等常见命名做**启发式判定**；判不出就抛 `MeshError` 要求显式配置，不静默当成 `wall`
—— 静默兜底会让边界条件整体错用，且求解时表现为「内部面上被加了通量」，极难回溯。

### 4.4 法向方向约定（易错，单独强调）

- **内部面**：`normal` 从 `owner` 指向 `neighbor`，即满足
  `normal · (center[neighbor] - center[owner]) > 0`。
- **边界面**：`normal` **朝外**（离开计算域），即满足
  `normal · (center[face] - center[owner]) > 0`。
- 检查函数：`mesh.check_face_orientation(faces, cells)`；违规时报告 worst 面的编号与点积值，不只报「失败」。
- 这两条一旦写反，残差符号会整体翻错，且**显式推进仍可能「看起来能跑」**（只是结果发散或不物理），因此必须有专项测试。

### 4.5 `StructuredMesh` / `UnstructuredMesh`

网格的两种容器形态。**共同点**：都持有 `Faces` + `Cells` + `BoundaryPatch` 列表；
构造完成后 `solver/` 只看见 `Faces` / `Cells`，不再区分结构与非结构 —— 这是三模块
划分能成立的前提。区别只有一项：结构化网格额外知道逻辑维度，能按 `index(i, j, k)`
取全局编号。

```python
@dataclass(frozen=True, slots=True)
class UnstructuredMesh:
    faces: Faces
    cells: Cells
    patches: tuple[BoundaryPatch, ...] = ()
    # 写 .vtu 所需的原始几何：从文件读取时填充，为 None 表示无法重建体单元
    points: Tensor | None = None        # (n_points, 3) 顶点坐标
    cell_nodes: Tensor | None = None    # (n_cells, max_nodes) 顶点编号，短单元用 -1 补齐
    cell_types: Tensor | None = None    # (n_cells,) VTK 类型码（10=tetra 12=hex 13=wedge 14=pyr）
    face_nodes: Tensor | None = None    # (n_faces, max_nodes) 面→顶点，短面用首顶点补齐，见 §4.7
    face_node_count: Tensor | None = None  # (n_faces,) 每面真实顶点数

@dataclass(frozen=True, slots=True)
class StructuredMesh:
    faces: Faces
    cells: Cells
    shape: tuple[int, ...]          # (nx,) / (nx, ny) / (nx, ny, nz)
    patches: tuple[BoundaryPatch, ...] = ()
    points: Tensor | None = None    # (n_points, 3) 顶点坐标，见 §4.6
```

| 容器 | 适用 | 额外能力 |
|------|------|----------|
| `UnstructuredMesh` | CGNS 读出的任何网格（纯四面体 / 纯六面体 / 混合单元） | 写 `.vtu` 所需的原始几何（可选字段） |
| `StructuredMesh` | 逻辑索引可寻址的规则网格 | `dim`、`index(i, j, k)` |

**不变量**：

- `len(shape)` 只能是 1 / 2 / 3；每维 `>= 1`；各维乘积必须等于单元数。
- 全局编号按 **k 最快**（Fortran 顺序）：`id = k + nz*(j + ny*i)`，即 x 变化最慢。
  该顺序必须与生成 `Faces` 时的单元排序一致，否则 `index()` 会**静默**指向错误单元。
  一致性由 `tests/test_structured_build.py` 的 `test_index_agrees_with_cell_centers`
  校验：拿 `index()` 的返回值去查 `cells.center`，不依赖公式的书写形式。
- `patches` 内 patch 名唯一、面编号落在 `[0, n_faces)`、同一张面不出现在两个 patch
  （否则同一张面会被重复施加边界条件）。三条均由 `boundary.validate_patches`
  在**构造期**校验，而不是等求解时才发现。

### 4.6 对偶（格点型）网格 —— `build_dual_mesh` 的产出

格点型求解下未知量在**节点**上，控制体是以节点为中心的**对偶体积**。
`mesh/dual.py::build_dual_mesh` 把格心型网格转成对偶网格，产出**仍是 `StructuredMesh`**，
只是 `faces` / `cells` 的语义整体平移：

| 字段 | 格心型（原网格） | 格点型（对偶网格） |
|------|------------------|--------------------|
| `faces.owner` / `neighbor` | 单元编号 | **节点**编号 |
| `faces.area` / `normal` / `center` | 原面几何 | **对偶面**几何 |
| `cells.volume` | 单元体积 | **对偶体积** |
| `cells.center` | 单元形心 | **节点坐标** |
| `shape` | 单元数 `(nx,ny,nz)` | **节点数** `(nx+1,ny+1,nz+1)` |
| `points` | 顶点坐标 | `None`（对偶顶点不是节点） |

| 量 | shape | dtype | 单位 | 不变量 |
|----|-------|-------|------|--------|
| 对偶体积 | `(n_nodes,)` | real | m³ | `> 0`；`Σ V` = 域体积 |
| 对偶面 `area` | `(n_faces,)` | real | m² | `> 0` |
| 对偶面 `normal` | `(n_faces, 3)` | real | — | 单位向量；内部面由 owner 指向 neighbor |
| 对偶面 `center` | `(n_faces, 3)` | real | m | 内部面在两节点中点；边界面在物理边界上 |

这样设计的目的是**下游一行不改**：残差装配 `dU_i/dt = -(1/V_i)Σ_f (F·n)_f A_f`
对「单元」与「对偶控制体」是同一个式子。`assemble` / `viscous` / `cfl` / `jacobian` /
`linalg` 只认 `Faces` 契约（§4.1），不认「单元」这个词。

**与格心型的三处语义差异（易错，逐条记住）**：

1. **边界面 `normal·(c_face − c_owner) = 0`，不是 `> 0`** —— §4.4 的判据在这里不成立。
   节点本人就在物理边界上，面心与 owner 节点重合。所以该判据在格点型下没有几何意义；
   「法向朝外」由「对偶体积为正」间接保证。
2. **退化方向会翻倍**：1D 网格对偶化后是 `4(nx+1)` 个节点（y/z 各 2 层、各占半格），
   2D 是 `2(nx+1)(ny+1)`。这是「1D 展开成 `(nx,1,1)` 六面体」的直接后果；退化方向的
   面靠 `symmetry` 零通量化，各层逐位相同演化。答案对，算力浪费。
3. **节点体积是半格截断**：边界节点只占半格，所以 1D 内部节点体积是 `dx/4` 而不是 `dx`。

**对偶体积由面几何反算**（`mesh.metrics.cell_volume_from_faces`），再与张量积解析值
比对，不一致直接报错。这是本模块唯一的自检，同时验证面积、法向定向与闭合性。
容差随坐标量级缩放（`64·eps·|x|/h`）：散度定理单项 `|x_f|·A_f` 比合成体积大 `|x|/h`
倍（§4.2 的相消），固定容差会把远离原点的**合法**网格误判成几何错误。

**局限（明确报错，不静默降级）**：本节的 `build_dual_mesh` 只支持**直角张量积**结构化
网格（曲线坐标直接报错）。非结构网格走另一个入口 `build_dual_mesh_unstructured`
（median-dual），见 §4.7。

### 4.7 非结构 median-dual 网格

`mesh/dual.py::build_dual_mesh_unstructured` 处理非结构网格（CGNS 读出的任意多面体）。
产出语义与 §4.6 完全一致（`faces` 是对偶面、`cells.volume` 是对偶体积、`cells.center`
是节点坐标），区别只在构造方式：

- 非结构没有「轴」，对偶面只能**按边**聚合：一条边被若干单元共享，每个单元贡献一块
  子面（边中点 + 两个面心 + 单元形心围成的四边形），加起来才是完整的对偶面。
- **每块子面都先统一方向再相加**。子面方向若不一致会互相抵消 —— 面积偏小但仍为正，
  几何自检与守恒性都看不出来，属于最难回溯的一类缺陷。
- 需要 `UnstructuredMesh.face_nodes` / `face_node_count`（§4.5）：边只能由面的顶点
  绕序得到，而 `Faces` 不存顶点。缺任一项直接报错，不猜。
- **边界半面不按节点归并**：棱／角点上的节点同属多个 patch，混并会让 patch 归属失真。
  因此对偶边界面的条数是 `Σ 每个边界面的顶点数`，比格心型多一些。
- `patches` 按「对偶半面来自哪张原边界面」重新分组，不靠几何猜测。

**自检**：对偶体积的**总和**必须等于原网格体积总和（median-dual 是原域的分割而非
重采样，总量必须逐位守恒）。面积算错、方向抵消、边界半面漏算都会让总和偏。
容差与 §4.6 同口径，随坐标量级缩放。

**验证方式**：把规则六面体网格同时喂给两条路径（§4.6 的张量积构造 vs 本节的按边聚合），
对偶体积必须逐位一致 —— 见 `tests/test_dual.py::test_median_dual_matches_structured_dual`。

## 5. 求解器容器（`solver/`）

### 5.1 `Conserved` —— 守恒量

| 字段 | shape | dtype | 单位 | 分量顺序 |
|------|-------|-------|------|----------|
| `q` | `(n_cells, 5)` | real | 见下 | `[rho, rho*u, rho*v, rho*w, E]` |

- 分量 0：密度 `rho`，kg/m³，**必须 > 0**
- 分量 1–3：动量密度 `rho*V`，kg/(m²·s)
- 分量 4：总能量密度 `E`，J/m³，**必须 > 0**

```python
@dataclass(frozen=True, slots=True)
class Conserved:
    q: torch.Tensor        # (nc, 5) real
    volume: torch.Tensor   # (nc,)   real, 与 q 同 device/dtype
```

**「体积随状态走」**：`volume` 放在 `Conserved` 里而不是每次从 `Cells` 取，是为了让残差装配、正性修正、输出都只需要这一个对象，减少参数穿透。代价是构造时多做一次引用，不复制数据。

### 5.2 `Primitive` —— 原始量（派生，不缓存）

| 字段 | shape | 单位 |
|------|-------|------|
| `rho` | `(nc,)` | kg/m³ |
| `vel` | `(nc, 3)` | m/s |
| `p` | `(nc,)` | Pa |
| `T` | `(nc,)` | K |

- **派生量不做常驻缓存**：由 `eos.primitive(conserved, eos)` 按需计算。原因是缓存需要失效管理，而失效遗漏是静默错误的主要来源。
- 例外：迭代内核中确实需要复用时，函数内部持有局部变量，**不放进冻结容器**。

### 5.3 `Residual`

| 字段 | shape | 单位 | 说明 |
|------|-------|------|------|
| `dudt` | `(nc, 5)` | kg/(m³·s) 等 | 已除以体积的 `dU/dt` |

`Residual` 与 `Conserved` **是不同类型**，不能互相传参——防止「把残差当状态用」这类静默错误。

### 5.4 `SolverState`

```python
@dataclass(frozen=True, slots=True)
class SolverState:
    conserved: Conserved
    step: int                    # 已完成的时间步数
    time: float                  # 无量纲物理时间 t*（t = t*·t_ref 才回到秒）
    dt: float                    # 本步时间步长，s
    residual_norm: dict[str, float]  # {"rho": ..., "E": ...} L2 范数，仅用于日志/收敛
```

`residual_norm` 是**纯标量诊断**，允许是 `dict`——它是日志输出而非数值路径。这是 §1 铁律 2 的唯一例外，且只允许出现在 `SolverState` 这一处。

### 5.5 数值配置 —— `TimeConfig` / `NumericsConfig` / `ComputeConfig`

由 `case/` 构建，分别来自 TOML 的 `[time]` / `[numerics]` / `[compute]`（容器的权威定义在
`case/schema.py`，字段语义见 [CASE_FORMAT.md](CASE_FORMAT.md)）。**没有**统一的 `SolverConfig`
聚合容器：`cli.py` 把它们逐字段接进 `IntegrateOptions`，少接一个就是「配了不生效」。

**配置对象必须在构造时完成校验**（`cfl > 0`、`gamma > 1`、枚举值合法），不允许在时间循环内部发现非法值。
`TimeConfig.t_end` 在 `case/parse.py` 里已由秒换算成 `t*`，下游看到的一律是求解器口径。

### 5.6 单元格梯度 —— 中间量，不进模块边界

| 量 | shape | 单位 | 说明 |
|----|-------|------|------|
| `grad` | `(nc, 3, n_vars)` | `q` 的单位 / m | Green–Gauss 单元梯度，`solver/gradient.py` |

**它不是跨模块容器**：只在 `solver/` 内部由 `cell_gradient` 产生、被
`muscl_face_states_unstructured` 消费，不进 `FaceStates`、不落盘、不跨层传递。
登记它是为了把「形状与单位」写在契约里 —— 三个维度分别是「空间方向 / 变量」，
顺序与 `Faces.normal` 的 `(x,y,z)` 一致。

**不变量**：均匀场上恒为 0；内部单元上线性场精确（Green–Gauss 的判据）；边界
单元的梯度**不等于**精确值（零梯度 ghost，见 `docs/theory/unstructured_fvm.md` §2.1）。
限制器在**守恒量**上做，梯度也就是守恒量的梯度 —— 换到原始量上会破坏守恒量的
线性保持性。

### 5.7 `DirichletNodes` —— 钉住的边界节点（格点型）

| 字段 | shape | dtype | 说明 |
|------|-------|-------|------|
| `nodes` | `(n,)` | int64 | 节点编号（对偶网格 `cells` 的下标），**须去重** |
| `velocity` | `(n, 3)` | real | 无量纲壁面速度；静止壁全 0 |

**它解决什么**：格点型的无滑移壁，边界节点**就在壁面上** —— `faces.center` 与
`cells.center[owner]` 重合，法向差商的距离为 0，「ghost 按面镜像、距离取两倍」的前提
不成立，照跑会静默得到**壁面摩擦恒为 0** 的错解。

正确做法是钉住这些节点的速度，让剪切由「内部节点 ↔ 壁面节点」之间的**内部**对偶面
给出（那条边 `Δ ≠ 0`）。每步推进后由 `bc.apply_dirichlet` 复位，
**同时扣掉对应动能**（`E ← E − ½|m|²/ρ + ½ρ|u_wall|²`）：否则内能虚高、壁面升温，
虚假压力波会扫过全场（实测 Couette 中心速度从 1.00 被冲到 0.19）。

由 `case.build_dirichlet_nodes` 从 `wall_no_slip` 的 patch 构造，经
`IntegrateOptions.dirichlet` 传给 `integrate`。

## 6. 残差装配约定（符号 + 散射）

对单元 `i`：

```
dU_i/dt = -(1/V_i) * Σ_{f∈faces(i)} (F·n)_f * A_f
```

其中 `normal` 按 §4.4 定向。实现：

```python
# solver/assemble.py（示意，M1 实现）
flux_f = inviscid_flux(ql, qr, normal, area)        # (nf, 5)，已含 A_f

acc = torch.zeros_like(conserved.q)                 # (nc, 5)
acc.index_add_(0, faces.owner, flux_f)
acc.index_add_(0, faces.neighbor, -flux_f)          # 边界面 neighbor == -1 会落到最后一格，必须掩码
res = -acc / conserved.volume.unsqueeze(1)
```

**三个易错点**：

1. **边界面掩码**：`neighbor == -1` 会散射到索引 `-1`（即最后一个单元），必须写成
   `acc.index_add_(0, nei_internal, -flux_internal)` 先按内部面切片。若面已按「内部面在前」排序（§4.1），可直接 `[:n_interior]` 全段操作，无需掩码。
2. **符号**：`owner` 得 `+flux`、`neighbor` 得 `-flux`，最后整体取负、除体积。符号写反会得到「守恒但符号相反」的残差，显式推进表现为反向演化。
3. **除体积的位置**：先散射后除体积。若先除体积，`owner` 与 `neighbor` 需要各自的体积，散射就退化成两次不同的向量操作，失去单次 `index_add_` 的收益。

**粘性通量的并入方式**：NS 的粘性项以 `(n_faces, 5)` **预计算张量**传入
`assemble(viscous=...)`，与无粘通量同口径（沿 `+n` 流出、已乘 `A_f`），所以符号与散射
逻辑**完全复用** —— 内部面 `owner +flux` / `neighbor −flux`，边界面只作用于 `owner`。
质量分量恒为 0（粘性不输运质量）。产出方是 `solver/viscous.py::viscous_flux`。

它之所以由调用方算好再传：算粘性通量需要单元几何（梯度与面插值权重），而 `assemble`
只收 `faces`。另外它**依赖当前状态**（梯度随状态变），所以 RK 每个阶段都要重算，
不能缓存跨步。

**无量纲口径下的通量 / 残差尺度**（ADR 0003）：`q` 的三个分量本来就按不同参考量归一
（`rho` 除 `rho_ref`、动量除 `rho_ref·U_ref`、`E` 除 `p_ref`），乘上无量纲法向速度后各自
继承不同尺度，因此**还原时不能统一乘 `p_ref`**：

| 分量 | 有量纲单位 | 通量还原乘数 | 残差 `dU/dt` 还原乘数 |
|------|------------|--------------|------------------------|
| 质量 `rho·u_n` | kg/(m²·s) | `rho_ref·U_ref` | `rho_ref·U_ref/L_ref` |
| 动量 `rho·u_n·u + p·n` | Pa = kg/(m·s²) | `rho_ref·U_ref² = p_ref` | `p_ref/L_ref` |
| 能量 `(E+p)·u_n` | kg/s³ | `rho_ref·U_ref³` | `rho_ref·U_ref³/L_ref` |

残差尺度是通量尺度除以 `L_ref` —— 由 `dU/dt = -(1/V)∮F·n dA` 可知
`[U]/t = [F]·L²/L³ = [F]/L`。三者由 `core.ReferenceScales.flux_scales` 与
`residual_scales` 提供，`tests/test_scaling.py` 钉住「三者互不相等」这一点。

## 7. dtype / device 策略（附实测）

### 7.1 实测数据

散射基准：`n_faces = 1e6`、`n_cells = 5e5`、5 分量，`index_add_` 两次（owner + neighbor），3 次预热 + 20 次平均。

| 后端 | f64 | f32 |
|------|-----|-----|
| CPU | 21.95 ms | 14.81 ms |
| GPU | 1.32 ms | 0.49 ms |

**测量条件**：torch 2.12.1+cu130，RTX 4060 Laptop（sm_89，8GB），Linux x86_64。
**未验证项**：更大规模（1e7 面）下是否受显存带宽限制而偏离此比例，尚未测量。

### 7.2 结论

- **访存受限算子**（散射、面几何、通用拷贝）：GPU 即使跑 f64 也比 CPU 快一个量级——因为瓶颈是带宽，不是浮点单元。
- **计算受限算子**（Riemann 求解器、GMRES matvec、LU-SGS 双扫）：消费级 Ada 的 fp64:fp32 FLOPs 比例约为 1:64，GPU-f64 与 CPU-f64 处于同一量级，**GPU 只有跑 f32 才有明显收益**。
- 因此：
  - **默认 `cpu + float64`**：保证精度与可复现。
  - **`cuda + float32` 是显式开启的加速档**，非默认；且必须以「残差收敛性测试通过」为可用前提。
  - f32 在细网格上残差可能停滞在 1e-4 量级，属已知现象，由后端矩阵测试守住，不靠注释承诺。

### 7.3 实现要求

| 要求 | 说明 |
|------|------|
| 拓扑常驻 | `Faces`/`Cells` 在初始化时一次性 `.to(rt.device)`，时间步内不再迁移 |
| 无隐式转换 | 禁止依赖 `torch` 的 dtype 提升规则；显式 `.to(rt.dtype)` 只允许出现在构造期 |
| 整数张量 | 索引（`owner`/`neighbor`/`face_index`）恒为 `int64`，与 `rt.dtype` 无关 |
| 规范化检查 | 调试模式下 `mesh/check.py` 断言 `q.dtype == rt.dtype` 且 `q.device == rt.device` |

## 8. 自动微分与 Jacobian（M3）

```python
# solver/jacobian.py（目标设计）
def cell_jacobians(residual_fn, q, rt) -> torch.Tensor:
    """返回 (nc, 5, 5) 的 ∂R_i/∂U_i（块对角）。"""
    J = torch.func.jacrev(torch.func.vmap(residual_fn))(q)   # (nc,5,5)
```

**约定**：
- autograd 是**第一实现**；解析 Jacobian 只在性能热点手写，并作为 autograd 结果的交叉验证对象。
- 交叉验证断言：`assert_close(J_analytic, J_autograd, rtol=1e-8, atol=1e-10)`（f64 下）。
- autograd 结果**不得**用于需要 f32 性能的生产路径而不做精度评估——f32 的有限差分/自动微分误差会放大。
- 新增任何离散算子时，若它参与隐式求解，必须能通过 `jacrev` 求导；否则在 ADR 中说明为何不可微以及替代方案。

## 9. 缓存与失效

| 原则 | 说明 |
|------|------|
| 默认不缓存派生量 | `Primitive`、面积权重、梯度权重按需计算 |
| 允许缓存的对象 | 纯几何量（`Faces`/`Cells` 本身）、稀疏结构（CSR 行指针）、预条件器分解 |
| 失效责任 | 缓存若依赖可变状态，必须由持有者在状态变更时显式 `invalidate()`；无自动失效机制 |
| 禁止 | 用 `lru_cache` 缓存在张量上（张量不可哈希且 device 会变） |

## 10. 变更流程

修改本文档任一条目时：

1. 说明动机与影响范围（哪些容器、哪些调用方）。
2. 若涉及形状/分量顺序/单位，**必须人工确认**并同步更新 `schema_version`（见 CASE_FORMAT.md）。
3. 同步更新受影响的 golden 数据与测试断言；不得为「让测试过」而放宽断言。
4. 在 `CHANGELOG.md` 的 `[Unreleased]` 记录。
