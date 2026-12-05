# pycfd 算例格式（v1）

> 状态：解析器与校验已实现（`src/pycfd/case/`）。**支持范围以 `case/parse.py` 的
> `_IMPLEMENTED` 表为准**，其余枚举值合法但会被 `CaseError` 明确拒绝（见 §13）。
> 模块级状态见 [ARCHITECTURE.md](ARCHITECTURE.md) §7。
> 相关：[DATA_MODEL.md](DATA_MODEL.md)（字段对应的张量契约）· [ARCHITECTURE.md](ARCHITECTURE.md)（数据流）

---

## 1. 总则

| 项 | 规定 |
|----|------|
| 格式 | TOML，用标准库 `tomllib` 解析（无第三方依赖） |
| 单位 | **有量纲 SI**：m / s / kg / Pa / K；给了 `[freestream]` 时由 `case/` 归一化（§5.2），不用自己换算 |
| 编码 | UTF-8 |
| **未知键** | **报错**（`CaseError`），不静默忽略。拼错的键必须被拒绝，否则用户改了参数却没生效 |
| 缺失键 | 无默认值的必填键缺失即报错；有默认值的在 §4 表中标注「默认」 |
| 版本 | 顶层必填 `schema_version`，当前唯一合法值 `1` |

## 2. 顶层结构

```toml
schema_version = 1
name = "sod"                      # 可选，仅用于日志与输出目录命名

[compute]                         # 精度与设备
[mesh]                            # 网格来源与几何
[physics]                         # 物性与 EOS
[freestream]                      # 来流状态（可选；给了才做无量纲归一化）
[initial]                         # 初场
[boundary.<patch_name>]           # 每个边界面组一段
[time]                            # 时间推进
[numerics]                        # 空间离散
[output]                          # 输出
[restart]                         # 可选，续算
```

段落顺序不影响语义；同名字段重复出现由 TOML 自身报错。

## 3. `[compute]` —— 精度与设备

| 键 | 类型 | 默认 | 合法值 | 说明 |
|----|------|------|--------|------|
| `device` | str | `"cpu"` | `cpu` / `cuda` / `cuda:N` | 映射到 `Runtime.device` |
| `dtype` | str | `"float64"` | `float64` / `float32` | 映射到 `Runtime.dtype` |

```toml
[compute]
device = "cpu"      # 默认；"cuda" 需显式指定
dtype  = "float64"  # f32 为加速档，残差收敛性需自行确认
```

> `cuda + float64` 合法但通常无收益（消费级显卡 fp64 比例限制，见 DATA_MODEL §7.2）。解析器**不阻止**该组合，但在日志中打印提示。

## 4. `[mesh]` —— 网格

### 4.1 结构化（内联生成）

| 键 | 类型 | 默认 | 约束 |
|----|------|------|------|
| `kind` | str | 必填 | `"structured"` |
| `dim` | int | 必填 | `1` / `2` / `3` |
| `nx` | int | 必填 | `>= 2` |
| `ny` | int | dim>=2 必填 | `>= 2` |
| `nz` | int | dim==3 必填 | `>= 2` |
| `x_min`,`x_max` | float | 必填 | `x_max > x_min` |
| `y_min`,`y_max` | float | dim>=2 必填 | `y_max > y_min` |
| `z_min`,`z_max` | float | dim==3 必填 | `z_max > z_min` |

均匀划分。非均匀分布（拉伸网格）在 M2 之后通过 `grading` 键引入。

### 4.2 文件读取

| 键 | 类型 | 默认 | 约束 |
|----|------|------|------|
| `kind` | str | 必填 | `"file"` |
| `path` | str | 必填 | 相对路径，相对算例文件所在目录 |
| `format` | str | `"auto"` | `auto` / `cgns`（`vts` / `vtu` 合法但尚未接线，配了报错） |
| `scale` | float | `1.0` | `> 0`，长度缩放因子 |

`auto` 按扩展名推断。读取失败抛 `IoError` 并指明文件与所需可选依赖。

**`scale` 用于换算建模单位**：网格以 mm 建模时写 `0.001`。缩放**按维度施加** ——
长度 ×s、面积 ×s²、体积 ×s³，法向不变（见 `mesh/transform.py`）。漏掉某一维不会报错，
只会让 CFL 步长或体积静默算错，所以这一项有专门的单测逐维钉住比值。

`cgns` 的读取（`mesh/loaders.py`：HDF5 与 ADF 容器、结构化与非结构网格、hexahedron /
tetra / wedge / pyramid 混合单元）与 `case/` 侧接线（`build_mesh` 走 `load_cgns` + `scale_mesh`）
都已实现。**`vts` / `vtu` 仍未接线**：`parse` 的 `_IMPLEMENTED["mesh.format"]` 只放行
`auto` / `cgns`，写这两个值会明确报「尚未实现」，不会静默退回 `auto`。

## 5. `[physics]` / `[freestream]` —— 物性与来流

### 5.1 `[physics]` —— 物性

| 键 | 类型 | 默认 | 约束 |
|----|------|------|------|
| `model` | str | 必填 | `"euler"` / `"navier_stokes"`（M2 已实现） |
| `gamma` | float | `1.4` | `> 1.0` |
| `gas_constant` | float | `287.0` | `> 0`，单位 J/(kg·K) |
| `reynolds` | float | — | `> 0`；**只对 `navier_stokes`**（必填）。Euler 下给出即报错 |
| `viscosity` | str | `"sutherland"` | `"sutherland"` / `"constant"`；**只对 `navier_stokes`** |
| `sutherland` | float | `110.4` | `> 0`，单位 K；**只对 `navier_stokes`**。仅在 `viscosity = "sutherland"` 时使用 |
| `prandtl` | float | `0.72` | `> 0`；粘性流动使用 |

**不提供**「空气/水」之类预设名。物性一律显式写数值——预设会隐藏单位与量级假设。

**没有 `mu`（动力粘度，Pa·s）**，这是刻意的：`reynolds` 已经唯一确定它。
`Re = rho_∞ a_∞ L_ref / mu_ref` 且 `L_ref ≡ 1`，所以 `mu_ref = rho_∞ a_∞ / Re`；而
Sutherland 又要求 `mu_ref = mu(T_∞)`。两者必须相等，因此**给 `Re` 等价于反推 `mu_suth`**。
同时给 `Re` 与 Pa·s 的 `mu` 是超定，会静默二选一 —— 那正是本仓反对的「配了不生效」，
所以只留 `Re`。

`reynolds` / `sutherland` 只对 `navier_stokes` 生效；`model = "euler"` 时显式给出会直接
报错（`sutherland` 的空气默认值已内置，无需也不会被写进 Euler 算例）。

`model = "navier_stokes"` 还**必须**给 `[freestream]`：`S* = S/T_∞` 里的 `T_ref` 只能
取来流温度（ADR 0003），没有替代来源。缺了会在解析阶段报错，而不是让求解器去猜。

`viscosity = "constant"` 表示 `mu ≡ mu_ref`（无量纲 `mu_hat ≡ 1`）。**默认是 Sutherland**，
因为粘度的温度依赖是物理的一部分，不该是可选项。常数粘度的用途是**可核对的验证**：
`mu_hat` 固定 ⇒ 导热系数 `k` 也固定，于是等温壁之间的线性温度场是**精确**稳态，能被
验证到机器精度。用 Sutherland 时 `k = k(T)`，精确稳态满足 `k(T)·dT/dx = C`、剖面本来
就不是直线，这份偏差与网格无关，会盖住离散误差。

注意：**`prandtl` 始终是常数**（层流假设），随温度变的只有 `mu_hat`。所以「想要常数
`k`」要改的是 `viscosity`，不是 `prandtl`。

粘性模型本身见 [solver/viscosity.py](../src/pycfd/solver/viscosity.py) 的模块文档：
归一化后 `mû(T̂) = T̂^{3/2}(1 + S*)/(T̂ + S*)`，其中 `S* = S / T_ref`，`mu_suth` 与
`T_suth` 都被消掉 —— 所以算例不需要填 Pa·s，也不需要指定「在哪个温度定义 mu_suth」。

### 5.2 `[freestream]` —— 来流状态（决定是否归一化）

| 键 | 类型 | 默认 | 约束 | 说明 |
|----|------|------|------|------|
| `mach` | float | 必填 | `> 0` | 来流马赫数 |
| `pressure` | float | 必填 | `> 0` | 来流静压，Pa |
| `temperature` | float | 必填 | `> 0` | 来流静温，K |

**这一段是「算例数值是否有量纲」的开关**（见 [adr/0003](adr/0003-nondimensional-formulation.md) §2.4）：

- **给了 `[freestream]`**：`case/` 推出参考量（`L_ref = 1`、`U_ref = a_∞`、
  `p_ref = γ·p_∞`、`T_ref = T_∞`）存入 `case.scales`，日志打印完整参考量，并由
  `T_ref` 供 Sutherland 计算 `S*`。**同时把下列输入按 SI 读入并归一化**：

  | 输入 | 单位 | 归一化 |
  |------|------|--------|
  | `[initial.*]` 的状态 | kg/m³、m/s、Pa | `÷ rho_ref` / `÷ U_ref` / `÷ p_ref` |
  | `[boundary.*.state]`（inlet / farfield） | 同上 | 同上 |
  | `[boundary.outlet].p` | Pa | `÷ p_ref` |
  | 等温壁 `[boundary.*].temperature` | K | `÷ T_ref` |
  | `[time].t_end` | s | `÷ t_ref`（`t_ref = 1/U_ref`） |

- **没给 `[freestream]`**：`case.scales = None`，`case/` 不做任何缩放，写下的数值直接
  就是求解器口径。以无量纲形式定义的经典算例（Sod 激波管等）走这条分支。

换算只有一处实现：`case/build.py` 的 `_nondimensional_state`、`_nondimensional_pressure`
与 `_nondimensional_wall_temperature`。`tests/test_case_scaling.py` 用「同一物理状态写成
SI 与写成无量纲，`build_initial` 的 `q` 必须一致」把这套口径钉住。

> **仍未换算的一处**（写在这里，免得被读成 bug）：`[initial] kind = "file"` 的 `.npz`
> 里是**无量纲守恒量** `q`（`[rho, rho*u, rho*v, rho*w, E]`，分量分别按 `rho_ref`、
> `rho_ref·U_ref`、`p_ref` 归一）。这条路径由脚本生成初场，量纲由调用方自己保证。

**输出侧的时间同口径**：`residual.csv` 的 `time` 列与 `series.pvd` 的 `timestep`
在有 `[freestream]` 时是**物理秒**（`t = t*·t_ref`），可以直接和 `[time].t_end` 对照；
没有 `[freestream]` 时就是内部的 `t*`。

`load_case` 还对参考量做**自洽性断言**（`T*_∞ = rho*_∞ = u*_∞ = 1`、`p*_∞ = R* = 1/γ`），
挡的是参考量推导本身被改错 —— 它不负责输入换算。

因此 `sod.toml` **不需要** `[freestream]`：它的 `rho=1.0 / p=1.0 / t_end=0.2` 本身就是
标准无量纲初值；而 `channel2d.toml` 这类物理尺度明确的算例必须给。

## 6. `[initial]` —— 初场

| `kind` | 需要的键 | 说明 |
|--------|----------|------|
| `uniform` | `[initial.state]` | 全场同一状态 |
| `piecewise` | `split` + `[initial.left]` + `[initial.right]` | 沿 x 分割的两段初值（激波管用） |
| `file` | `path` | 从 `.npz` 读取 `q`，形状须为 `(n_nodes, 5)`（见下方说明） |

**`file` 的 `q` 按「节点」给，不是「单元」**（求解器已切到格点型，见
[DATA_MODEL.md](DATA_MODEL.md) §4.6）。`n_nodes` 是**对偶网格**的节点数：

- 三维 `(nx+1)(ny+1)(nz+1)`；二维再乘 2（z 退化后仍有 2 层）；**一维 `4(nx+1)`**
  （y、z 各 2 层 —— 1D 网格被展开成 `(nx,1,1)` 六面体的直接后果）。

节点编号 **k 最快**（`id = k + nk·(j + nj·i)`），所以同一个 `i` 的退化方向层是**连续**的：
1D 剖面用 `np.repeat(q_1d, 4, axis=0)` 即可对上，见 `tests/test_convergence_us1d.py`。

状态表 `[initial.state]` / `[initial.left]` / `[initial.right]` 的键：

| 键 | 类型 | 约束 | 说明 |
|----|------|------|------|
| `rho` | float | `> 0` | 密度 kg/m³ |
| `u` | float | 必需 | x 速度 m/s |
| `v` | float | 默认 `0.0` | y 速度 |
| `w` | float | 默认 `0.0` | z 速度 |
| `p` | float | `> 0` | 静压 Pa |

> 下面是**无量纲算例**（没有 `[freestream]`）的写法，数值直接进求解器：

```toml
[initial]
kind  = "piecewise"
split = 0.5

[initial.left]
rho = 1.0
u   = 0.0
p   = 1.0

[initial.right]
rho = 0.125
u   = 0.0
p   = 0.1
```

有量纲算例写**物理值**（给了 `[freestream]`）：

```toml
[freestream]
mach        = 3.0
pressure    = 8616.0     # Pa
temperature = 300.0      # K

[initial]
kind = "uniform"

[initial.state]
rho = 0.10007            # kg/m^3，= p∞/(R·T∞)
u   = 1041.57            # m/s，= M·a∞
p   = 8616.0             # Pa
```

`case/` 会除以 `rho_ref` / `U_ref` / `p_ref`，进求解器的仍是 `rho* = 1`、`u* = 3`、
`p* = 1/γ`（§5.2）。`[boundary.inlet/farfield].state` 口径与这里完全一致。

**只接受原始量输入**（`rho, u, v, w, p`），不接受守恒量。用户写错分量的概率远低于写错 `rho*E` 的换算。

## 7. `[boundary.<name>]` —— 边界条件

`<name>` 必须与网格中实际存在的边界 patch 名一致；解析后做**双向核对**：TOML 里有而网格里没有、或网格里有而 TOML 里没配，均报错。

| 键 | 类型 | 默认 | 说明 |
|----|------|------|------|
| `kind` | str | 必填 | 八种之一，见 §7.2 的 ghost 构造表 |

按 `kind` 追加的必填键：

| `kind` | 追加键 |
|--------|--------|
| `wall` | 无（**滑移**壁：只约束法向） |
| `wall_no_slip` | 可选 `temperature`（等温壁；不给则绝热） |
| `farfield` | `[boundary.<name>.state]`：`rho, u, v, w, p` |
| `inlet` | `[boundary.<name>.state]`：同上 |
| `outlet` | `p`（静压，Pa；有 `[freestream]` 时归一化到 `p_ref`） |
| `symmetry` | 无 |
| `periodic` | `pair`（字符串，指向配对的另一个 patch 名） |

```toml
[boundary.x_min]
kind = "wall"

[boundary.x_max]
kind = "outlet"
p    = 1.0
```

### 7.1 M1 的 ghost 语义

边界不另设通量格式：它只是给边界面一个外部状态（ghost），走与内部面相同的 HLLC。
这样边界与内部的离散一致，也不会出现两套通量实现彼此漂移。

| `kind` | ghost 构造 | M1 |
|--------|-----------|-----|
| `wall` | 法向速度取反、切向保留（**滑移**壁），ρ / p 不变 | 已实现 |
| `wall_no_slip` | **全部**速度分量取反（面速度恰为 0）；ρ 零梯度，p 按绝热（零梯度）或等温定 | 已实现 |
| `symmetry` | 同上 | 已实现 |
| `inlet` | 直接取 `[boundary.<name>.state]` | 已实现 |
| `outlet` | ρ 与速度零梯度外推，**静压钉到 `p`** | 已实现 |
| `farfield` | `u·n < 0`（入流）取远流状态，否则零梯度 | 已实现（简化判断） |
| `periodic` | ghost 取**对侧配对单元**状态（几何配对，非面号顺序） | 已实现 |

`wall` 与 `wall_no_slip` 的区别**只有一处**，后果却完全不同：

| | `wall`（滑移） | `wall_no_slip`（无滑移） |
|---|---|---|
| ghost 速度 | `u - 2(u·n)n`：只反法向 | `-u`：全部分量取反 |
| 面心速度 | 只有法向为 0 | **恰为 0** |
| 切向速度的法向差商 | 0 | `-2u_c/d` ≠ 0 |
| 壁面剪应力（粘性） | **恒为 0** | 非零，粘性算例必须用这个 |

- Euler（无粘）用 `wall`：无粘时不存在切向应力，约束切向速度会凭空产生摩擦。
- NS（粘性）必须用 `wall_no_slip`：否则壁面摩擦整块丢失，而计算结果看起来"跑完了"。
  `solver/viscous.py` 只有在拿到 ghost 时才会在边界面用真实法向差商。

**壁面热边界**：`wall_no_slip` 默认**绝热**（温度零梯度，壁面无热流）；给出
`temperature` 即变成**等温壁**。口径与其它输入一致 —— 有 `[freestream]` 时填 K（`case/`
除掉 `T_ref = T_∞`），没有时按无量纲 `T_hat` 读。**壁温**换算只在
`build_boundary_regions` 一处发生，求解器只看见 `T_hat`（其余输入见 §5.2 的表）。

```toml
[boundary.y_min]
kind        = "wall_no_slip"
temperature = 280.0    # K（有 [freestream] 时）；不给则绝热
```

`temperature` 在其它 `kind` 上给出会直接报错 —— 无粘的 `wall` 不传热，写了也没有意义。

等温壁的 ghost 为：**压力零梯度**（`p_ghost = p_owner`），温度按
`T_ghost = 2 T_wall - T_owner` 定（使面心温度恰为 `T_wall`），密度由 EOS 反推
`rho_ghost = γ·p_owner / T_ghost`。顺序很重要 —— 若反过来让密度零梯度、压力随温度变，
壁面会出现虚假压力阶跃，HLLC 会把它读成一股力（实测产生 `max|u| ~ 1e-4` 的假流动）。

若 `T_ghost <= 0`（壁温过低）会在构造时报错，而不是让 `sqrt(T)` 静默产生 nan。

**退化方向不要设等温壁**：1D/2D 网格在某些方向上只有一层单元，那些 patch 没有真实温度
梯度，等温条件会在那里凭空造出法向梯度。退化方向用 `symmetry`（或干脆不写，结构化网格
会自动补 `symmetry`）。

两点必须注意：

- **`outlet` 的 `p` 会真的生效**。它必须与当地初始压力一致，否则会在边界凭空造出
  压力阶跃、波反射回计算域。`tests/data/sod.toml` 曾把右端写成 `p = 1.0`（实际是 0.1），
  在零梯度路径下这个错误不显形，接通 ghost 后 L1 立刻从 0.0025 涨到 0.1077。
  有 `[freestream]` 时这里写 **Pa**，`case/` 除以 `p_ref` 后与 `[initial]` 用的是同一套
  参考量（§5.2）—— 两边都按 SI 填就不会出现「一个说 Pa、一个说无量纲」的错配。
- `farfield` 的入流/出流判断是简化的：严格做法要按 1D Riemann 不变量区分声波方向，
  亚声速出口在强逆压梯度下会与严格解有偏差。

## 8. `[time]` —— 时间推进

| 键 | 类型 | 默认 | 约束 |
|----|------|------|------|
| `scheme` | str | 必填 | `rk4` / `ssp_rk3`（M1） / `euler`（M3，隐式伪时间） / `dual_time`（未实现） |
| `cfl` | float | 必填 | `> 0`；`scheme="euler"` 时含义是**伪时间** CFL（不受显式稳定界约束，上限 `1e4`） |
| `t_end` | float | 与 `max_steps` 二选一 | `> 0`；有 `[freestream]` 时写**秒**，否则写 `t*`（§5.2） |
| `max_steps` | int | 与 `t_end` 二选一 | `> 0` |
| `residual_tol` | float | `1e-8` | `> 0`，L2 相对残差收敛判据 |
| `output_interval` | int | 不设 | `> 0`，每 N 步输出一次；与 `[output] every` 等价（见 §10） |
| `local_stepping` | bool | `false` | **仅稳态**：每单元走自己的 `dt`；时间精度丢失。隐式下恒为逐单元（§8.1） |

`t_end` 与 `max_steps` **至少给一个**；同时给出时以先到者为准。

> **`output_interval` 与 `[output] every` 是同一件事**：两处都写且值不同直接报错，
> 不静默择一。默认「不设」表示只写末态；逐帧输出只对**非结构**网格生效
> （结构化网格的逐帧 `.vts` 未实现，给了就报错，见 §10）。

### 8.1 `local_stepping` —— 稳态加速

```toml
[time]
local_stepping = true     # 只能用于求稳态
```

开启后每个单元按自己的 `V_i / Σ(|u·n|+a)_f A_f` 走步，远场大单元不再被边界层密单元
拖慢。**时间精度丢失**：各单元推进的物理时间不同，`IntegrationReport.time` 只记
「最慢单元」的时间。

适用：稳态问题（解与路径无关，可与文献的稳态结果对比）。**不适用**任何依赖瞬态的
过程（激波传播、涡脱落）—— 那会得到一条不存在的「时间」轨迹。

> **隐式（`scheme = "euler"`）下这个开关不起作用**：`integrate._step_sizes` 的分支是
> `if implicit or options.local_stepping` —— LU-SGS 的块对角要按各单元自己的 Δτ 构造，
> 所以隐式**恒**用逐单元步长。在该路径上显式写 `local_stepping = false`（想关掉局部
> 步长）会**报错**而不是被静默忽略；写 `true` 冗余但无害，不写也没问题（默认就是 false）。
> 要时间精度请改用显式 scheme（`rk4` / `ssp_rk3`）。

## 9. `[numerics]` —— 空间离散

| 键 | 类型 | 默认 | 合法值 |
|----|------|------|--------|
| `flux` | str | `"hllc"` | `hllc`（默认）/ `roe`（+Harten 熵修正）/ `van_leer`（FVS）。`hanel` 未实现，配了报错 |
| `reconstruction` | str | `"first_order"` | `first_order` / `muscl` |
| `limiter` | str | `"minmod"` | `minmod` / `van_leer` / `van_albada`（仅 `muscl` 时生效） |
| `gradient` | str | `"lsq"` | `green_gauss` / `lsq`（**仅非结构网格**） |
| `compile` | str | `"off"` | `off` / `all` —— 是否用 `torch.compile` 编译热路径 |
| `max_update_fraction` | float | 缺省关闭 | 正数；逐点限制隐式单步解增量（方案 F，见 §9.2） |

`reconstruction = "first_order"` 时给 `limiter` 抛警告性质的日志（不报错）。

### 9.2 `max_update_fraction` —— 限制隐式单步解增量（方案 F）

**只对 `[time].scheme = "euler"`（隐式 LU-SGS）生效**：显式格式没有「一次解出来的 ΔU」
可缩放。给出正数时，每个伪时间步在应用 ΔU 之前按点缩放它，使

$$
\max\left(\frac{|\Delta\rho|}{\rho},\ \frac{|e_{\text{new}}-e_{\text{old}}|}{|e_{\text{old}}|}\right)
\le \texttt{max\_update\_fraction}
$$

其中 $e = E - \tfrac12 |\mathbf m|^2/\rho$ 是内能。**通量与残差一个字节都没动**，所以面通量
仍然成对、不破坏守恒 —— 这与「夹值 / 冻结状态」那类后处理有本质区别（后者会破坏通量
成对性）。机理与依据见 [ADR 0006](adr/0006-positivity-at-high-mach.md) §3.2/§5 D5，
实现见 `solver/time/euler.py::ImplicitEuler._limit_update`。

因为因子同时约束了内能的相对变化，$e_{\text{new}} \ge (1-f)e_{\text{old}} > 0$ 成立，
所以**缩放之后 $p = (\gamma-1)e$ 必然为正**，这一步不依赖任何夹值。

**缺省关闭**（不写即 `None`），关闭时结果与引入本机制前**逐位相同**。SU2 的默认值是
`0.2`。代价必须知道：被压住的点推进变慢，收敛可能变差甚至出现残差平台 —— 所以运行时
必须把这些统计打出来（`run` 会在输出里多一行「解增量限幅 … 被缩放 N 单元·步 最小因子」），
**不许静默**。

**`reconstruction = "muscl"` 必须配 `[time].scheme = "ssp_rk3"`**（由 `case/parse.py`
在解析阶段校验）。MUSCL 的单调性保证只在 SSP 时间推进下成立：经典 RK4 非 SSP，会在
下一步引入新极值，把限制器压住的振荡放回来。这一条直接拒绝，不等到结果看着不对才
发现。

**两种网格都支持 `muscl`，但内部走两套不同的斜率**：结构化网格用逐轴差分（需要
逻辑维度），非结构网格用 Green–Gauss 梯度（只需要面几何）。差别与限制见
[docs/theory/unstructured_fvm.md](theory/unstructured_fvm.md)；对用户而言配置写法
完全一样，不必按网格类型换字段。

限制器强度也按网格类型略有不同：`minmod` 在两种网格上都严格满足离散极值原理；
`van_leer` / `van_albada` 更锐利，但允许轻微越界（压缩区里限幅因子大于 minmod）。

### 9.1 `gradient` —— 只在非结构网格上生效

`gradient` 选择非结构网格上的**梯度算子**。它影响两处，都必须记住：

1. **MUSCL 重构**的面斜率（`reconstruction = "muscl"` 时）。
2. **粘性通量**的法向梯度修正项里的 `∇̄φ`（`model = "navier_stokes"` 时）。
   这条路径与重构无关 —— 即使 `reconstruction = "first_order"`，粘性通量仍然用它。

结构化网格走逐轴差分（`mesh.shape`），不看这个键 —— 显式给出时会**直接报错**
（`case/parse.py`），避免「配了但不生效」。因此在**结构化**网格上，粘性通量的梯度固定是
Green–Gauss（正交网格上 GG 已经精确，不受影响）。

歪斜的非结构网格上建议试 `lsq`：`viscous_flux` 的法向梯度分解（Ferziger–Perić）里，
正交差商部分只依赖两点值，切向修正部分才依赖梯度算子 —— 所以低质量的 GG 在强歪斜网格上
会通过修正项渗透进来。

| 取值 | 做法 | 状态 |
|------|------|------|
| `green_gauss` | 闭合面积分 + 法向投影比插值 | 已实现，边界单元偏耗散但稳健 |
| `lsq`（默认） | 逆距离加权最小二乘（arXiv:2111.02182 的 `LS(q)`，**q=1**） | 已实现，边界单元更准 |

两者在 `stru_hdf`（69 412 六面体）上的实测（相对误差，均值 / 最大值）：

| | 线性场 | tanh 场 | 内部单元 | **边界单元** |
|---|---|---|---|---|
| `green_gauss` | 6.7e-2 / 5.3e-1 | 2.50e-1 / 5.83e-1 | 2.12e-2 | **4.62e-1** |
| `lsq` | **1.7e-14 / 1.2e-13** | 1.03e-1 / 2.26e-1 | 2.13e-2 | **1.78e-1** |

`lsq` 对线性场精确（GG 在歪斜面处不是），边界单元误差降 **2.6 倍**，代价是每次梯度
约 2 倍耗时（8 ms → 16 ms）。

**为什么现在默认改成 `lsq`（q=1）**：原默认是 `green_gauss`，理由是 `lsq`（当时 q=3）
重构出的**面状态**更容易越过正性边界。`forestage` 20 步实测（**q=3 时代**）：

| 梯度 | 正性回退 | p_min |
|------|----------|-------|
| `green_gauss` | 关 / 开 | +0.5572 / +0.5580 |
| `lsq`（q=3） | 关 / **开** | **−0.0235** / **+0.2715** |

改判依据来自双椭球 Ma=10 算例（f32+cuda、隐式、CFL 0.01→20、一阶 Roe）：
q=3 的 `lsq` 在 53 步崩，而 **q=1 跑到 870 步、残差降 131 倍**（`2.39e6 → 1.83e4`），
与「关掉非正交修正项」的 875 步持平。机理是贴壁薄片的长宽比 82~118、邻单元中心距
跨 320~390 倍，`|d|^-3` 让近邻权重比远邻大 ~5e7 ⇒ 法方程实质由一条约束主宰。
q=1 的精度代价为零（二次场上内部单元相对 L2 与 q=3 同量级，均在 f64 舍入级）。
详见 `CHANGELOG` 的 `[Unreleased]`。

**仍未复验的两点**（改默认时必读）：

1. `forestage` 上「二阶 MUSCL + lsq」的正性表现**没有用 q=1 重跑过**，上表是 q=3 的
   结论，不能直接外推；
1. 原先的结论「非结构二阶可用于 `t* ≲ 0.5`」没有随默认值一起放宽。

若某个算例在 `lsq` 下反而不稳，显式写 `gradient = "green_gauss"` 即可回退。

### 9.2 `compile` —— `torch.compile` 加速

`compile = "all"` 在 `integrate` 之前给三个热路径函数挂上 `torch.compile`（`EOS`、
粘性通量、残差装配），使它们**合进同一个 graph**。

**收益随网格规模增长**（f32/cuda、cfl 0.9、走真实 CLI）：

| 算例 | 单元 | 不编译 | `compile = "all"` | 倍数 |
|---|---|---|---|---|
| `plate.cgns` | 109,668 | 35.0 ms/步 | **24.7 ms/步** | 1.42× |
| `project1.cgns` | 399,168 | 145 ms/步 | **42 ms/步** | 3.45× |

网格越小，每步里"与规模无关的固定开销"占比越高，融合能省的就越少。**小算例不值得开**。

三条必须知道的：

1. **只有 `all` 值得用。** 单独编译 `eos` 反而更慢（151 vs 145 ms/步）—— 一次 D2H 读回加
   三个小 kernel 被拆进独立 graph，只多了调度开销。跨函数融合只在同一个 graph 里发生，
   所以单编的三项（1.63× / 1.39× / 1.04×）合起来才有 3.45×。因此不暴露细粒度取值。
2. **不再逐位可复现。** 融合改变了浮点运算顺序；`index_add_` 在 GPU 上本来就是原子加。
   实测 100 步后 `T_wall` 差 0.06%。**不要**在逐位回归（ADR 0004 基线）时打开它。
3. **首次调用才编译，且 Inductor 有磁盘缓存。** 冷缓存约 13 s，之后约 2 s。计时脚本
   要把首次调用单独计时，否则量到的是编译时间；也不要用"200 步"这种短跑判断收益
   （会被首次编译吃掉）。

实现在 `solver/torch_compile.py`，模块文档记了三个实现坑（别名替换、类方法描述符绑定、
粒度选择）。

## 10. `[output]` —— 输出

| 键 | 类型 | 默认 | 说明 |
|----|------|------|------|
| `dir` | str | `"output/<name>"` | 相对算例文件目录 |
| `format` | str | `"vts"` | `vts` / `vtu` / `both` |
| `fields` | list[str] | `["rho","u","p"]` | 合法项：`rho` `u` `v` `w` `p` `T` `Mach` `E` |
| `residual_csv` | bool | `true` | 写 `residual.csv` |
| `pvd` | bool | `true` | 写 ParaView 时序索引 `series.pvd` |
| `every` | int | 不设 | 每隔多少步写一个场快照（须 `> 0`）；不设则只写末态 |

**写出的场量是「有量纲」的**（除非算例没有 `[freestream]`）。求解器内部一律无量纲
（ADR 0003），但写盘前按参考量还原，ParaView 里直接读到 Pa / K / m·s⁻¹：

| 字段 | 单位 | 还原系数 |
|------|------|----------|
| `rho` | kg/m³ | `× rho_ref` |
| `u` `v` `w` | m/s | `× U_ref`（= 来流声速 a∞） |
| `p` | Pa | `× p_ref`（= γ p∞） |
| `T` | K | `× T_ref`（= T∞） |
| `E` | J/m³ | `× p_ref`（能量密度） |
| `Mach` | — | 无量纲比值，换算前后一致 |

参考量由 `[freestream]` 推出（§5.2），运行时日志会打印一行 `参考量: …`，可据此反算回
无量纲值。**没有 `[freestream]` 的算例**（纯无量纲，如 1D 激波管）无从推导参考量，输出
保持内部无量纲值 —— 这是唯一会看到无量纲场的路径。

`format` 与网格维度耦合：结构化网格写 `vts`，非结构写 `vtu`；不匹配时 `both` 只写合法的一种并记日志。

**`every` 当前只对非结构网格生效**：末态场对非结构只写 `.vtu`，要看中间过程就必须逐帧
落盘，帧文件名形如 `<name>_000005.vtu`。结构化网格的末态 `.vts` 已能看到场，逐帧输出
尚未实现（还需要帧命名与 PVD 索引）。

`format` 与网格类型是**硬耦合**，不匹配直接报错而不是悄悄换成另一种：`StructuredMesh`
没有单元顶点连接写不出 `.vtu`，`UnstructuredMesh` 没有逻辑维度写不出 `.vts`。
`both` 按网格类型取合法的那一种。这个判断在**推进开始之前**做 —— 跑完几千步才发现
写不出场是最浪费的一种失败。

产物按网格类型分两种：

| 网格 | 末态（总是写） | `every` |
|------|----------------|---------|
| 结构化 | `<name>.vts` | **报错**：逐帧 `.vts` 尚未实现 |
| 非结构 | `<name>.vtu` | 每 N 步一帧 `<name>_000005.vtu` |

- **`every` 只对非结构网格生效，写到结构化算例上直接报错**：静默忽略会让用户以为
  「每 N 步一帧已生效」，直到翻输出目录才发现只有末态。
- **`every` 整除总步数时不重复写末态**：第 5 步既是帧又是末态，只落一个
  `<name>_000005.vtu`，`series.pvd` 里也只有一条记录。
- **`pvd = true`（默认）** 时写 `series.pvd` 时序索引（仅非结构网格；结构化只有末态
  单帧，不写索引）。`timestep` 是**物理时间**而不是步号（文件名里的 `_000005` 容易被
  误读成 `t = 5`），有 `[freestream]` 时已按 `t_ref` 还原成秒（§5.2）；
  `file` 是相对索引目录的路径，整个输出目录搬走仍能打开。
  非结构网格的单帧也写，至少一条记录。
- **非结构网格必须带原始几何**（`points` / `cell_nodes` / `cell_types`）：只有
  CGNS 文件读入的网格有这三样，缺了写不出 `.vtu`，`run` 会在推进前报错。

## 11. `[restart]` —— 可选续算

| 键 | 类型 | 默认 | 说明 |
|----|------|------|------|
| `path` | str | — | 从 `.npz` 读取 `q`，形状须匹配当前网格的**节点数** |

给 `restart.path` 时，`[initial]` 被忽略（不报错，记日志说明）。

## 12. 完整示例

### 12.1 `tests/data/sod.toml` —— 1D 激波管（测试夹具）

> **位置**：该文件实际位于 `tests/data/`，是 `tests/test_sod_e2e.py` 与
> `tests/test_gradient.py` 的**测试夹具**，改动会直接影响 CI。仓库里没有 `cases/` 目录：
> 算例输入一律与测试放在一起。由于 `[output].dir` 相对算例文件所在目录解析（§4.2），
> 文件里的 `dir` 写作 `../../output/sod`（指回仓库根的 `output/`）。下面的内嵌示例按
> 「文件放在仓库根附近」的写法给出，便于复制成新夹具；权威内容以文件本身为准。

```toml
schema_version = 1
name = "sod"

[compute]
device = "cpu"
dtype  = "float64"

[mesh]
kind  = "structured"
dim   = 1
nx    = 400
x_min = 0.0
x_max = 1.0

[physics]
model        = "euler"
gamma        = 1.4
gas_constant = 287.0

[initial]
kind  = "piecewise"
split = 0.5

[initial.left]
rho = 1.0
u   = 0.0
p   = 1.0

[initial.right]
rho = 0.125
u   = 0.0
p   = 0.1

# 八种边界都已实现（wall / wall_no_slip / symmetry / inlet / outlet / farfield /
# supersonic_outlet / periodic，见 §7.1）；这里两端用 outlet 是为了让波自然流出。
[boundary.x_min]
kind = "outlet"
p    = 1.0

[boundary.x_max]
kind = "outlet"
p    = 1.0

[time]
scheme     = "ssp_rk3"
cfl        = 0.5
t_end      = 0.2
residual_tol = 1e-10

[numerics]
flux = "hllc"
# M1 只实现一阶；muscl / limiter 待重构与限制器落地（当前会以 CaseError 拒绝）。
reconstruction = "first_order"

[output]
dir    = "output/sod"
format = "vts"
fields = ["rho", "u", "p", "Mach"]
```

### 12.2 2D 结构化通道（M2 示例，文件尚未提供）

```toml
schema_version = 1
name = "channel2d"

[compute]
device = "cuda"
dtype  = "float32"

[mesh]
kind  = "structured"
dim   = 2
nx    = 200
ny    = 80
x_min = 0.0
x_max = 2.0
y_min = 0.0
y_max = 0.5

[physics]
model        = "euler"
gamma        = 1.4
gas_constant = 287.0

[initial]
kind = "uniform"

[initial.state]
rho = 1.0
u   = 30.0
p   = 1.0

[boundary.x_min]
kind = "inlet"
[boundary.x_min.state]
rho = 1.0
u   = 30.0
p   = 1.0

[boundary.x_max]
kind = "outlet"
p    = 1.0

[boundary.y_min]
kind = "wall"

[boundary.y_max]
kind = "wall"

[time]
scheme     = "euler"
cfl        = 0.4
max_steps  = 20000
residual_tol = 1e-6

[numerics]
flux = "roe"
reconstruction = "first_order"

[output]
dir    = "output/channel2d"
format = "vts"
```

## 13. 校验规则（实现清单）

`case/parse.py` 必须逐条实现（表里的顺序即报错优先级）：

| # | 规则 | 失败类型 |
|---|------|----------|
| 1 | TOML 可解析 | `CaseError` |
| 2 | `schema_version == 1` | `CaseError` |
| 3 | 顶层无未知段；每段无未知键 | `CaseError`（附键名与段落） |
| 4 | 必填键齐全 | `CaseError` |
| 5 | 枚举值合法 | `CaseError`（附合法值列表） |
| 6 | 数值区间（`cfl>0`、`gamma>1`、`nx>=2`、`rho>0`、`p>0`） | `CaseError` |
| 7 | `dim` 与所需 `n*` / `x_min/x_max` 一致 | `CaseError` |
| 8 | `t_end` 与 `max_steps` 至少一个 | `CaseError` |
| 9 | `limiter` 仅在 `muscl` 下生效 | 日志警告 |
| 10 | 网格 patch 名与 `[boundary.*]` 双向一致 | `CaseError`（列出缺失与多余） |
| 11 | `periodic.pair` 互相指向对方 | `CaseError` |
| 12 | `format` 与网格维度匹配 | 日志警告 |
| 13 | `[freestream]` 存在时 `mach` / `pressure` / `temperature` 三键齐全且均 `> 0` | `CaseError` |
| 14 | 给了 `[freestream]` 时，参考量可正常导出（`gamma > 1`、`gas_constant > 0`） | `CaseError` |

**错误信息要求**：必须包含**键路径**（如 `time.cfl`）、非法值与合法范围；TOML **语法**错误
另外带行号（`tomllib` 提供）。语义错误（未知键、越界、枚举非法）**没有**行号可用 —— 伪造一个
比不给更糟，用户会去改一行无关的配置（见 `case/parse.py` 模块文档）。**禁止**只报「配置无效」。

## 14. 版本演进

| `schema_version` | 变更 |
|------------------|------|
| 1 | 本文件定义的初始版本 |

**破坏性变更**（删除键、改语义、改单位）必须升 `schema_version` 并保留对旧版本的显式拒绝消息（提示迁移方式）。**新增可选键不升版本**，但需在本文档与 `CHANGELOG.md` 记录。
