# 变更日志

格式基于 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，
版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

当前阶段为 **M1（1D 可压 Euler 主链路）**，尚无发布版本。所有条目暂列于 `[Unreleased]`。

## [Unreleased]

### Changed（本地 `just check` 的 `type` 改为不阻塞；新增 `just type-changed`）

全仓 basedpyright 要 60–100s，改一两个文件时是纯等待。本地 `check` 里 `type` 改为
**不阻塞**（`-just type`：仍会跑、失败会打印，但不中断后续步骤）；CI 的 `ci` 配方**仍阻塞**
——`.github/workflows/ci.yml` 的 `check` job 调的是 `just ci`，不受此改动影响。

新增 `just type-changed`：只查相对 `origin/main` 的改动 `.py`，实测 6 个文件 **1.2s**
（全量约 90s）；没有改动时**退回全量**，避免「什么都不查」。

**代价（写清楚，别让人误以为门禁变松）**：本地 `just check` 在 type 有错时仍可能返回 0；
改动了容器形状 / 协议 / 公共签名这类**跨文件影响**时，提交前应再跑一次完整 `just type`。

**注意：降级不加速**。`-just type` 只改变「失败是否中断」，全量分析该跑多久还是跑多久；
真正的加速来自 `type-changed`（少查文件）。同步：`AGENTS.md` §5、`docs/TESTING.md` §10。

### Added（格点型的 Dirichlet 边界节点：`wall_no_slip` 恢复可用）

格点型的边界节点**就在壁面上**，`faces.center` 与 `cells.center[owner]` 重合 ——
`viscous.py` 里 `to_ghost = 2*(x_face - x_owner)` 恒为 0，「ghost 按面镜像」的前提
不成立，照跑会静默得到**壁面摩擦恒为 0** 的错解（不报错、不崩、残差照降）。

新增 `bc.DirichletNodes` + `bc.apply_dirichlet`：把壁面节点的速度钉成壁面速度，剪切改由
「内部节点 ↔ 壁面节点」之间的**内部**对偶面给出（那条边 `Δ ≠ 0`）。由
`case.build_dirichlet_nodes` 从 `wall_no_slip` 的 patch 构造，经
`IntegrateOptions.dirichlet` 传给 `integrate`，每步推进后复位。

**必须同时扣动能**：只把动量置 0 而 `E` 不动，等于凭空增加内能 → 壁面升温 → 虚假压力波
扫过全场。实测中心速度会被从 `1.00` 冲到 `0.19`；按
`E ← E − ½|m|²/ρ + ½ρ|u_wall|²` 调整后，压力范围从 `[0.56, 1.31]` 收窄到 `[0.77, 1.05]`。

**验证**（Couette，`tests/data/couette_decay.toml`，22 步到 `t_end`）：

| 配置 | near_wall | core |
|------|-----------|------|
| 无 pin（壁面节点自由） | 1.000 | 1.000 |
| **有 pin** | **0.688** | **1.000** |

`test_fixture_cases.py::test_couette_decay_fixture_decays_and_shears` 的三条断言
（`near_wall < 0.9`、`core > 0.99`、`near_wall < core`）全部满足 —— **没有放宽任何
断言**，两处 `skip` 已恢复。内部面剪应力另有独立核对：线性剖面 `u=y` 下 x 向 264 个
内部面 `τ` 处处 `5.000e-03 = 1/Re`（min = max = mean）。全量 `pytest` 520 passed、
0 skipped。

### Changed（求解器切换到格点型：`build_mesh` 直接产出对偶网格）

`case/build.py::build_mesh` 现在在读完原始网格后**立刻**对偶化：
`kind="structured"` → `build_dual_mesh`，`kind="file"` → `build_dual_mesh_unstructured`。
下游一行未改（它们只认 `Faces` 契约），但语义整体从「单元」变成「节点」：
`Conserved.q` / `volume` / `cells.center` / `shape` 全部是节点口径。

**Euler 算例全部正常**（实测）：

- Sod：密度 L1 `0.00248`（格心基线 `0.00254`），`ρ_min` / `p_min` / `max‖u‖` 逐位一致。
- 收敛阶：`test_convergence_us1d` 的「MUSCL 优于一阶」「细化后误差下降」两条**照旧通过**，
  观测阶没有退化。
- 隐式（LU-SGS）、局部时间步长、正性修正、CLI、`case` 解析与缩放测试全绿。

**`wall_no_slip` 当时被明确拒绝**（不静默降级）：边界节点就落在壁面上，
`viscous.py` 里 `to_ghost = 2*(x_face - x_owner)` 变成 0，「ghost 按面镜像」的前提
不成立，照跑会静默得到**壁面摩擦恒为 0** 的错解。当时的处理是 `case/build.py`
直接报错 + 两处 Couette 用例 `skip`；这个缺口正是靠「贴壁三层必须减速」抓到的
（实测贴壁均值 `1.0000` vs 期望 `< 0.9`），不是靠 golden 漂移。

**该缺口已由上面的「格点型的 Dirichlet 边界节点」条目补齐** —— 拒绝逻辑与两处
`skip` 均已移除，无需再单独跟踪。

**算例契约变化**：`[initial] kind = "file"` 的 `.npz` 里 `q` 从 `(n_cells, 5)` 改为
`(n_nodes, 5)`（1D 是 `4(nx+1)`）。`tests/test_convergence_us1d.py` 的初场生成已改为
按节点给（`np.repeat(q_1d, 4, axis=0)`，与「k 最快」编号一致）。文档见
`docs/CASE_FORMAT.md` §「`[initial]`」。

**性能**：1D 的 DOF 变 `4(nx+1)`（退化方向各 2 层），每步成本约 4 倍；步数只多 9%
（Sod 762 vs 701）。全量 `pytest` 耗时从 ~164s 涨到 ~350s，主要来自这条 Sod 回归。

### Added（非结构 median-dual：`UnstructuredMesh` 的格点型对偶）

`build_dual_mesh_unstructured` 补上非结构网格（CGNS 任意多面体）的格点型对偶构造，
产出语义与结构化版一致（`faces` 是对偶面、`cells.volume` 是对偶体积、`cells.center`
是节点坐标），所以下游同样一行不改。

- 非结构没有轴，对偶面**按边**聚合：一条边由各相邻单元贡献一块子面（边中点 + 两个
  面心 + 单元形心围成的四边形）。**每块子面先统一方向再相加** —— 方向不一致会互相
  抵消，面积偏小但仍为正，几何自检与守恒都看不出来。
- `UnstructuredMesh` 新增 `face_nodes` / `face_node_count`（边只能由面的顶点绕序得到，
  而 `Faces` 不存顶点）。`load_cgns` 与新的 `build_faces_with_topology` 都会填充；
  `FaceTopology` 的字段名用 `sizes` 而非 `count` —— 后者会覆盖 `tuple.count`。
- 边界半面**不按节点归并**：棱/角点上的节点同属多个 patch，混并会让 patch 归属失真。
  `patches` 按「对偶半面来自哪张原边界面」重新分组。
- 自检：对偶体积总和必须等于原网格体积总和（分割而非重采样）。

**验证方式**（`tests/test_dual.py`，6 条）：把规则六面体网格同时喂给两条路径
（张量积构造 vs 按边聚合），对偶体积逐位一致；另有单四面体、总体积守恒、边界面积
守恒、patch 重映射、缺拓扑时报错。

### Added（`mesh/dual.py`：格点型对偶网格构造 `build_dual_mesh`）

把格心型 `StructuredMesh` 转成格点型（node-centered）对偶网格：未知量落到节点，控制体
是以节点为中心的对偶体积。产出的**仍是 `StructuredMesh`** —— `faces` / `cells` 装对偶
拓扑与几何，于是 `assemble` / `viscous` / `cfl` / `jacobian` / `linalg` 一行不改（它们只认
`Faces` 契约，不认「单元」这个词）。

- 对偶面：相邻两节点之间的内界面 + 物理边界上的半面片；内部面在前、边界面
  `neighbor == -1`，契约与格心型一致。
- 对偶体积由面几何**用散度定理反算**，再与张量积解析值比对，不一致即报错。容差随坐标
  量级缩放（`64·eps·|x|/h`）：固定 `1e-12` 会把远离原点的**合法**网格误判成几何错误
  （实测 1D 40 单元：`x∈[1e6,1e6+1]` 相对误差 4.7e-09）。
- `StructuredMesh` 新增可选字段 `points`（顶点坐标）；`build_structured` 现在一并带出 ——
  原来算完就丢，而对偶构造必须以顶点为锚（`cells.center` 是形心，反推不出顶点）。
- **只支持直角张量积网格**；曲线坐标 / 非结构需要 median-dual，直接报错而非静默降级。

新增 `tests/test_dual.py`（22 条）：解析体积值、`Faces` 契约、端到端均匀流零残差、
远离原点网格、拒绝非法输入。

集成时的两点已探明（实测）：`check_mesh` 全套自检对偶网格全绿（含
`strict_geometric=True` —— `check_face_orientation` 默认不跑且只查内部面）；
`check_boundaries` 按 `case.mesh.dim` 补退化方向的 `symmetry`，所以 1D/2D 算例的 6 个
patch 能直接匹配，**无需改代码**。

已知代价：1D 对偶化后节点数是 `4(nx+1)`（退化方向各 2 层），2D 是 `2(nx+1)(ny+1)`，
属「1D 展开成 `(nx,1,1)` 六面体」的直接后果。文档见 `docs/DATA_MODEL.md` §4.6。

**Sod 实测**（`tests/test_sod_node_e2e.py`；400 单元 → 401×2×2 节点，HLLC + MUSCL/minmod
+ SSP-RK3，`t* = 0.2`）：

| 配置 | DOF | 步数 | L1(ρ) | ρ_min | p_min | max‖u‖ |
|------|-----|------|-------|-------|-------|--------|
| 格心（基线） | 400 | 701 | 0.00254 | 0.1250 | 0.1000 | 0.9289 |
| 格点（对偶） | 1604 | 762 | 0.00248 | 0.1250 | 0.1000 | 0.9289 |

精度持平（L1 差 2.5%，属噪声量级，不声称更优）；`ρ_min` / `p_min` / `max‖u‖` 与格心型
**逐位一致** ⇒ 波速与间断强度都对得上。代价是 DOF 4 倍（退化方向）与步数 1.09 倍。
退化方向两层的差异实测 `5.6e-07`（相对），来自 `index_add_` 累加顺序不同 + 浮点非结合，
属舍入而非物理差异 —— 断言因此用相对容差而不是 `== 0`。

### Added（`[numerics] max_update_fraction`：限制隐式单步解增量，ADR 0006 方案 F）

`scheme = "euler"`（隐式 LU-SGS）新增可选的逐点解增量限幅。给出正数时，每个伪时间步
在应用 `ΔU` 前按点缩放它，使

```
max( |Δρ|/ρ , |e_new − e_old|/|e_old| ) ≤ max_update_fraction
```

`e = E − ½|m|²/ρ` 是内能。**通量与残差一个字节都没动**，所以面通量仍成对、不破坏守恒
—— 这正是它与「夹值 / 冻结状态」那类后处理的本质区别（后者破坏通量成对性，ADR 0006 §4
已实证失败）。实现见 `solver/time/euler.py::ImplicitEuler._limit_update`，
入口 `IntegrateOptions.max_update_fraction`，配置键 `[numerics] max_update_fraction`。

**缺省关闭**（不写即 `None`），关闭时与引入前逐位相同 —— 有专门测试钉住。
**只对隐式生效**：显式格式没有「一次解出来的 ΔU」可缩放。

因为因子同时约束内能的相对变化，`e_new ≥ (1−f)·e_old > 0` ⇒ `p = (γ−1)e` 必然为正，
这一步不依赖夹值。

`IntegrationReport` 新增 `limited_cells`（累计被缩放的单元·步数）与
`min_update_factor`（全程最小因子）；`run` 在输出里多打一行统计（ADR 要求「不许静默」）。

实测（dual_ellipsoid，272 232 单元、Ma=10.16、Roe + lsq(q=1)、一阶、隐式 CFL 0.01→5）：

| 配置 / 步数 | 残差 RMS |
|---|---|
| 关闭（基线） | **994 步**在单元 83138 负压中止，崩前 `1.63e4` |
| `0.2`，300 步 | `1.488e6`（与基线 `1.488e6` 几乎相同） |
| `0.2`，1050 步 | `1.32e4` |
| `0.2`，1500 步 | `2.80e4`（回升） |
| `0.2`，2400 步 | **`4.14e3`**（本轮最低） |
| `0.2`，3200 / 4000 / 4800 步 | `3.49e3` / `7.01e3` / `5.75e3` |

统计：前 300 步被缩放 10 152 单元·步（≈34 单元/步）、最小因子 `0.500`；1500 步累计
223 212 单元·步（≈149 单元/步）、最小因子 `0.041`。

⇒ **不崩，且残差仍在降，但呈锯齿式**：1500 步那次回升是暂时的，2400 步到 `4.14e3`
（比无 F 时崩前的 `1.63e4` 还低 4 倍），之后在 `3.5e3 ~ 7e3` 之间波动。被压住的点越来越
多、越压越狠，推进被间歇性阻碍 —— 与 SU2 把 `MAX_UPDATE_FLOW` 当稳定化手段、而非收敛
加速器的定位一致。

**未完成项**：4800 步时运行被主动取消（不是崩溃），所以「更长步数是否继续下降 / 最终能否
达到 `residual_tol`」**未知**，本条目不作收敛性断言。

新增 `tests/test_update_limit.py`（4 条）：关闭时逐位一致且计数为 0、宽松阈值不误触发、
单点打坏时被拦住且 `ρ>0 && p>0`、阈值取 `1e-3` 仍守正性。全量 `pytest` 502 passed。
文档同步：`docs/CASE_FORMAT.md` §9 / §9.2、`docs/theory/unstructured_fvm.md` §8.5。

### Fixed（`scale_mesh` 漏缩 `StructuredMesh.points`）

`scale_mesh` 原先只对 `UnstructuredMesh` 缩放 `points`。`StructuredMesh` 新增 `points`
字段后同一处逻辑必须覆盖两种容器：漏缩会让对偶体积错 `factor^3`，而且**对偶构造的自检
抓不到** —— 它的解析基准也来自同一份未缩的 `points`，会自洽地一起错。实测 factor=1000
时对偶体积和 0.001（期望 1.0），几何自检全绿。现统一为 `replace(..., points=points)`，
`tests/test_dual.py::test_scale_mesh_scales_points_of_structured_mesh` 钉住。

### Fixed（`van_leer` 把亚声速闭式用到单侧超声速状态：Sod 稀疏波尾端的单单元跳变）

`solver/flux/van_leer.py` 此前对**两侧**一律套式 (4.66)/(4.67) 的闭式
`f±_mass = ±¼ρc(M±1)²`，而这个闭式只在 `|M| < 1` 成立。分支判据用的是**面**马赫数
`Mn = M_L⁺ + M_R⁻`，但 `Mn < 1` 推不出单侧 `|M| < 1`：

```
M_L = 0.9, M_R = 1.5  ⇒  Mn = ¼(1.9)² + 0 = 0.9025 < 1
```

按式 (4.64)，`M_R ≥ +1` 时 `M_R⁻ ≡ 0`（下风侧不贡献），套闭式却给出
`−¼ρ_R c_R (M_R−1)²` —— 凭空混入一份下风贡献。现在改为**逐侧**按 (4.63)/(4.64) 分段
（`M ≥ 1` 该侧整块取物理通量、`M ≤ −1` 取零，只有 `|M| < 1` 才用闭式），面判据 `Mn`
只负责「整条通量取上风物理通量」的分支（式 4.68）。这不是新公式：`f±_mass = ρcM±`
是通式，(4.67) 只是它在 `|M| < 1` 的展开。

一致性 `f⁺+f⁻ = F` 不受影响（两处偏差在 `M ≈ 1` 处恰好抵消，`¼[(M+1)²−(M−1)²] = M`），
所以既有断言全部通过 —— 坏的是**迎风性**，不是一致性。

实测（Sod、400 单元、MUSCL + minmod、SSP-RK3、CFL 0.5、`t = 0.2`）：

| 量 | 修正前 | 修正后 | HLLC 参照 |
|---|---|---|---|
| 全场最大 Δρ（位置） | `0.091` @ x=0.5012（**声速点**，M=1.019） | `0.049` @ x=0.8513（激波） | `0.051` @ x=0.8513 |
| ρ 的 L1 | `0.00300` | `0.00288` | `0.00254` |

即稀疏波尾端的单单元跳变消失，最大跳变回到激波处。网格加密 400→800→1600 时该跳变
幅度 `0.060 → 0.014 → 0.006` 单调收敛 ⇒ 是局部错误而非格式发散。

新增测试 2 条（`tests/test_flux_van_leer.py`）：`Mn < 1` 而 `M_R > 1` 时，两个不同的
下风状态必须给出**同一个**通量；`|M| ≥ 1` 的同一状态上 `f⁺+f⁻ = F` 仍成立。
全量 `pytest` 498 passed。

> `dual_ellipsoid` 上此前记录的「van_leer 31 步崩、比 Roe 的 46 步更早」**尚未用本修复
> 重测**，本条目不对该算例作任何断言。

### Changed（`lsq` 梯度的缺省距离权重指数 q 由 3 改为 1）

`gradient.py` 的 `lsq_gradient` / `cell_gradient` 默认 `exponent` 从 `3.0` 改为 `1.0`。
**不新增算例字段**（不是可调参数），生产路径 `viscous.py` 不传该参数即自动采用。

理由（实测，不是文献默认值）：Syrakos 等（arXiv:2111.02182）给出 q = 3 在**结构化/
四边形、形状比接近 1** 的网格上最优，但同一文献指出 q 过大在高长宽比网格上会数值
不稳定。双椭球 Ma=10 算例的贴壁薄片长宽比 82~118、邻居距离跨 **320~390 倍**，
`|d|^{-3}` 下近邻权重比远邻大 **~5e7** ⇒ 法方程实质由一条近邻约束主宰，贴壁单元的
梯度方向失真。

同一算例四种配置（f32+cuda、隐式、CFL 0.01→20）：

| 梯度算子 | 崩溃步 | 崩点单元 | 残差末值 |
|---|---|---|---|
| Green–Gauss（基线） | 121 | 183238 | `2.61e+06`（缓升） |
| `lsq` q=3 | 53 | 70270 | `2.57e+06`（缓升） |
| **`lsq` q=1** | **870** | 83136 | **`1.83e+04`（降 131 倍）** |

精度代价：二次场（`u = x²`，解析梯度 `2x`）上，AR≈50 与 AR≈125 两种网格的内部单元
相对 L2 误差，q=1 是 `9.4e-15` / `4.6e-14`，q=3 是 `6.2e-15` / `1.4e-14`
—— **同量级，都在 f64 舍入级**，无精度代价。复跑方法：`build_structured` 造
AR≈50 / AR≈125 两套网格，取二次场 `u = x²`（解析梯度 `2x`），比较内部单元的梯度
相对 L2 误差。

**同时把 `[numerics] gradient` 的缺省值从 `green_gauss` 改为 `lsq`**（`case/parse.py`、
`case/schema.py`、`solver/time/integrate.py`、`solver/gradient.py::cell_gradient` 四处）。
全量 `pytest` 496 passed，**无需改动任何既有断言** —— 不传 `method` 的用例
（`test_gradient.py` 6 处、`test_viscous.py` 1 处）不依赖 GG 缺省。

`docs/CASE_FORMAT.md` §9.1 的「为什么默认仍是 `green_gauss`」已同步改写：原依据是
`forestage` 上 **q=3** 的面状态越过正性边界（`p_min` 从 +0.5572 变到 −0.0235），
该结论**没有用 q=1 复验**，文档中已标为未复验项，不声称已解决。若某算例在 `lsq`
下反而不稳，显式写 `gradient = "green_gauss"` 可回退。

### Fixed（f32 下单元形心失真：网格几何改为 f64 算完再降精度）

`cell_centroid_from_faces` 用「以坐标原点为锥顶」的散度公式累加形心，单项
`|x_f|·A_f ≈ 6e-8` 而合成量 `V·C ≈ 5e-13`，**相消约 5e3 倍**。而 `_assemble`
此前是在**已转成目标精度**的 `faces` 上算体积与形心，于是 float32 下形心
绝对误差可达单元尺度的 5%～70%（真实 CGNS 网格实测：坐标 ~0.16、单元 ~1e-4，
`|d|` 从 `7.57e-06` 变成 `7.24e-05`，**差 9.6 倍**）。

后果是连锁的：`|d|`、`d̂` 一错，**所有非正交修正项**（`_face_normal_gradient`
的 `[∇̄u − (∇̄u·d̂)d̂]·n`）与 LSQ 梯度权重全部失效。诊断中同一网格的贴壁单元
`|∇u|` 在 f32 下是 `1.16e-01`、f64 下是 `2.46e-10` —— 差 9 个数量级。这种
「几何噪声冒充物理现象」会让所有 f32 诊断结论失效，因此**诊断一律用 f64**。

修复：`_face_geometry` 的 numpy 侧统一 `astype(float64)`；`_assemble` 先构造
一份 f64 的 `faces` 副本算体积/形心，再降到 `runtime.dtype` 产出。几何只在
建网时算一次、不进时间步，f64 的代价是一次性的。

新增 `tests/test_mesh_geometry_precision.py`（5 条）钉住：面几何/体积/形心在
f32 与 f64 间相对差 `< 1e-6`、远原点薄单元仍命中解析形心、产出 dtype 仍遵守
runtime 契约、总体积等于解析值。

用例配置必须让 **`|x| / 单元尺度 ≈ 1.6e3`**（真实 CGNS 的量级）：原点附近的
结构化网格该比值只有 ~7e2，旧路径误差仅 `2e-4`，测不出问题 —— 这正是这个
缺陷长期没被 f32 用例挡住的原因。

### Added（`flux = "van_leer"`：Van Leer 1982 通量向量分裂）

`[numerics] flux` 新增一档 `van_leer`（实现在 `solver/flux/van_leer.py`）。它是文献
所说的 *Van Leer/Hanel scheme* 家族里 **Van Leer (1982) 的标准 FVS**：质量/动量/能量
三分量闭式，满足一致性 `f⁺(U) + f⁻(U) = F(U)`。

`hanel` 仍然**未实现**：Hänel 对能量项/质量项的改进（Imperial 那篇论文的式 4.11）
没有取到原文，照名字猜公式风险太高 —— 枚举值保留、配了照样报「尚未实现」。

8 条单测（`tests/test_flux_van_leer.py`）钉住：亚声速分裂与物理通量逐面相等（随机非
轴向法向）、`Mn = M⁺ + M⁻` 的分支判据、超声速面纯上风、两侧同状态退化为物理通量、
面积线性、近真空到致密的有限性。

**第一版把分支判据写错了，已按教科书修正**：当时用各侧自己的 `M` 判超声速，于是
`M_L ≥ 1`、`M_R < 1` 时 `f⁻(U_R)` 仍走亚声速分支、不为零，**混进了下风贡献**
（`M_L=2.54`、`M_R=0.17` 时通量是 `F(U_L)` 的 99.3% 而非 100% —— 当时还误把它当成
FVS 的固有性质）。Blazek 3rd ed. 式 (4.62)/(4.68) 用的是**面**马赫数
`Mn = M_L⁺ + M_R⁻`：同一对状态 `Mn = 2.37 ≥ 1`，通量严格等于 `F(U_L)`。测试
`test_supersonic_face_takes_upwind_flux_only` 钉住这一条。

实测（`dual_ellipsoid`，Ma=10，cuda+f32）：**31 步崩**，比 Roe 的 46 步**更早**，
崩点 269662。修正面马赫数判据后重测，崩溃步数与崩点**均未改变**。结论：
**耗散更大不等于更稳** —— 那个算例的问题在残差方向，不在耗散量。

理论条目见 [`docs/theory/inviscid_flux.md`](docs/theory/inviscid_flux.md)。

### Changed（给了 `[freestream]` 的算例改用有量纲 SI 输入，`case/` 负责归一化）

ADR 0003 §2.4 写的是「给了 `[freestream]` 就按 SI 读入并归一化」，但
`build_initial` / `build_boundary_regions` 一直**直接使用算例里写的数值**，
于是所有给了 `[freestream]` 的算例都只能写无量纲值（`rho = 1`、`u = 3`、
`p = 1/γ`）—— CASE_FORMAT §5.2 那句「输入换算尚未实现」的告警就是这件事。

现在补上这一步。有 `[freestream]` 时：

| 输入 | 单位 | 归一化 |
|------|------|--------|
| `[initial.*]` 的状态 | kg/m³、m/s、Pa | `÷ rho_ref` / `÷ U_ref` / `÷ p_ref` |
| `[boundary.*.state]` | 同上 | 同上 |
| `[boundary.outlet].p` | Pa | `÷ p_ref` |
| `[time].t_end` | s | `÷ t_ref`（`t_ref = 1/U_ref`） |

换算集中在 `case/build.py` 的 `_nondimensional_state` 与 `_nondimensional_pressure`、
`case/parse.py` 的 `_nondimensional_time`（壁温的 `_nondimensional_wall_temperature`
早就在），送进求解器的仍是无量纲量，AGENTS §2.2 的边界没有移动。没有 `[freestream]`
的算例（Sod 等经典无量纲算例）行为完全不变。

**输出侧的时间跟着同口径**：`residual.csv` 的 `time` 列与 `series.pvd` 的 `timestep`
在有 `[freestream]` 时乘 `t_ref` 写成物理秒（`cli._make_step_callback` 一处换算），
`run` 结束时同时打印 `t*` 与物理秒 —— 否则「算例里写 1.4e-4 s、日志里只有 0.05」
对不上账。CLI 的 `--t-end` 也按秒解释（同样除以 `t_ref`）。

**仍未换算的一处**：`[initial] kind = "file"` 的 `.npz` 守恒量（本身就是无量纲量），
已写进 CASE_FORMAT §5.2。

算例文件全部改成 SI 写法，**归一化后与旧值一致**，因此物理结果不变：
`tests/data/couette_decay.toml`（CI 夹具）改动前后 `build_initial` 的 `q` 最大绝对
偏差 `2.3e-12`（12 位有效数字写盘的舍入），`t_end` 与 `outlet.p` 归一后逐位相同；
`agent_space/` 下 23 个算例同口径改写（该目录被 `.gitignore` 忽略，不进版本库）。

回归测试 `tests/test_case_scaling.py`（7 个用例）：同一物理状态写成 SI 与写成无量纲
时 `q` 必须一致、inlet state 归一成 `rho* = 1 / u* = M / p* = 1/γ`、`outlet.p`
归一化、`t_end` 归一成 `t*`、无 `[freestream]` 时原样透传。

顺带订正了与实现不符的旧表述：`CASE_FORMAT` 的 `case/validate.py`（实际是
`case/parse.py`）、「错误信息必须带行号」（语义错误没有行号，与实现相反）、CGNS
「`case/` 侧接线尚未实现」、内嵌示例的「M1 只实现零梯度边界」；`ARCHITECTURE` 的
「状态：M0」与目录树里「Roe / Euler / write_vtu / write_pvd 未实现」、`MeshSpec` /
`SolverConfig` 等旧模块名；`DATA_MODEL` 的 `SolverState.time` 单位（写的是「秒」，
实际是 `t*`）与并不存在的 `SolverConfig` 容器；`adr/0003` 的「`[freestream]` 必填」
（实际可选，只有 `navier_stokes` 必需）。

### Fixed（隐式下显式写 `local_stepping = false` 改为报错，不再静默忽略）

`integrate._step_sizes` 的分支是

```python
if implicit or options.local_stepping:   # implicit=True 时恒走逐单元
    dt_cell = cfl_dt_per_cell(...)       # 逐单元 Δτ
```

即 LU-SGS **恒用逐单元伪时间步长**（块对角要按各单元的 Δτ 构造），`local_stepping`
只影响显式路径。于是用户在隐式算例里写 `local_stepping = false`（想关掉局部步长、要时间
精度或全局同步步长）时，配置被**静默忽略** —— 实测残差曲线与 `t` 序列逐位相同。

按本仓一贯做法（「配了不生效就拒绝」，参见 `euler` 下给 `reynolds`、结构化网格给
`gradient` 两处），改为 `parse` 期报错并说明改法。

因为该键**默认值本来就是 `false`**，只拦「显式写了 false」这一种；不写不算错。
隐式下写 `true`（冗余但无害）照常接受。

回归测试 `tests/test_case_physics.py::test_local_stepping_false_is_rejected_on_implicit`
覆盖 5 种组合（`euler`/`rk4` × `false`/`true`/不写）；**有效性已验证**：把条件临时改成
`scheme == "never"` 后 `[euler-false-True]` 用例立刻失败。

### Fixed（粘性步长限制没乘 CFL，调 `cfl` 只收紧了一半）

`cfl.cfl_dt_per_cell` 里 `dt_conv` 乘了 `cfl`，但 `_viscous_dt_per_cell` 的返回值**没乘**。
于是用户调 `cfl` 时粘性限制纹丝不动，等效于把粘性那一路的 CFL 硬编码成 1：以为自己在收紧
步长，实际只收紧了对流那一半。

对照 SU2 `SetTime_Step`（`CFVMFlowSolverBase.hpp`）：

```cpp
Local_Delta_Time = LocalCFL * Vol / Max_Lambda_Inv;              // 对流
if (viscous) {
  dt_visc = LocalCFL * K_v * Vol*Vol / Max_Lambda_Visc;          // K_v = 0.25
  Local_Delta_Time = min(Local_Delta_Time, dt_visc);
}
```

CFL 乘在**整个分式**上，对流与粘性共用同一个 CFL。顺带记下口径差别：SU2 的 `K_v = 0.25`
相当于 Blazek 中心格式的 `C = 4` 取倒数，而本仓的 `VISCOUS_SAFETY = 0.5` 是独立口径
（两者都属"更保守"的一侧，未做统一）。

**影响面**：只有**显式**粘性路径会变 —— 隐式路径本就不传 `viscous`（`_step_sizes` 里
`limit_viscous = None if implicit`，依据 Blazek §6.2.4）。显式粘性算例在 `cfl < 1` 时
`dt` 按比例变小（更保守、更慢）。

回归测试 `tests/test_time.py::test_viscous_dt_also_scales_with_cfl`：用 `Re = 1` 让粘性主导，
断言 `dt` 与 `cfl` 严格成正比（5 倍 CFL → 5 倍 dt）；**变异检验**（去掉乘子）立刻失败
（`Expected 0.0352, got 0.01…`）。

### Fixed（`_cell_spacing` 漏算 neighbor 侧，粘性步长被单个单元绑架）

`solver/time/cfl.py` 的 `_cell_spacing`（`Δx = V / max_f A_f`）只按 `owner` 聚合
`max_area`。CGNS 的面-单元方向**不保证**每个单元都出现在 `owner` 侧 —— 一个单元完全可能
所有面都把邻居当 owner，这在拓扑上完全合法，不是畸形网格。这类单元 `max_area` 保持 0，
下面的兜底把它换成 1.0（单位 m²），于是 `Δx = V` 本身，粘性步长按 `V²` 算。

后果是**整个算例被一个单元绑架**。实测（272,232 单元的双椭球网格，`dual_ellipsoid_m10`）
里恰好有 1 个这样的单元：

| | 修复前 | 修复后 |
|---|---|---|
| `Δx` min | 1.393e-9 m（兜底值） | 2.883e-6 m（真实最薄层） |
| `dt` min（CFL=0.01） | 5.678e-13 | 1.393e-11（**提升 24.5×**） |
| 逐单元 dt 的 median/min | 1.9e6 | 7.7e4 |

症状只是「推进莫名很慢」，不报错、不崩溃，极难定位。

修复：内部面同时按 `neighbor` 侧聚合。回归测试
`tests/test_time.py::test_cell_spacing_handles_cell_never_on_owner_side` 手搓
「两个单元、一张面、owner=0 / neighbor=1」的拓扑，断言 `Δx = V/A` 而非 `V/1`；
**变异检验**：关掉 neighbor 聚合，该测试立刻失败（Obtained 1.0 / Expected 4.0）。

**同一模式还有两处，一并修了**（都是「只累加 owner 侧」，Blazek 3rd ed §6.1.4
Eq. (6.20)/(6.21) 明确是「该控制体的**所有**面」）：

- `cfl_dt_per_cell` 的 `total`（对流谱半径和）：漏 `neighbor` 侧 ⇒ 每个单元少算约一半，
  `dt` 偏大约 2 倍（**不够保守**）。修正后本算例（隐式路径，CFL=0.01）`dt` min 从
  1.393e-11 升到 **2.077e-9（+149×）**，逐单元 dt 跨度 1.9e6 → **263**。
- `jacobian._convective_stiffness`（LU-SGS 对角的对流阻尼 σ）：同样漏 `neighbor` 侧 ⇒
  隐式耗散只有应有一半，大 CFL 下对角占优不足。这处是
  `test_jacobian::test_convective_stiffness_matches_cfl_time_step` 这条**既有交叉断言**
  当场抓出来的（它断的是 `σ == cfl/Δτ`，修了 cfl 后立刻报 50.1% 偏差）——该断言的
  docstring 原本就写着「两者必须一致」。修完两者一致到 **1.9e-16**。

三处同源，都源于「谱半径是整个单元面积分，与 owner/neighbor 标记无关」这一点被写成了
`index_add_(0, owner, ...)` 就收工。

**影响面**：`dt`（对流部分）与隐式 σ 对所有算例都减半/翻倍，属**行为变更**。三个算例回归：
`test_time` / `test_local_stepping` / `test_euler_implicit` / `test_lusgs*` / `test_jacobian`
共 53 条全过（无断言需要改）。

### Changed（写出的场量默认**有量纲**）

之前 `.vtu` / `.vts` 里写的是求解器内部的**无量纲**值：`[freestream]` 给 p∞=457.819 Pa、
T∞=57.242 K 的算例，ParaView 里读到的 `p` 是 `0.7143`（= 1/γ）、`T` 是 `1.0`。数值不算错，
但没人能直接用，还得手边放一张参考量表去乘。

改动：

- `postprocess.FieldSelection` 新增 `scales: ReferenceScales | None`。给出时按各自的参考量
  还原（`rho × rho_ref`、`u/v/w × U_ref`、`p × p_ref = γp∞`、`T × T_ref`、`E × p_ref`），
  `Mach` 是无量纲比值、换算前后一致。
- `cli` 的两处写盘（逐帧 `on_step` 与末态）都传 `scales=case.scales`，**这是默认口径**。
- `postprocess` 因此 import `core.scaling` —— `core` 被所有层依赖（ARCHITECTURE §2.1），
  依赖方向不变。

**降级路径**：算例没有 `[freestream]` 时（纯无量纲，如 1D 激波管）参考量无从推导，
`case.scales` 为 `None`，输出保持内部无量纲值。这是唯一会看到无量纲场的路径。

**兼容性**：`write_vts` / `write_vtu` 的 `scales` 默认 `None`，不传时逐位保持旧行为 ——
既有的 postprocess 测试与 `test_cli.py`（其 `_TINY_CASE` 没有 `[freestream]`）全部零改动。

**实测**（`agent_space/dual_ellipsoid` 的 Ma=10.16 算例，跑 1 步后读回 `.vtu`）：

| 量 | 输出值 | 来流物理值（ma10.16.json） |
|---|---|---|
| `p` min | 457.816 Pa | 457.819 |
| `rho` mean | 0.0278712 kg/m³ | 0.0278674 |
| `u` max | 1541.37 m/s | 1541.372 |

即输出现已直接回到物理量；`p` max = 808.9 Pa 是第 1 步弓形激波处的初始瞬态。

**未改动**：`residual.csv` 仍是无量纲残差（`residual_scales` 已存在但未接）。要它也有量纲
是另一件事 —— 残差曲线看的是收敛趋势，量纲对判读帮助不大。

### Changed（更新过时的状态描述：README 状态段重写，「能力规划」节删除）

`README.md` 的状态段还停在「M0 — 工程骨架与契约阶段 …… 当前还不能运行任何算例」，而实际上
1D Euler 与 2D/3D 粘性 NS 都已能跑到出结果。改动：

- **状态段重写**：按模块列已实现内容，并明确「逐模块状态与未实现清单以
  `docs/ARCHITECTURE.md` §7 为唯一准绳」，不再在 README 里复述阶段表（复述必然漂移）；
- **删除「能力规划」一节**（M1–M4 表格）；其中「明确不做」不丢，已并入状态段末尾并指向 §2.2；
- 「快速开始（骨架落地后可用）」去掉括号里的过时限定。

`AGENTS.md` 同步两处（按 §4.6，修改本文件需说明理由 —— 理由是本轮「更新过时文档」的指令，
且这两句会直接误导每个进入仓库的协作者）：

- §1「当前阶段」：`M0 …… solver/、case/、postprocess/ 与 cli.py 的子命令未实现` →
  按 §7 的实际状态描述（M1/M2 链路已打通，M3 推进中，M4 的 `cuda`+`float32` 已提前可用）；
- §7「主干 CI 全绿」的 job 数：`6 个` → **5 个**（`check` / `matrix` / `slow` / `gpu` / `audit`，
  与 `.github/workflows/ci.yml` 实测一致）。

**核对方式**：`ARCHITECTURE.md` §7 的表逐条对过源码与实跑；README 的 CI 注释与实际 5 个 job
一致；`tests/test_*.py` 数量与实际 41 个一致。**未重跑全量 `just ci`**（按用户要求省时）。

### Removed（删除 `cases/` 目录）

仓库不再有 `cases/`：它的两个 toml 在前两个提交里已经分别删除（`plate_m3.toml`）与移入
`tests/data/`（`couette_decay.toml`），删目录时剩下的只是**未跟踪**的运行产物
（`cases/output/plate_m3/`，104 MB，12 帧 VTU + `residual.csv`），随目录一并删除。

删的理由：`cases/` 从来没当过「给人复制的模板库」——两个文件一个 CI 跑不了、一个是被测试
直接驱动的夹具。留着它只会让「算例放哪」有两个答案。

**git 层面这条没有文件变更**（`git ls-files cases` 早已为 0），提交内容是随之修正的文档 ——
它们都指向了已不存在的路径：

- `README.md`：目录树去掉 `cases/`，`tests/` 注明夹具在 `tests/data/`；`pycfd run` 示例
  改指 `tests/data/`（原来那条 `cases/couette_decay.toml` 已失效）。
- `docs/TESTING.md` §2：写明仓库没有 `cases/`、算例输入一律放 `tests/data/`；并声明
  「下文示例里的 case 文件名是规划占位」（`diffusion1d` / `closed_box` / `channel2d`
  从来没有对应文件）。三处示例路径改指 `tests/data/`。
- `docs/CASE_FORMAT.md`：§12.1 的位置说明、§12.2 标题
  （`cases/channel2d.toml` →「2D 结构化通道（M2 示例，文件尚未提供）」）。
- `tests/data/sod.toml` 的头注释不再引用 `cases/`。

### Changed（`cases/` 清空：删 `plate_m3.toml`，`couette_decay.toml` 移入 `tests/data/` 并补门禁）

`cases/` 里剩下的两个文件都不是「给人复制的模板」：

- `plate_m3.toml` —— 399k 单元、依赖 `agent_space/plate/project1_hdf.cgns`（外部 CGNS，
  CI 不可能跑）。删除；它的验证结论（6000 步剖面 vs CESE / 实验，以及梯度修正前后的
  `T_wall` 从 2.366 → 2.607）留在 CHANGELOG 与 `agent_space/plate/` 的分析脚本里。
- `couette_decay.toml` —— 实质是夹具，移到 `tests/data/`；`[output].dir` 改
  `../../output/couette_decay`（与 `sod.toml` 同口径：相对算例文件所在目录解析）。

**新增门禁** `tests/test_fixture_cases.py`（4 条用例，约 0.9 s）：

1. `tests/data/` 非空 —— 为空时参数化会静默变成 0 个用例，等于没有测试；
2. 参数化覆盖每个夹具：解析 → 建网格 → 建边界 → 建初场，并核对
   `build_boundary_regions` 覆盖了**全部**边界面（漏一个要到推进期才炸）；
3. `couette_decay` 按夹具自己的 `t_end` / `max_steps` 真跑完，断言贴壁均值 < 0.9、
   中心均值 > 0.99、状态有限。

**踩到的坑**：最初写的断言是「全局最大速度 < 1」，实测 `1.0000000087` 直接失败 ——
这块算例只跑 400 步，扰动只穿透三层，中心本来就该停在 1.0。改成按 y 坐标分层判
「壁面减速 / 中心不动」。这正是「只断言方向、不断言形状」的边界。

`cases/` 目录随之变空（工作区里的 `cases/output/` 是未跟踪的运行产物，不入库）。

### Changed（测试夹具 `sod.toml` 移入 `tests/data/`）

`cases/` 原来混了两类东西：被测试直接读取的**夹具**，和给人跑的人工算例。
`cases/sod.toml` 属于前者 —— `tests/test_sod_e2e.py` 与 `tests/test_gradient.py` 直接读它
驱动断言，改坏它 CI 就红，但它却和人工算例放在一起。现改为 `tests/data/sod.toml`，
夹具跟随测试走；`cases/` 只剩 `couette_decay.toml`（粘性冒烟）与 `plate_m3.toml`
（文献验证）。

`[output].dir` 相对**算例文件所在目录**解析（CASE_FORMAT §4.2），所以夹具里的 `dir`
从 `output/sod` 改成 `../../output/sod` —— 产物仍落仓库根的 `output/sod`，不会往
`tests/` 里写东西（已实测）。

同步改动：

- `tests/test_sod_e2e.py` / `tests/test_gradient.py`：路径改为基于 `__file__` 的
  `tests/data/sod.toml`，不再从 `REPO_ROOT / "cases"` 拼。
- `scripts/compare_sod.py`：同一份输入，路径与注释、断言消息一并更新。
- 文档：`docs/CASE_FORMAT.md` §12.1（标题 + 位置说明，内嵌示例仍按「放在 `cases/` 时」
  的写法给出以便复制）、`docs/ARCHITECTURE.md` §数据流示例、`docs/TESTING.md` §2
  （目录树补 `data/`，并说明其余子目录仍是规划态、实际平铺）、`README.md` 命令示例
  （原来的 `cases/sod.toml` 与不存在的 `cases/channel2d.toml` 都会失败）。

**验证**：`pytest tests/test_sod_e2e.py tests/test_gradient.py -q` → 29 passed；
`pycfd run tests/data/sod.toml --max-steps 5` 的产物落在仓库根 `output/sod/`，
`tests/data/` 下没有生成 `output/`。

### Changed（粘性梯度重构的边界面面值改用 ghost 中点，贴壁单元梯度不再减半）

`gradient.face_values` 的边界面行固定取 owner 值（零梯度口径），而 `solver/bc.py`
落地后 `wall_no_slip` / `inlet` / `outlet` / `farfield` 都已有**真实** ghost。两个口径
并存的结果是：贴壁单元对线性场的 Green–Gauss 梯度只有精确值的一半
（`docs/theory/unstructured_fvm.md` §2.1 的推导），而那半个梯度正是
`viscous._face_normal_gradient` 的非正交修正项要用的 ``∇̄φ`` 切向部分。

`face_values` / `green_gauss` / `cell_gradient` 新增 keyword-only ``ghost`` 参数：给出时
边界面面值取 ``(owner + ghost) / 2`` —— ghost 关于面心镜像，中点即面心的线性重构值，
与 `viscous._average_boundary_with_ghost` 同一口径。`viscous_flux` 现在把 ghost
一路传下去。

**边界通量不动**：`assemble` 里 HLLC 的左右状态仍是「owner 中心值 / ghost」。黎曼问题
定义在两侧极限值上，换成中点会让壁面 ``(q_L+q_R)/2`` 不再反对称，无滑移壁的质量通量
立刻不为零（`test_bc.py::test_no_slip_mass_flux_is_zero` 会抓到）。面值只供梯度重构。

缺省 ``ghost=None`` 逐位保持旧行为：Euler 的 MUSCL 路径（`reconstruct.py`）与无 ghost
的粘性调用都不受影响，`test_gradient_of_boundary_cell_is_known_biased` 仍是缺省口径的
characterization。

**收益**（正交 32 单元网格、float64、Sutherland、Re=100、Pr=0.72，取与 no-slip 自洽的
``u = sin(πy)``）：

| 量 | 精确 | 缺省口径 | 给定 ghost |
|---|---|---|---|
| ∂u_x/∂y @ y=0.0625 | 3.0812 | 1.4419（−53.2%） | 3.0026（−2.6%） |
| `viscous_flux` 内部面 max\|Δ\| | — | — | 6.5e-3（通量量级 1.3e-2） |

贴壁单元梯度从「误差过半」回到近二阶，近壁内部面通量随之变化约半个量级 —— 即这条
改动**不是** no-op，只是既有断言恰好都绕开了它（均匀场或无 ghost）。

**已知限制**：中点只对「关于面心镜像」的 ghost 有几何依据（`wall_no_slip` / `wall` /
`symmetry`）；`inlet` / `farfield` 的 ghost 是外部状态而不是某个位置上的状态，那里取
中点只是一阶外推，见 `gradient.py` 模块文档。MUSCL 路径尚未接 ghost，记在
`docs/TODO.md`。

**验证**（venv 内的 `python3`，torch 2.12.1）：

- 新增 `test_boundary_face_value_uses_ghost_average`、
  `test_gradient_of_boundary_cell_is_exact_with_ghost`、
  `test_ghost_shape_mismatch_is_rejected` 三条（`tests/test_gradient.py`）全绿；
  既有的 `test_gradient_of_boundary_cell_is_known_biased` 同时保持通过 —— 两条成对。
- `test_viscous.py::test_ghost_is_passed_into_gradient` 钉住**接线本身**：把
  `ghost=ghost_velocity` 改成 `ghost=None` 后该测试立刻失败（已实测），还原后通过 ——
  没有它，删掉接线不会有任何测试变红。
- `just ci` 全绿：**456 passed, 2 deselected**（128 s），含
  `test_viscous_analytic.py` / `test_viscous_integration.py` 的端到端断言；另含
  ruff check / format --check、basedpyright（0 errors）、lizard（Warning cnt 0）、
  detect-secrets、Markdown 行宽。

### Fixed（粘性通量在边界面的面心值没用 ghost，导致能量凭空流失）

`viscous_flux` 里 `vel_face = _to_faces(prim.vel, faces, cells)`：`_to_faces` 靠
owner/neighbor 两侧插值，而**边界面没有 neighbor**，退化成直接取 owner 值。于是静止
无滑移壁上的面心速度 = `u_owner` ≠ 0，能量通量里的 `-(τ·u_face)·n` 就凭空做功：
壁面剪应力 `τ_w` 是真实的（法向差商给了正确的 `τ_w`），乘上**本应为零**的壁面速度，
把动能当成对外输出抽走。

无滑移壁的 ghost 速度是 `-u_owner`（`bc._no_slip`），面心取 `(owner+ghost)/2` 恰为 0；
对称面的 ghost 只反法向分量，平均后法向为 0、切向保留 —— 两类壁都对。新增
`_average_boundary_with_ghost` 统一处理，`temperature_face` 同样修正。

**验证**（四壁 `wall_no_slip` 封闭盒 + 均匀流，解析解 `T_final = T0 + U²/2c_v` = 1.28，
30000 步、残差 ~1e-15、`u ≡ 0`）：

| 版本 | T | T 偏差 | 总能量漂移 |
|---|---|---|---|
| 修复前 | 1.239814 | −3.14% | +5.43% |
| 修复后 | 1.268845 | −0.87% | +3.33% |

A/B 用 `git stash` 精确回滚单个文件得到，两次都收敛到机器精度。

**注意这两组数字不能读成「本修复让能量守恒变好了」**：后续查明残余的 3.33% 与壁面通量
无关 —— 同一算例改用显式 `rk4` + 全局 Δt 推进，能量守恒到 **1.94e-14%**，说明壁面
（含本修复）本来就不漏能量。5.43% → 3.33% 的差异更可能只是修复改变了残差、从而改变了
这条**不守恒推进**的走法。

3.33% 的真正来源已查明：隐式推进强制逐单元伪时间步长 Δτ，内部面通量因
`Δτ_owner ≠ Δτ_neighbor` 不再成对抵消。这是「局部时间步长只保证稳态解、不保证推进过程
守恒」的固有性质，详见 issue #1（附 arXiv:1905.09705 等文献）。

**本修复的正当性不依赖那两个百分数**：无滑移壁的面心速度按物理必须为 0，`_to_faces`
在边界退化成取 owner 值本身就是错的。

**过程中的两个错误，记录以免重犯**：

1. 最初用 `couette_decay.toml` 做 benchmark，得出「能量丢失 19%」—— 但那个算例的 x
   两端是 `outlet`，**不是封闭域**，19% 是正常流出量。拿开口算例测绝热壁守恒，结论
   无效。
2. 一度把根因归给「Jaccobian 里壁面粘性缺失」，方向错了：那是 LHS，不改变残差的守恒性。

### Added（残差增量写盘 + 周期性出图）

`write_residual_csv` 是「跑完一次写」的：6000 步要跑十几分钟，**这十几分钟里输出
目录是空的**，`tail -f` 看不到任何东西，只能在结束时才知道趋势。新增：

- `postprocess.ResidualLog`：每写一行就 `flush`，运行中 `tail -f residual.csv`
  立刻能看见趋势。结束时不再拿 `report.history` 回灌重写 —— 那样会把已有内容整个
  重写，中途被 kill 反而丢数据。
- `postprocess.plot_residual`：半对数残差曲线，强制 `Agg` 后端（无显示环境可用）。
  matplotlib 走函数内 import + `MissingOptionalDependency`（AGENTS §2.5）。
- **横轴用 `step` 而不是伪时间 `t`**：`local_stepping` 下 `t` 按最慢单元推进，既不是
  物理时间，也和「每 N 步一帧」对不上。`_with_progress` 的 docstring 早就写了这条，
  图里却用错了 —— 已改。
- 画图失败**只警告一次、不中断推进**：不能因为没装 matplotlib 就把几十分钟的算例
  扔掉。

接线：`[output] every = N` 时每 N 步刷新一次图；没有逐帧输出时按 `max_steps // 10`
分档（`plot_every` 与 `every` 分开，正是为了这种情况）。

实测 plate_m3（399k 单元、6000 步）：12 帧 vtu + 6000 行 CSV（增量）+ 每 500 步
刷新一次的 PNG。

### Added（隐式伪时间的 CFL 爬坡）

`[time]` 新增三个字段，默认 `0.01 → 10`、1000 步：

```toml
cfl_ramp_start = 0.01
cfl_ramp_end   = 10.0
cfl_ramp_steps = 1000   # <= 0 关闭，退回 cfl 定值
```

冷启动直接给大 CFL 会在边界层前缘单元炸掉（实测 399k 平板：固定 `cfl=5` 20 步内
出 `rho < 0`），爬坡是稳态推进的标准做法。

实现要点：

- **几何插值**而不是线性：`0.01 → 10` 跨三个量级，线性会让前 90% 的步数都停在 1
  以下，白白浪费；几何每步乘固定比例 `(end/start)^(1/steps)`。
- **只对隐式生效**（`scheme="euler"`）。显式格式的 CFL 有稳定上限（≤ 2），爬过去是
  发散而不是加速，所以 `_ramp_cfl` 对显式返回 `None`，保持定值。
- `pseudo_cfl` 给出时不爬坡 —— 那是调用方对隐式步长的显式覆盖，优先于 ramp。
- 爬坡启用时 `cfl` 不再生效（只在 `cfl_ramp_steps = 0` 时有意义）。

**影响既有测试**：6 个 `test_euler_implicit` + 1 个 `test_lusgs_analytic` 用例量的
是「给定 CFL 下步进器的收敛性」，默认爬坡会让 `cfl=50 也能 600 步收敛` 这类断言
失真。它们现在显式 `cfl_ramp_steps=0`，把被测量钉死在固定 CFL 上。

**验证范围**：`_ramp_cfl` 的公式有单元测试；**主循环接线**在小网格上实测过 ——
开/关爬坡的 ``t`` 差三个量级，相邻步增量比 ``1.00693167`` 与理论
``(10/0.01)^(1/1000)`` 逐位相同（已固化为
``test_cfl_ramp_is_wired_into_the_main_loop``）。

**未验证**：399k 平板算例的端到端收敛（三次运行都被执行窗口杀掉）—— 那回答的是
「这个算例能不能收敛」，与爬坡功能是否接对无关。

### Fixed（边界面 Jacobian 按**真 ghost** 线性化）

`jacobian.build` 原先对所有边界面硬编码 `q_L = q_R = q_owner`（零梯度），而
`assemble` 在有 `face_states.ghost` 时**用的是真 ghost**。两者不是同一个线性化点，
于是 LHS 与 RHS 是两个不同的 Jacobian —— modified Newton，**收敛变慢而不报错**。

定量对账（6 单元链，`apply(jac, δ)` vs 真实残差的 `jacrev`）：

| ghost | 相对误差 |
|---|---|
| 零梯度（旧测试默认） | `2.854e-16` |
| 固定 ghost（等价 `inlet`） | `1.819e-01` |

为什么 CI 没拦住：`test_jacobian.py` 的验收断言调用的是
`assemble(inner, faces, gamma=GAMMA)`（**不传** `face_states`），两侧都走零梯度，
所以永远相等。

本次改动：

- `build(...)` 新增 `ghost_states`（边界面外部状态）与 `boundary_linearization`
  （`"zero_gradient"` 默认 / `"fixed"`）。`"fixed"` 时 `∂q_ghost/∂q_owner = 0`，
  边界面贡献只剩 `J_L`。注意**线性化点**也要用真 ghost —— 只改链式项而 `q_R` 仍取
  owner 拷贝，求出的偏导仍在错误的点上算。
- 默认 `"zero_gradient"` 保持行为逐位不变（原有 6 条测试全绿）。
- 新增 `test_boundary_blocks_follow_real_ghost_states`（转绿）。
- 新增 `test_boundary_blocks_follow_mirrored_ghost_states` 并标 `xfail(strict=True)`
  —— 镜像 ghost（`wall_no_slip` / `symmetry` / `pair`）的 `∂q_ghost/∂q_owner`
  **非零**，需要逐面求导接口（`ghost_fn` 是整块的，直接 `jacrev` 会得到
  `(n_bnd·5, n_cells·5)` 稠密矩阵，399k 单元不可行）。这条钉住缺口，修好后会自动变红。

**接线已完成**（同轮后续提交）：`bc.make_ghost_jacobian_fn` 用逐面 `vmap(jacrev)`
给出每张边界面 ghost 对自己 owner 的 `(5,5)` 偏导；`integrate` 把它与
`face_states.ghost` 一起塞进 `IntegrateOptions` / `ImplicitOptions`，`euler` 在每次
重建 Jacobian 时现算并传给 `build`。`BoundaryGhost.gradient` 因此从标量权重升级成
逐面 `(n_boundary, 5, 5)`，镜像类 BC 也能表达。

踩到并钉住的坑：EOS 的正性检查 `bool((values > 0).all())` 是数据相关的 Python 分支，
被 functorch 抓成「data-dependent control flow」。合成网格上的镜像测试用的是自写的
ghost 函数、绕过了 `eos`，所以全绿也拦不住 —— 只有跑真实算例（44k 张边界面走
`_reflective`）才会炸。现在加 `eos.PositivityChecksDisabled` 在该段临时关掉检查，
并补 `test_ghost_jacobian_fn_matches_autograd` 走真实分派路径。

### Added（隐式推进的两处稳定化：`omega` 隐式耗散 + Δτ 不再计粘性）

平板细网格上隐式 CFL 一直卡在 ~2（`cfl=5` 在前缘单元负压中止）。读 Blazek
《CFD: Principles and Applications》§6.2.4 后确认，缺的是**两处稳定化**，
和「一阶 Jacobian 不含 MUSCL」无关：

1. **隐式耗散 `½ω·σ_i·I`**（式 6.58 的 `½ω(r̂c)_i`，经典 `1 < ω < 2`）。新增
   `IntegrateOptions.omega`（默认 `None` = 不开，行为逐位不变），给定时把对流谱半径
   加进块对角，大 CFL 下保持对角占优。
2. **隐式时 Δτ 不再计入粘性扩散限制**。§6.2.4 原文：「the viscous eigenvalue should
   be omitted, since the viscous terms are already contained in the implicit
   operator」。粘性刚度已进块对角，再拿它限 Δτ 是**双重保守**。

实测（平板细网格 399k 单元、f32 GPU、`jacobian_every=20`、`omega=1.5`）：

| 配置 | 结果 |
|---|---|
| 改前（无 ω，Δτ 含粘性） | CFL 卡在 ~2；`cfl=5` 前缘单元负压中止 |
| cfl=10, ω=1.5 | 20 步稳，`t=8.08e-4` |
| **cfl=100, ω=1.5** | **20 步稳，`t=8.03e-3`**（Δτ 真的放大 10×） |
| cfl=100, ω=1.9 | 亦稳（ω 越大耗散越多） |
| **cfl=100, 200 步** | `res` 2.2e3 → 143，`t=6.50e-2` |

对照：修之前 `cfl=2` 走 3000 步才把 `t` 累到 `6.4e-3`。**每步推进的伪时间差约 30 倍。**

**一处结论更正**：上一条条目里写的「`cfl = 5/20/100/500` 步数完全相同（357）」是**改动 1
之前**的测量结果，当时两档 `Δτ` 都被粘性下限夹住，所以步数恰好相等，看着像「CFL 饱和」。
去掉粘性夹持后 `Δτ` 真的随 CFL 放大，两档给出 **547 vs 472 步**，不再相等。
这是正确行为（`Δτ` 越大，到同一残差水平越少步），但那句「饱和」作为**判据**不再成立 ——
`tests/test_lusgs_analytic.py` 里已改为断言「加大 CFL 不劣化」。

**另一个实测边界**：`Δτ` 去掉粘性限制后，纯扩散算例在 `cfl=100`、**无 ω** 时会发散
（负密度中止）。也就是说大 CFL **必须**配 ω —— 这正是 Blazek「CFL 1e4–1e6 靠 ω
控制收敛」的含义，ω 不是可选装饰。

顺带把 `ImplicitEuler` 的算子旋钮打包成 `ImplicitOptions`（gamma / flux /
jacobian_every / viscous / omega）——再平铺一个参数就越过 lizard 的 6 个上限。

新增 4 条测试：ω 改变对角阻尼（且只动对角、方向为负）、ω 不扰动精确稳态、
ω 不改变收敛到的解（解析稳态 `u≡0`）、`_convective_stiffness` 与 `cfl.py` 的
`σ = 1/Δτ` 同口径交叉断言（ADR 里声明过的那条）。

`just ci` 全绿：444 passed（原 440），basedpyright 0 error，lizard 无超限。

### Added（粘性刚度进块对角：大伪时间 CFL 现在可用）

`jacobian.build` 新增可选参数 `viscous=`，把粘性贡献以**标量谱半径**加进块对角，
`left` / `right` 仍是纯无粘的 —— 块的支撑不变，**不需要扩到两跳**。

依据 Blazek *CFD: Principles and Applications* (3rd ed)：

- **式 (6.19)** 粘性谱半径 `r̂v = max(4/3, γ/Pr)·(μ/ρ)·S²/Ω`；
- **式 (6.51)** 对角块里粘性只以 `Āv·S ≈ r̂v` 出现，不进 L/U。

换到本仓口径（`R = dU/dt` 已除体积）：`s_i = max(4/3, γ/Pr)·ν_i·Σ_f A_f²/V_i²`，
然后 **`diag -= s_i·I`**。

**符号踩过坑**：粘性在 `∂R/∂U` 里是负贡献（扩散是阻尼），必须 `-=`。初版写成 `+=`，
于是 `d = -diag + I/Δτ` 里的阻尼变成反阻尼，实测 `cfl=5` 立刻压力变负。

实测（双周期盒剪切波，N=16 / Re=100，`residual_tol=1e-3`）：

| 方案 | 步数 | 最终 A/A₀ |
|---|---|---|
| rk4 cfl=0.8 | 799 | 9.9e-4 |
| euler cfl=1 | 566 | 9.7e-4 |
| euler **cfl=5 / 20 / 100 / 500** | **357**（四档完全相同） | 9.8e-4 |

四档大 CFL 给出**相同**步数 = **CFL 饱和**：限制收敛的已是物理与算子质量，
不是稳定性。这是补之前做不到的 —— 当时 `cfl=5` 就发散。

新增 1 条单元测试（刚度非负、与 `1/Re` 成正比）并把 `test_lusgs_analytic.py` 里
「记录已知限制」的用例翻转成正向的「大 CFL 稳定且饱和」。

`just ci` 全绿：440 passed（原 440），basedpyright 0 error，lizard 无超限。

### Added（在有解析解的算例上验证隐式 LU-SGS）

`tests/test_lusgs_analytic.py`：复用 `test_viscous_analytic.py` 的双周期盒剪切波
（`u = U0 e^{-nu k^2 t} cos(ky)`，解析稳态是 `u ≡ 0`），把隐式路径钉在解析解上。

两条可判定的参照：

1. **`viscous = None` 时剪切波是 Euler 的精确稳态** → 隐式必须逐位不改动它。
   实测 `A/A0 = 1.000e+00`、残差 `0.00e+00`。这条专抓「隐式更新公式自己注入耗散」
   （符号错、`I/Δτ` 与 `J` 权重写反、`jacobian_sign` 漏传）。
2. **有粘性时解析稳态是 `u ≡ 0`** → 隐式必须把它压到零。实测步数 389 vs 显式 rk4 的
   799（2.05× 少），两者在同一 `residual_tol` 下比较。

**同时钉住一条已知限制**：粘性算例上伪时间 CFL 只能取到 ≈1，`cfl=5` 及以上压力变负。
原因是 `jacobian.build` 只对无粘通量求导，粘性刚度不在隐式算子里 —— 已在 ADR 0005 §7
记为最要紧的遗留项（补它要把块的支撑扩到两跳，属结构改动）。

`just ci` 全绿：440 passed（原 436），basedpyright 0 error，lizard 无超限。

### Added（隐式时间推进 `scheme="euler"`：后向 Euler 伪时间 + 块 LU-SGS）

第一次把隐式路径**接进 `integrate()`**。显式路径（`rk4` / `ssp_rk3`）逐位不变。

**`solver/time/euler.py`** —— `ImplicitEuler` 复用 `integrate()` 的主循环、收敛判据、
`on_step` 回调与报告组装（ADR 0004 §4 的初衷：这些逻辑只有一份）。签名与显式 stepper
一致，故 `integrate()` 只多了一个分支。

- `IntegrateOptions` 新增两个**可选**字段：`pseudo_cfl`（默认 `None`，沿用 `cfl`）、
  `jacobian_every`（modified Newton 的重建间隔，默认 1）；
- `cfl.py` 新增 `IMPLICIT_MAX_CFL = 1e4`；显式的 `SCHEME_MAX_CFL["euler"] = 1.0`
  **保持不动** —— 两者同名但不是一回事；
- `case/parse.py` 的 `time.scheme` 白名单加入 `euler`。

**抓到的真 bug（值得记住）**：初版把线性系统写成 `(I/Δτ + J)ΔU = -R`，而向后 Euler 的
正确形式是 `(I/Δτ - J)ΔU = R`。两者在 `Δτ→∞` 时等价，`Δτ→0` 时符号相反 —— 错版退化成
`U - ΔτR`（倒着走），表现为**残差单调上升但不报错**。修复方式是给 `BlockLusgs.solve`
加显式参数 `jacobian_sign`（`-1` 表示解 `(I/Δτ - J)ΔU = R`），而不是悄悄取反。

**测试设计上的坑**：最初用「20 步内残差必须下降」当判据，被声波瞬变误导（全透射边界 +
局部扰动会让 `||R||` 先升，纯显式一步也一样）。改为「600 步后收敛到 1e-5 以下」并
`parametrize(cfl=[1,5,20,50])` —— 四档全过，其中 `cfl=50` 到 `2.0e-8`。

`just ci` 全绿：436 passed（原 427），basedpyright 0 error，lizard 无超限。

### Added（块 LU-SGS：分层双扫 + 5×5 块求解）

隐式路径的求解器部分，**尚未接进 `integrate()`**，显式结果未动。

**`solver/linalg/lusgs.py`** —— 解 ``(I/Δτ + ∂R/∂U) ΔU = -R``，对称 Gauss-Seidel 分裂
``A = D + L + U``，``D`` 是 5×5 块对角（伪时间项 + 一阶块 Jacobian），用批量线性求解，
不做谱半径近似（文献实测精确块收敛率更好，ADR 0005 §8.3）。

双扫按 BFS 层分批：同层内无依赖，一层一次批量运算，外层循环次数是**网格直径**而非
单元数，满足 AGENTS §2.3 的禁逐单元循环。实测平板细网格直径 **289 层**、并列面
**0 / 1 174 464**（分层精确，无近似）。

**实现中抓到两个静默错误**（都由 `tests/test_lusgs.py` 抓到，值得记住）：

1. **每层分组只覆盖「本层有面的单元」** ⇒ 最低层（无更低邻居）永远不被前扫赋值，
   后扫里 `D·ΔU*` 取到 0，整层结果静默变 0；
2. **用「哪一侧是 owner」而非「层号高低」决定 target** ⇒ 1D 链上 owner 恰好全是低层，
   整个前扫被分空。

测试用**逐单元循环的串行参考实现**对账（`rtol=1e-10`），而不是对精确解 —— LU-SGS 是
``(D+L)D⁻¹(D+U) = A + L D⁻¹ U`` 的近似分解，对任何非平凡矩阵都不精确。另有一条
``dt → 0`` 用例专门钉住对角路径（邻块退化后只剩 `ΔU ≈ dt·b`）。

新增 4 条测试；`just ci` 全绿：427 passed（原 423），basedpyright 0 error，lizard 无超限。

### Added（M3 起步：块 Jacobian + 分层扫描序）

隐式路径的第一层地基，**不接进时间推进**（`integrate()` 与显式结果未动）。

**`solver/jacobian.py`** —— 面级 5×5 块 + 块对角，供 block-LU-SGS 使用。

没有按 `DATA_MODEL` §8 的草图直接 `jacrev(整个 residual)`：那样产出的是
`(5·nc) × (5·nc)` 的**稠密**矩阵，实测（`agent_space/probe_jacrev.py`，f64 CPU）
32/128/512 单元分别 7.1/35.9/895.9 ms —— 单元数 ×4 而耗时 ×25，严格 O(n²)。
改走面-单元散射（决策 D5）：每条内部面两个 5×5 块，代价 O(n_faces)，全程不形成
全局矩阵。

- `build()` 返回 `BlockJacobian`（`diag` / `left` / `right` / `boundary_owner`）；
- `apply()` 提供 `J·ΔU`，用于与稠密 `jacrev` 逐项对账（`rtol=1e-8`）；
- 边界面在零梯度 ghost 下 `q_R = q_L = q_owner`，块必须取 `J_L + J_R` ——
  初版只取了 `J_L`，matvec 用例一次就抓到（`tests/test_jacobian.py`）。

**`solver/linalg/sparse.py`** —— 单元→面 CSR + 分层扫描序。

LU-SGS 的双扫本质串行，而 AGENTS §2.3 禁止逐单元循环。解法是按依赖分层：同层可批量、
层间有序，外层循环次数等于**网格直径**（平板细网格约 255）而不是单元数。并列面
（同层相邻单元之间的面）不静默丢弃，`n_ties` / `tie_faces` 显式暴露。

新增 7 条测试（CSR 覆盖性、分层对内部面的划分不变量、单单元退化、块 Jacobian 与
稠密 `jacrev` 一致、块形状校验）。`just ci` 全绿：423 passed（原 416），
basedpyright 0 error。


### Added（运行中按档打印进度：步 / 伪时间 / 残差）

跑几万步的算例时，`run` 只在**结束**时报一次残差 —— 既判断不了「还在降吗」，也判断不了
「卡住了吗」。现在运行中按总步数分 10 档打一行：

```
  步      50/500  t=4.0054e-04  残差=1.4988e+02
  步     100/500  t=8.0093e-04  残差=6.6760e+01
```

- `t` 是**伪时间**（局部时间步长下按最慢单元推进），不是物理时间 —— 文档与代码注释都写明；
- 间隔取**生效的** `max_steps // 10`（`--max-steps` 覆盖也算）；`max_steps` 未知
  （按 `t_end` 推进）时退回每 1000 步。

为了让回调能带出残差，`StepCallback` 的签名从 `(step, t, state)` 扩成
`(step, t, state, residual_rms)`。残差是收敛的唯一判据，可 `integrate` 的循环里本来
每步都算了（`_rms(residual.dudt)`），不额外付出。`on_step` 全仓只有两处使用
（`integrate` 内部调用、`cli._make_step_callback` 构造），无测试直接构造它。

`_with_progress` 负责把「进度」套在「逐帧写盘」外层，两者互不覆盖：
`[output] every` 配了帧输出时，一次回调同时打进度和写帧。

`tests/test_cli.py` 新增一条用例，钉住「至少打出 2 行、带残差、且显示 step/total」。

### Added（`[numerics] compile = "all"`：torch.compile 加速热路径）

新增 `solver/torch_compile.py` + 算例键 `[numerics] compile`（`off` 默认 / `all`）。
`all` 在 `integrate` 之前把 EOS、粘性通量、残差装配挂上 `torch.compile`，使三者**合进
同一个 graph**。实测（平板细网格 399,168 单元、f32/cuda、cfl 0.9）：

| 配置 | 100 步 | ms/步 | 相对基线 |
|---|---|---|---|
| 不编译（默认） | 14.5 s | 145.0 | 1.00× |
| 只编 `eos` | 15.1 s | 151.0 | 0.96×（**更慢**）|
| 只编 `viscous` | 8.9 s | 89.0 | 1.63× |
| 只编 `assemble` | 10.4 s | 104.0 | 1.39× |
| **`all`** | **4.2 s** | **42.0** | **3.45×** |

单编三项合起来远大于各自之和（1.63 + 1.39 + 0.96 不可能凑出 3.45）—— 跨函数融合只在
同一个 graph 内发生。所以对外**只暴露 `off` / `all`**，不提供会让人选到更慢配置的细粒度。

实现记了三个坑（都在 `solver/torch_compile.py` 模块文档里）：

1. **别名替换**：`solver/operator.py` 是 `from ...assemble import assemble`，只换
   `assemble.assemble` 影响不到已绑定的名字 —— 安装时扫 `sys.modules` 一起换。
2. **类方法的描述符绑定**：`setattr(IdealGas, "primitive", torch.compile(...))` 会丢
   `__get__`，报 `missing 1 required positional argument` —— 用 `_CompiledMethod` 补回。
3. **惰性编译**：首次调用才生成 graph，计时必须把首次调用单独算。

**代价：不再逐位可复现。** 融合改变浮点运算顺序，`index_add_` 在 GPU 上本就是原子加；
实测 100 步后 `T_wall` 差 0.06%。ADR 0004 的逐位基线在 CPU 上跑，不受影响，但
**逐位回归时不要打开**。

**收益随网格规模增长**（走真实 CLI，f32/cuda、cfl 0.9、600 步、温编译缓存）：

| 算例 | 单元 | 不编译 | `compile = "all"` | 倍数 |
|---|---|---|---|---|
| `plate.cgns` | 109,668 | 35.0 ms/步 | 24.7 ms/步 | 1.42× |
| `project1.cgns` | 399,168 | 145 ms/步 | 42 ms/步 | 3.45× |

小算例不值得开 —— 每步里"与规模无关的固定开销"占比更高，融合能省的更少。

`tests/test_cli.py` 两条用例：`compile` 必须真的到达 `install()`（默认传 `off`），
以及未知取值必须报错而不是静默退回 `off`。文档见 `docs/CASE_FORMAT.md` §9.2。

### Changed（热路径消除 D2H 读回：`Faces.n_interior` 缓存 + `eos.POSITIVITY_CHECKS`）

torch profiler 抓 2 步（`agent_space/plate/profile_run.py`，trace 在
`agent_space/plate/trace/trace.json`）发现平板细网格算例（399,168 单元、f32、cuda）
**每步 107 次 `aten::_local_scalar_dense`** —— 每次都是一趟 D2H 拷贝 + 隐式同步：

| 次数/步 | 调用点 |
|---|---|
| **53** | `mesh/topology.py` 的 `Faces.n_interior`（`@property` 每次重算 `(~is_boundary).sum().item()`）|
| **38** | `solver/eos.py` 的 `_require_positive`（每个 RK 级的 EOS 调用各查一次）|
| 4+4+3+3 | `bc.make_ghost_states_fn` / `viscosity.__call__` / `hllc.face_states` 等 |

两处改动：

- `Faces.n_interior` 改为**构造期缓存**（`__post_init__` 算一次，`_n_interior` 字段）。
  它被热路径当切片边界反复读，现在读取是纯 Python 属性访问，**零同步**。
  注意 `Faces` 是 frozen 但张量仍可原地改 —— 构造后再翻转 `is_boundary` 会让缓存失真，
  `tests/test_mesh_containers.py` 有一条断言钉住二者相等。
- 新增 `solver/eos.py:POSITIVITY_CHECKS`（**默认 `True`，行为与之前完全一致**）。
  关掉它可去掉那 38 次读回；代价是非正密度不再立即报错，只能靠
  `cfl.cfl_dt_per_cell` 每步的非正压力检查兜底。`tests/test_eos.py` 两条用例分别钉住
  「默认必须是开的」和「关掉后恢复开关校验立刻回来」。

实测（同一算例、cfl 0.9、400 步以内短跑）：

| | 读回/步 | kernel/步 | GPU busy ms/步 | CPU self ms/步 | 墙钟 ms/步 |
|---|---|---|---|---|---|
| 改前 | 107 | 3,259 | 152.5 | 158.1 | **148.9** |
| 只改 `n_interior` | 54 | 3,100 | 140.4 | 144.4 | **145.3** |
| 再加 `POSITIVITY_CHECKS=False` | **16** | — | — | — | **144.0** |

**墙钟只快 3.3%** —— 与 profile 的判断一致：GPU 时间线空转率只有 8%，
瓶颈是 3,100 个逐点小 kernel 的访存/启动开销，不是 CPU 同步。这次改动的价值是
**CPU 侧余量**（158 → 144 ms），为下一步算子融合腾出空间。

逐位基线（ADR 0004 三算例 88 步）`atol=0` **3/3 True**；`pytest -q` **413 passed**。

### Added（粘性路径的解析解验证：剪切波 + Stokes 第一问题）

`tests/test_viscous.py` 只验"给定线性场 → 面通量对不对"，`test_viscous_integration.py`
只验"速度衰减了 / 能量降了"——**没有一条把求解器自己算出的壁面剪应力与剖面钉在解析解上**。
于是三类错误此前都拦不住：`1/Re` 系数写错、壁面 ghost 退化成零梯度、Laplacian 用错差分。

新增 `tests/test_viscous_analytic.py`，两个有精确解的模型方程（常数粘度 ⇒ `ν = 1/Re`）：

- **双周期盒里的横向剪切波**：`u = (U(y,t),0,0)`、`ρ/p` 均匀、`∂/∂x = 0`
  ⇒ 对流项恒为零、`∇p = 0`、`∇·u = 0`，动量方程**精确**退化为 `∂U/∂t = ν∂²U/∂y²`，
  解析解 `U₀·exp(−νk²t)·cos(ky)`。速度对 `y` 面是切向，剪切通量正好落在**周期面**上，
  不被边界条件污染。`N=32`、`Re=500`、`t=6` 时与连续解析解差 **0.15%**；与"半离散精确解"
  （把 `k²` 换成中心差分色散关系 `λ = 2(1−cos kΔ)/Δ²`）差 **<0.1%**。
- **Stokes 第一问题**：均匀流 + `y=0` 壁面骤停，解析解 `u/U = erf(y/(2√(νt)))`。
  `N=64`、`Re=100`、`t=1` 时相对 `L∞` 误差 **2.8e-4**，`N=128` 时 **7e-5**
  （四倍降 ⇒ 空间二阶）；壁面剪应力与 `U/√(πνt)` 相对误差 **<0.1%**。

配套一条反向对照：`viscous=None` 时剪切波**逐位不变**（相对漂移 <1e-10）——
否则"粘性把波衰减了"与"迎风耗散恰好衰减了同样多"无法区分。

**变异检验**（`agent_space/probe_mutation_check.py`，运行时给粘性通量乘系数）：
`ν × 1.1` 就足以让两条用例全失败（剪切波 −4.47%、Stokes 2.3e-2，阈值 1.5% / 5e-3），
`ν × 2` 时剪切波 −37.5%。即这套测试能抓到 `ν` 差 10%。新增运行时约 8 s。

### Added（`[numerics].flux = "roe"`：Roe 通量 + Harten 熵修正）

HLLC 只有两支声波 + 一个接触波，对剪切层的耗散偏大。Roe 的通量差分分裂保留完整
四族特征波，**在平板边界层算例上把壁温缺口从 12% 收到 4%**：

| 量（x=0.1016 m） | HLLC | **Roe** | 理论（`r=√Pr`） | HLLC 缺口 | Roe 缺口 |
|---|---|---|---|---|---|
| `T_wall*` | 2.2155 | **2.4282** | 2.5286 | −12.4% | **−4.0%** |
| `r_eff` | 0.6797 | **0.8019** | 0.8485 | −19.9% | **−5.5%** |
| 末态相对残差 | 1.16e-1 | **7.7e-6** | — | 只降 1 个量级 | 降 5 个量级 |
| `δ99` | 3.051 mm | 3.741 mm | 2.738 mm | +11% | **+37%** |

`r_eff` 沿 x 的走向更能说明问题：HLLC 到 `x=0.1955` 只爬到 0.720（−15%），
Roe 爬到 **0.832（−1.9%）**。即 HLLC 的偏差主要来自**通量耗散**，不是物性模型、
不是时间步长、也不需要加密网格。

**未闭合**：Roe 的 `δ99` 反而更厚（3.05 → 3.74 mm，Blasius 2.74）。温度更准而速度
边界层更厚，两者的偏差方向不一致 —— 可能是 Roe 在边界层外缘留下更长的尾迹
（`T_far` 也从 1.0090 升到 1.0124）。**未归因**，记在这里而不是写成结论。

实现与接入：

- `solver/flux/roe.py`：Roe 平均 + 通量差分分裂 + Harten 熵修正 + HLLE 正性兜底；
- `solver/flux/_core.py`：抽出 HLLC/Roe 共用的 `Side` / `side_state` /
  `physical_flux` / `hlle_flux` / `safe_denominator`（兜底逻辑平时不跑，两份拷贝
  迟早在系数上漂移）；
- `solver/flux/__init__.py`：`FLUX_SCHEMES` 注册表 + `resolve_flux`（未知名字报错，
  不回退）；
- `assemble(..., flux=...)` 可注入，**默认 `hllc_flux`，既有算例逐位不变** ——
  这条**有实测**：ADR 0004 的三个基线算例（`euler_rk4` / `euler_muscl` / `ns_muscl`，
  各 88 步）与 `agent_space/adr0004/base_*.npz` 比对，`atol=0` 全部 `True`；
  `ExplicitOperator` / `IntegrateOptions` 各加 `flux` 字段；
- `cli.py` 接线 `flux=case.numerics.flux`（与 `local_stepping` 同一类坑：解析器、
  容器、文档都有，唯独构造 options 时漏传 —— 这次一并加了透传断言）；
- `case/parse.py` 放开 `"roe"`。

熵修正**对所有特征值统一施加**（含接触波 `λ₂`）：理论上只该修声波，但 Roe 在
`|λ₂| → 0` 时接触面完全无耗散、会产生非物理振荡，工程实现对它一并补偿。**这个选择
不能随手改** —— 实测把接触波排除在修正之外，平板 `T_wall` 从 2.428 掉到 2.135（−12%）、
`δ99` 从 3.74 降到 2.96 mm，壁温对剪切层数值耗散极敏感。
正性兜底逐面查三条判据（`ã²` 相对过小 / 非有限 / 耗散项远超物理通量量级）——
第三条专治近真空下 `α ∝ 1/ã²` 膨胀到 `1e20` 但通量仍"有限"的情形，`isfinite` 抓不到。

**Sod 激波管对精确解**（400 单元、`t=0.2`、一阶）：`L1(ρ)=2.49e-3`、`L1(u)=4.03e-3`、
`L1(p)=1.70e-3`，比一阶阈值 `3e-2` 低一个量级；`L∞(u)=0.55` 是激波被抹 2–3 个单元
的必然结果，不是精度问题。

15 条新测试：`tests/test_roe.py` 12 条（均匀场精确退化、面积线性、左右反对称、
熵修正在 `|λ|≥δ` 时**逐位**不变、在声波贴近零时**确实**生效、**接触波不被修正**、
强膨胀有限性、`entropy_fix` 负值拒绝、与 HLLC 量级一致、注册表与解析器一致性、
未知名字报错、`assemble` 对内部面与边界面各调用一次）、
`tests/test_sod_e2e.py` 2 条（Roe 的 L1 < 0.03；不比 HLLC 差 1.5 倍）、
`tests/test_cli.py` 1 条（flux 透传）。

顺带记录性能：平板 109,668 单元 f32 GPU，**Roe 31 步/s，HLLC 30 步/s** ——
多出来的特征分解几乎被 HLLC 分支判断的低效抵消，两者同量级。

### Fixed（`[time] local_stepping` 与 `output_interval` 从未生效）

两个**配了却不生效**的字段。它们能存在，是因为所有测试都在 `integrate` 层直接构造
`IntegrateOptions`，没有一条覆盖「TOML → CLI → options」这条链路：

- `[time] local_stepping`：算例写 `true`，实际跑的是全局步长。`cli.py` 构造
  `IntegrateOptions` 时漏传该参数 —— `parse` 解析、`schema` 声明、文档写了一整节，
  唯独没接上。
- `[time] output_interval`：文档说「每 N 步输出一次」，实际只写末态。同一原因：
  `cli` 只读 `[output] every`，这个键没有任何消费者。

`local_stepping` 的实测证据（2D 4×4、f64、5 步，三方对照）：

```
A 直接调用 local_stepping=False: rms=1.787205e+00
B 直接调用 local_stepping=True : rms=1.629051e+00   ← 能力本身是好的
C cli.run（TOML 里写 true）   : rms=1.787205e+00   ← 修复前与 A 逐位相同
```

修复后 C 与 B 一致。**这条修正了 `agent_space/HANDOFF.md` 的一处历史结论**：平板算例
（`plate_lts.toml` 写了 `local_stepping = true`）那 20,000 步跑的是全局步长，所以
「局部步长无加速比」并不成立 —— 它从来没用上过，真正该做的是修完接线再跑 A/B。

改动：

- `cli.py` 传 `local_stepping=case.time.local_stepping`；
- 新增 `_resolve_every(case)`：`[time] output_interval` 与 `[output] every` 都生效，
  **两处给不同值时直接报错**（不静默择一）；
- `TimeConfig.output_interval` 默认从 `100` 改为 `None`（「不设」）。若保留 100，
  接线后所有既有算例会突然开始逐帧写文件，且结构化网格会直接报错；
- `CASE_FORMAT §8` 同步两个字段的语义与冲突规则。

**迁移风险（会影响既有算例）**：`[time] output_interval` 以前被静默忽略，现在真正生效。
若有**结构化网格**算例历史上写过这个键，行为会从「能跑（忽略）」变成**直接报错退 1**
（逐帧 `.vts` 未实现）—— 去掉该键即可，或改用非结构网格。

新增 6 条测试：`test_cli.py` 5 条（local_stepping 透传 / 默认关闭 / `_resolve_every`
三种组合 / 结构化 + `output_interval` 报错）、`test_local_stepping.py` 2 条
（逐单元 `dt` 非均匀的前提检查、`integrate` 的 LTS 分支确实改变末态）。

顺带记一条与 A/B 有关的坑：**`IntegrationReport.time` 在两条路径间不可横向比较** ——
`dt_i` 依赖状态，两条轨迹不同，各自的「最慢单元」也不同（实测 LTS 侧略大）。
比较速度只能看「到同一残差的步数 × 每步墙钟」。

### Added（局部时间步长 `[time] local_stepping`，稳态加速）

全场共用 `min(dt)` 时，边界层里 `1e-4 m` 的密单元会让远场 `~1e-3 m` 的大单元一起慢下来
—— 平板算例 109,668 单元、显式 12,380 步才到 `t=0.1`。

现在 `[time] local_stepping = true` 让每个单元按自己的 `V_i / Σ(|u·n|+a)_f A_f` 走步：

| 位置 | 改动 |
|---|---|
| `cfl.py` | 新增 `cfl_dt_per_cell(...)`，返回 `(n_cells,)`；`cfl_dt(...)` 改为它的 `.min()` |
| `step_size.py` | 新增 `as_column` / `check_nonnegative`（步长的列向量转换与非负校验） |
| `rk4.py` / `ssp_rk3.py` | `dt` 接受标量或 `(n_cells,)` 张量 |
| `integrate.py` | 抽出 `_step_sizes(...)`；局部模式下逐单元夹紧 `remaining`，`t` 取最慢单元 |

**必须声明的限制**：各单元推进的物理时间不同，**时间精度丢失**。`time` 只记「最慢
单元」的值。只能用于**稳态**问题（解与路径无关）；激波传播、涡脱落这类瞬态过程用它
会得到一条不存在的「时间」轨迹。

**验收**（三条不变量进 `tests/test_local_stepping.py`）：

- `cfl_dt_per_cell(...).min()` **逐位等于** `cfl_dt(...)`；
- 全场 `dt` 同值时，张量路径与标量路径**逐位相同**（验证 `unsqueeze(-1)` 的广播没错）；
- 张量 `dt` 含负分量时拒绝（张量路径也要有守卫）。

**重构中抓到的一处真实浮点陷阱**：把 `cfl * (V/total).min()` 改写成
`(cfl*V/total).min()` —— 数学等价，但**先乘后除 ≠ 先除后乘**，1 ulp 差异累积 88 步后
使三个基线算例全部 `bitwise=False`。改回原运算顺序后逐位一致。

### Changed（抽离空间算子，ADR 0004 步骤 1–2 完成）

`rk4_step` / `ssp_rk3_step` 原来各自内联一个 `residual(state)` 闭包（内部调 `assemble`），
「组装残差」这个操作**没有可复用的名字**。M3 的隐式牛顿迭代每个迭代步都要算一次 `R(U)`，
若直接另写 `integrate_implicit`，主循环（残差判据 / `on_step` / `remaining` 收尾 / 报告组装）
会被复制一份 —— 正是 ADR 0004 列为「高漂移风险」的方案 B。

新增 `solver/operator.py`：

- `SpatialOperator`（Protocol）：`residual(state) -> Residual`
- `ExplicitOperator`：打包 `faces` / `gamma` / `face_states` / `viscous`；`residual` 调
  `assemble`，粘性通量仍**按传入状态重算**（不缓存 —— 缓存会在隐式迭代下表现为
  「牛顿法不收敛」且极难定位）

时间推进改为 `rk4_step(state, operator, *, dt)` / `ssp_rk3_step(state, operator, *, dt)`；
`integrate` 构造一次算子、每步复用。主循环逻辑一份不变。

**验收：ADR §6 步骤 2 要求「末态逐位一致」**（f64，`atol=0`，88 步）：

| 算例 | 路径 | `bitwise` | `max\|Δ\|` |
|---|---|---|---|
| `euler_rk4` | RK4 + 一阶 | `True` | `0.000e+00` |
| `euler_muscl` | SSP-RK3 + MUSCL/van_leer | `True` | `0.000e+00` |
| `ns_muscl` | NS + SSP-RK3 + MUSCL/minmod | `True` | `0.000e+00` |

三条不变量固化为 `tests/test_operator.py`：算子与直接 `assemble` 逐位一致、算子无跨调用
状态（换状态必须换残差）、`face_states` 不被静默丢弃。

**对 ADR 的一处修正**：初稿的协议草图含 `apply_jacobian`，落地时**没有加** —— 显式实现
只能 `raise NotImplementedError`，加它只换来 lint 与覆盖率噪音。`Protocol` 是结构性的，
M3 补方法不破坏已有实现。

### Added（封闭域守恒性测试：落实 `TESTING §4`）

`docs/TESTING.md §4` 写明了要求（封闭域、三守恒量、1e-12 相对漂移，且「对 `index_add_`
的 `neighbor == -1` 掩码错误极度敏感」），但仓库里此前**一条都没有**。

新增 `tests/test_conservation.py`：2D 16×16、`piecewise` 初场（ρ: 1 → 0.5，p: 1 → 0.8）、
跑到 t = 2.0。实测漂移：

| 边界 | 质量 | 能量 | 动量 |
|---|---|---|---|
| 四壁 `wall` | `1.48e-16` | `1.97e-16` | `2.80e-02`（**不测**） |
| 全 `periodic` | `1.48e-16` | `3.95e-16` | `3.67e-18` |

全部落在机器精度，比 §4 要求的 1e-12 紧四个量级。

**动量为什么单列**：滑移壁只约束法向速度，壁面压力仍给流体净冲量 —— 四壁版的动量不守恒
是正确物理。只有周期域（无实体壁面）三量才都守恒。两条测试各自声明承诺，避免用「动量没
守住」误报一个正确的实现。

**副产物**：`test_periodic_box_conserves_all_three` 是 **2D 周期配对的首次验证** —— periodic
实现时只在 1D 两端各一张面上验过 `match_periodic_faces`。

另加 `test_initial_field_is_nonuniform` 守卫：若初场退化成均匀静止场，两条守恒测试会平凡
通过 —— 那种假绿灯最难发现。

### Added（`periodic` 边界：几何配对 + 对侧单元 ghost）

`CASE_FORMAT §7` 里 `periodic` 长期标「未实现」，缺的只是一处数据：`BoundaryPatch` 只存
面号、不存配对关系。补上后**八种边界全部可用**。

**不做「面号一一对应」**：CGNS 两侧的面序不保证对齐，按编号硬配会在导入网格上静默配错。
改为**几何配对**（`mesh/boundary.match_periodic_faces`）：平移向量取两侧形心均值差，逐面在
容差内找最近面，再验四条 ——

| 判据 | 不满足时 |
|---|---|
| 面数相等 | 报错，不做「能配多少配多少」的降级 |
| 平移后形心距离 ≤ `1e-6 ×` 尺度 | 报错（多半是形状不同，如旋转周期） |
| 两侧法向近似反向（`dot < -0.99`） | 报错（配错了面） |
| 一一对应、无重复 | 报错 |

**ghost 取对侧单元**：`BoundaryRegion` 新增 `pair_owner`，`_ghost_for` 直接取
`q[pair_owner]`。周期边界两侧都是内部单元，不存在「外部」信息。

**验证（物理，而非仅单元）**：1D 等熵声波脉冲，域长 1、`c = 1.183`，跑到 `t = 1/c`（绕一圈）：

| 边界 | `ρ_max` | 峰值位置 | 左端振幅 |
|---|---|---|---|
| `periodic` | `1.000923` | `x = 0.2925` | `8.1e-08` |
| 零梯度（对照） | **`1.000000`** | `x = 0.3025` | `6.7e-11` |

零梯度下波从右边流失、振幅归零；周期下保留 92.3% 并回到原位（初始 `x = 0.30`）。
`L1 = 6.2e-6`，是振幅 `1e-3` 的 0.6%。

**顺带修正**：`test_bc.py::test_unknown_kind_is_rejected` 原来拿 `"periodic"` 当「未知类型」
的例子 —— 它实现后不再未知，改用真正不存在的名字，断言原样保留。

### Added（`[initial] kind = "file"`：从 `.npz` 读守恒量）

`CASE_FORMAT §5` 早就列了 `kind = "file"` + `path`（从 `.npz` 读 `q`，形状
`(n_cells, 5)`），但 `_IMPLEMENTED` 只放行 `uniform` / `piecewise`，`build_initial` 也没有
`file` 分支 —— 文档承诺与实现脱节。

补上的直接动机是**格式阶数验证**：`uniform` 只能给常数、`piecewise` 只能给阶跃，而阶跃
会让 L1 误差退化成一阶，测不出二阶格式的阶。有了 `file`，才能注入非均匀光滑初场。

校验点（均在 `build_initial` 阶段，`tests/test_initial_file.py` 7 条覆盖）：

| 情况 | 行为 |
|---|---|
| 正常读入 | 逐位等于 npz 里的 `q` |
| `q` 形状与网格不符 | `CaseError` |
| 缺 `q` 键 | `CaseError`（不是裸 `KeyError`） |
| 含 `nan` / `inf` | `CaseError` |
| 非正密度或非正压 | `CaseError`（负压会让声速变 nan、`dt` 静默塌缩） |
| 文件不存在 | `OSError` |

路径相对算例文件所在目录解析，与 `[mesh].path` 一致。存的是**无量纲守恒量**，不做
`[freestream]` 归一化 —— 与 `uniform` / `piecewise` 不同，调用方要给对量纲。

**顺带确认**：`[restart]` 仍未实现（`parse.py` 直接 `_fail`），所以阶数验证只有
`initial.kind = "file"` 这一条路。

### Added（1D 收敛阶回归测试：一阶 → 1、muscl → 2）

`tests/test_convergence_us1d.py` 用等熵右行高斯波包验证格式阶数 —— `test_sod_e2e`
里的 Sod 含间断，L1 误差只有 `h^0.5~1` 阶，测不出二阶格式的阶。

| 格式 | 观测阶（nx：320→640） |
|---|---|
| `first_order` | **0.910** |
| `muscl` + `minmod` | **1.792** |
| `muscl` + `van_leer` | **1.735** |

阻塞层（进 `just check`）只断 `nx=160` 的**误差比 > 3×**（实测 7.8）：粗网格段单段阶数
波动大（`first` 0.63→0.74），断绝对阶数会 flaky。完整 5 档阶数标 `slow`，走 CI 的
`slow` job。

**一个测量陷阱（改 ε 前必读）**：解析解是**线性化**的，而算的是**非线性** Euler，
`O(ε²)` 构成误差底。`ε=1e-2` 时底为 `1e-4`，正好盖住 `muscl` 在 `nx=640` 的 `4e-5` ——
观测阶从 1.79 掉到 **0.14**，看起来像实现退化，实际是测量失效。降到 `ε=1e-4`（底
`1e-8`）后曲线才干净。因此测试里把 `ε` 写死并附了这张对照表。

### Fixed（面法向梯度：歪斜网格上高估 1/cos²θ 倍）

`viscous_flux` 原来用 `(φ_R−φ_L)/(d·n)` 当法向梯度。这个写法等价于假设 `∇φ` 平行于 `n`，
于是把**切向**变化也算进了法向 —— 在 `d̂` 与 `n` 有夹角的歪斜网格上高估 `1/cos²θ` 倍。

**改成 Ferziger–Perić 分解**：

    ∇φ·n = (φ_R−φ_L)/|d| · (n·d̂)  +  [∇̄φ − (∇̄φ·d̂)d̂]·n

第一项是两点正交贡献，第二项是切向修正（用面心插值梯度）。

**三条性质，各有测试**：

| 场景 | 结果 |
|---|---|
| 正交网格（`d̂ ∥ n`） | 修正项恒为零 → 退化为原差商，**356 条既有测试逐位通过** |
| 歪斜网格 + 线性场 | 精确（`φ=2x+3y, n=(0,1,0)` → 解析 3，实测 3 到 1e-12；旧写法给 7） |
| 向量场 | 逐分量精确 |

**踩到一个广播错**：向量场分支里 `along` 用了 `direction.unsqueeze(1)`，那是沿**分量维**
广播（取 `d̂_b`）而不是方向维（取 `d̂_a`）。后果是正交网格上修正项不为零、Couette 应力
直接变成 2 倍。测试第一次跑就抓到了；已改成 `unsqueeze(-1)` 并把这条写进注释。

**仍存的限制**（已记入模块文档）：修正项里的 `∇̄φ` 来自 `cell_gradient`，默认 Green–Gauss，
而 GG 在歪斜网格上不是严格二阶。

> **订正**：这段初稿写的是「要真正二阶需换 WLSQ」—— 不准确。WLSQ 早已实现
> （`gradient.lsq_gradient`，非结构算例配 `[numerics].gradient = "lsq"` 即可，经
> `ViscousOperator.gradient_method` 传到粘性通量）。缺的不是算法，而是**没有测试保证
> 这条路径接上了它**（+1 条 `test_viscous_flux_supports_lsq_gradient`），以及
> CASE_FORMAT §9.1 只说了 `gradient` 影响重构、没说它也影响粘性通量（已补）。

just ci 全绿 356 passed（+3）。

### Added（常数粘度通道 `viscosity = "constant"`，用于可核对的热传导验证）

`[physics].viscosity`：`"sutherland"`（默认，`mu` 随温度变）或 `"constant"`
（`mu ≡ mu_ref`，即 `mu_hat ≡ 1`）。只对 `navier_stokes` 生效，Euler 下给出即报错。

**为什么需要它。** 上一轮做「线性温度场应保持」的验证时只做到 `5.5e-5` 且不随网格收敛，
当时判断是 `k(T)` 的物理效应 —— 这次把它变成可核对的：固定 `mu_hat` 后 `k` 也固定，
线性温度场成为**精确**稳态。实测：

| n | 相对 L∞ 漂移 | max\|u\| |
|---|---|---|
| 8 | `0` | `0` |
| 16 / 32 / 64 | `1.1e-13` | `~1.7e-17` |

机器精度。这比收敛阶更有说服力 —— 它不依赖解析解的截断误差，也不被 `k(T)` 掩盖。

**顺带澄清一处容易搞混的事**：Prandtl 数**一直是常数**（层流假设，`[physics].prandtl`
默认 0.72），随温度变的只有 `mu_hat`。所以「想要常数 `k`」要改的是 `viscosity`，不是
`prandtl` —— 这点已写进 CASE_FORMAT §5.1，免得后来人（包括我）再绕一圈。

**实现**：`ViscousModel.sutherland` 变成可选（`None` = 常数粘度），新增
`dynamic_viscosity(T)` 封装分支，`viscous_flux` 与 `cfl_dt` 都走它 —— 两个地方各写一次
`if None` 就会出现"步长按 Sutherland 算、通量按常数算"这种缝合怪。

**测试**（+4 条）：case 层三条（`constant` ⇒ `sutherland is None`、默认仍是 Sutherland、
Euler 下报错）+ 端到端「常数粘度下线性温度场精确保持（< 1e-11）」。

just ci 全绿 353 passed。

### Fixed（等温壁的虚假压力阶跃：`max|u| ~ 2e-4` 的假流动）

等温壁的第一版把 ghost 压力按 `p = rho·R*·T` 从温度反推（即**密度**零梯度）。这在壁面
造出一个虚假压力阶跃 —— 静止流体里壁面法向压力本应近似常数，阶跃被 HLLC 的动量通量
读成一股虚力，产生 `max|u| ≈ 2e-4` 的假流动，把温度场通过对流污染。

**怎么发现的**：做「线性温度场应近似保持」的定量验证时，相对误差 `4.7e-2` 且**不随
网格加密收敛**（8→64 网格误差比 0.99）。正常的一阶格式误差必须随 Δx 减小，所以这不是
精度问题，是有个与 Δx 无关的净能量源。查初始残差发现 `动量残差 = 0` 但能量残差 ∝ n。

**修法**：改成**压力零梯度、密度由 EOS 反推**（`rho_ghost = γ·p_owner/T_ghost`）。
修后误差降到 `5.5e-5`（850 倍）、假流动降到 `8.9e-9`。

**顺带发现第二个坑**（测试设置层面）：退化方向（1D 网格的 y/z 面）不能设等温壁 ——
那里没有真实温度梯度，`T_ghost = 2T_wall - T_owner` 会凭空造出法向梯度。退化方向应当用
`symmetry`。

**测试**（+2 条）：等温壁的 ghost 压力必须零梯度、密度必须变；线性温度场在等温壁之间
近似保持（相对漂移 < 2e-4）+ 假流动 < 1e-6。

**这个场景不能当收敛性测试用**，已写进测试 docstring：`mu_hat(T_hat)` 随温度变化 ⇒
`k` 不是常数 ⇒ 精确稳态满足 `k(T)·dT/dx = C`、剖面本来就不是直线，这份偏差与网格无关。

just ci 全绿 349 passed（+2）。

### Added（等温壁：`wall_no_slip` 的 `temperature`）

粘性算例此前只有**绝热**无滑移壁（温度零梯度、壁面无热流）。现在给 `temperature` 就是
等温壁：

```toml
[boundary.y_min]
kind        = "wall_no_slip"
temperature = 280.0    # K（有 [freestream] 时）；不给则绝热
```

ghost 温度取 `T_ghost = 2 T_wall - T_owner`，使**面心温度**恰为 `T_wall`；压力由
`p = rho R* T` 反推。这样壁面热流非零且方向正确 —— 绝热壁则把梯度压成 0。

**归一化口径**与其它输入一致：有 `[freestream]` 时填 K，`case/` 除掉 `T_ref = T_∞`；
没有时按无量纲 `T_hat` 读。换算只发生在 `build_boundary_regions` 一处。

**两个防御**：

- `T_ghost <= 0`（壁温过低）在构造时报错。不拦的话 `sqrt(T)` 与 `mu_hat(T)` 会静默给
  nan，现象是"跑几步全 nan"，与真实原因隔了好几层。
- 在 `wall` / `outlet` 等其它 kind 上给 `temperature` 直接报错 —— 无粘壁不传热，写了
  也没有意义（「配了不生效」）。

**测试**（+6 条）：面心温度恰为 `T_wall`；等温壁与绝热壁的 ghost 温度差别；非
`wall_no_slip` 拒绝 `temperature`；壁温过低报错；端到端的**冷壁吸热**（总能量下降、
近壁变冷）与**绝热壁能量守恒**（1e-10）—— 后者是关键对照：同一初始场、同一网格，
只差一个字段，能量变化只可能来自壁面热流。

just ci 全绿 347 passed（+6），basedpyright 0 errors。

### Added（NS 可用：`model = "navier_stokes"` 打通端到端，TODO T3+T4）

三块零件（Sutherland、粘性通量、no-slip 壁面）接起来了，`navier_stokes` 从"能解析但被拒"
变成能跑。

**接线路径**：`case/build.build_viscous_model` 把 `[physics]` + `[freestream]` 转成
`ViscousModel`（`S* = S/T_∞` 只在这里无量纲化一次）→ `IntegrateOptions.viscous` →
`solver/viscous.ViscousOperator`（可调用对象，每阶段按当前状态重算通量）→ `assemble`。

**parse 层补三条校验**：NS 缺 `[freestream]` 报错（`S*` 没有替代来源）、NS 缺 `reynolds`
报错、Euler 下给粘性字段报错。

**粘性时间步限制**（T4，与上面必须同批落地）：`cfl_dt(..., viscous=model)` 取对流与显式
扩散的较小值。

踩到一个真问题：第一版用 `Δx = V^(1/3)` 估特征长度，结果粘性限制**从不生效** —— 实测
所有 Re 的 `dt` 都恰好等于对流值。原因是 `V^(1/3)` 假设单元是立方体，而 1D 网格上真实
`Δx = V/A`，被高估约 2.5 倍。改用 `Δx = V / max_f A_f`（立方体上=边长、1D 精确、薄片上
=厚度）后恢复正常：n=8→16 时 `dt` 精确降为 1/4，Re=1e12 时与对流值完全相等。

**端到端算例 `cases/couette_decay.toml`**：两块静止无滑移平板夹住初始均匀流（M≈0.85、
Re=200）。t=0.05 的 `u_x` 剖面：

```
0.639  0.956  0.996  1.000  ...(中心 1.000)...  0.996  0.956  0.639
```

壁面减速、中心不动、剖面**对称**，影响深度约 3 层（`sqrt(νt) ≈ 0.016`）—— 与
Rayleigh/Stokes 第一类问题的边界层增长量级一致。无粘时这个剖面不会出现。

**测试**（+8 条）：粘性步长按 `Δx²` 缩放、`Re→∞` 回到对流值、Re 小时限制更紧；
端到端速度衰减 + 剖面剪切；Euler 路径沿滑移壁的切向速度不变（这条一开始我用 1D 网格写，
那里面 `u_x` 就是法向速度，两端壁面必然挡住它 —— 换成 2D + outlet 才有意义）。

**文档**：ARCHITECTURE §7 加"粘性（NS）"行并更新边界/装配/时间推进状态；CASE_FORMAT §5.1
把 `model` 从"尚未实现"改为已实现，并补上"NS 必须给 `[freestream]`"；TODO 的 T1–T4 全部
标记完成，附端到端剖面。

just ci 全绿 341 passed（+8），basedpyright 0 errors。

### Added（`assemble` 接入粘性通量，TODO T2）

`assemble` 新增可选 `viscous: ViscousFluxes` 参数，把 `(n_faces, 5)` 的粘性面通量并入
无粘 HLLC 通量。**默认 `None`，Euler 算例的代码路径逐位不变** —— 329 条既有测试未改
任何断言即通过。

**内部面与边界面都要加。** 边界面那一行是壁面摩擦的唯一来源（法向差商由 ghost 给出）。
漏掉它，壁面会变成无摩擦滑移，**而残差仍然守恒** —— 光看"有没有跑挂"发现不了。所以专门
写了一条人为构造通量的测试，直接核对每个单元收到的散射代数计数。

**为什么通量由调用方预计算**：算它需要单元几何（梯度、面插值权重），而 `assemble` 只收
`faces`；且它依赖当前状态，RK 每个阶段都要重算，不能跨步缓存。

**形状校验**：分量数在 `ViscousFluxes` 构造期检查，行数在 `assemble` 入口与面数比对 ——
长度错位的表现是"某个面没有粘性"，属最难定位的一类偏差。

**测试**（+4 条）：内部面 + 边界面的散射接线、行数校验、分量数校验、
均匀流 + 真实粘性通量残差仍为零。

### Added（`wall_no_slip` 无滑移壁，壁面摩擦首次存在）

`TODO.md` 的 T1。此前 `viscous_flux` 在边界面上把法向导数置零，等价于零梯度 ghost ——
用它算 Couette，**壁面摩擦恒为零**，而计算结果看起来"跑完了"。这是放开 `navier_stokes`
的前置条件。

**两种壁面是两种物理条件，不是一个开关：**

| | `wall`（滑移） | `wall_no_slip`（无滑移） |
|---|---|---|
| ghost 速度 | `u − 2(u·n)n`，只反法向 | `−u`，全分量取反 |
| 面心速度 | 只有法向为 0 | **恰为 0** |
| 切向速度的法向差商 | 0 | `−2u_c/d` ≠ 0 |
| 壁面剪应力 | 恒为 0 | 非零 |

Euler 继续用 `wall`（无粘时不存在切向应力，约束切向速度会凭空造摩擦）；NS 必须用
`wall_no_slip`。温度按**绝热**（零梯度）处理，等温壁（`T_wall`）未实现。

**`viscous_flux` 新增 `ghost` 参数**：给出时边界面改用 ghost 与 owner 的真实法向差商
（ghost 单元中心按面镜像，法向距离是「面心到 owner 中心」的两倍）；不给则维持原行为。
两者差别就是"有没有摩擦"，所以对照也写成了测试。

**测试**（+9 条）：

- `bc`：`test_no_slip_mirrors_all_velocity_components`、`test_no_slip_face_velocity_is_zero`、
  `test_no_slip_keeps_density_and_pressure`、`test_no_slip_mass_flux_is_zero`。
- `viscous`：`test_no_slip_ghost_produces_wall_friction` —— 均匀流 + 双壁面，剪应力精确等于
  `mu·2u_c/d`；`test_without_ghost_wall_friction_is_missing` 作对照。

**实测推翻了一个先验**：我原以为两张壁面的通量应随法向反号，实际**同号**。它们都在阻滞
同向流动，都是阻力；"流出为正"口径下同号才对。测试第一次跑就否掉了我的期望公式。

**顺带修文档**：CASE_FORMAT §7 原先把 `wall` 写成「无滑移绝热壁」，与实现（滑移）矛盾，
已改正并补上两种壁面的对照表。

### Docs（新增 `docs/TODO.md`：粘性链路的剩余接线）

把「Sutherland / `[physics]` 字段 / `viscous_flux` 三块零件已就位但互不连接」这件事写成
四项可执行待办，每项附**验收判据**，完成一项删一项：

- **T1 壁面 no-slip ghost** —— 放开 NS 的前置条件。现状是"法向导数置零"，用它算 Couette
  壁面摩擦恒为零，而结果看起来跑完了。
- **T2 `assemble` 接入粘性通量** —— 验收要求 Euler 算例**逐位不变**（323 条测试不改断言）。
- **T3 `build/` 产出 `ViscousModel` 并放开 `model` 枚举** —— 附两条 parse 校验（NS 缺
  `[freestream]` / 缺 `reynolds` 各报错）。
- **T4 粘性时间步限制** —— 与 T2/T3 **必须同一批落地**：`cfl_dt` 只算对流，细网格上
  `Δt_visc ∝ Δx²/ν` 会让人在"跑 3 步就 nan"里浪费半天。

另记"已知不做"（非正交修正、面粘度迭代、湍流模型），避免被当成遗漏。
`docs/README.md` 索引已登记。

### Added（面粘性通量 `solver/viscous.py`，仍不接线）

NS 相对 Euler 多出的通量，`ViscousModel(reynolds, prandtl, gamma, sutherland)` +
`viscous_flux(prim, faces, cells, model)`。**不接线**：`assemble` 尚未调用它，
`model = "navier_stokes"` 仍被拒，所以现有算例路径逐位不变。

**两个系数的来路**（最容易写错的地方，都写进了模块文档）：

- 应力：`tau_hat = mu_hat(T_hat)/Re · (∇u + ∇uᵀ − (2/3)(∇·u)I)`。`1/Re` 来自
  `mu_ref U_ref/(rho_ref U_ref² L_ref) = 1/Re`（`L_ref ≡ 1`）。
- 导热：`k = mu_hat/(Re·Pr·(γ-1))`。`γ-1` 来自 `c_p T_ref = U_ref²/(γ-1)`；漏掉它导热项
  偏大 2.5 倍（空气），单测能直接抓到。

**数值做法：面梯度插值 + 法向差商替换。** 只用插值梯度会在边界单元上退化 —— GG 在端部
单元看到的两个边界面都取 owner 值，线性场的梯度被压成一半（实测 `du/dy: 1.76 → 0.88`），
误差经插值污染**相邻内部面**。把面梯度的法向分量替换成面法向差商
`(φ_R−φ_L)/(Δ·n)`（over-relaxed）后，Couette 应力与线性导热通量处处等于解析值。

**三个已记录的局限**（不静默）：① 非正交网格缺非正交修正；② 边界面法向导数置零 →
法向应力为零、**切向应力保留**（均匀剪切场竖直面上确实有 `tau_yx`，那是对的），但壁面
仍需 no-slip ghost 才有摩擦；③ 面粘度取面温度（严格做法需迭代）。

**测试**（`tests/test_viscous.py`，7 条）：Couette `tau_xy = mu·S` 的解析值、纯导热
Fourier 通量（含 `mu_hat(T̂=1.5)=1.345` 的温度依赖）、通量严格按 `1/Re` 缩放、
剪切反号时**动量取反而能量不变**（一次/二次型）、边界面切向应力保留、均匀场通量为零、
形状/dtype。

顺带把 `gradient.py` 的 `_interpolation_weight` 公开为 `interpolation_weight`：粘性通量要把
单元量搬到面中心，必须与梯度模块用**同一份**权重，复制公式等于埋一个会漂移的点。

### Changed（`[physics]`：`mu` → `reynolds` + `sutherland`）

物性字段按「只留一个自由度」重排，并给 `[freestream]` 的参考量补上自洽性断言。

**`mu`（Pa·s）被移除。** 它和 `reynolds` 会互相超定：`Re = rho_∞ a_∞ L_ref/mu_ref`
（`L_ref ≡ 1`）已经定死 `mu_ref`，Sutherland 又要求 `mu_ref = mu(T_∞)`，同时给两者只能
静默二选一。现在只留：

| 键 | 默认 | 说明 |
|---|---|---|
| `reynolds` | — | `> 0`；**只对 `navier_stokes`** |
| `sutherland` | `110.4` | K；空气默认值，**只对 `navier_stokes`** |

`reynolds` / `sutherland` 在 `model = "euler"` 时**显式给出即报错**（`sutherland` 的默认值
已内置，写进 Euler 算例只会误导）。这两个字段目前**不可用**：`navier_stokes` 仍被
`_require_implemented` 拒绝，直到面粘性通量落地。错误信息的顺序也调过 —— 先报
「`reynolds` 必须 > 0」这类输入错误，再报「尚未实现」，避免用户以为是自己填错了数。

**参考量自洽性断言**（`case/parse.py` 的 `_check_reference_scales`）：给了 `[freestream]`
时校验 `T*_∞ = rho*_∞ = u*_∞ = 1`、`p*_∞ = R* = 1/γ`。这几条由 `from_freestream` 的定义
推出、数学上恒成立，写成断言纯粹是为了挡住未来改动（把 `T_ref` 改成 `T_suth`、或把
`p_ref` 改成 `rho U²/2` 会立刻失败，而不是等物理量静默错位几个量级）。

**文档修正**：CASE_FORMAT §5.2 原先声称「给了 `[freestream]` 就按 SI 读入并归一化」，但
`build_initial` 实际并不换算 —— 这是文档超前于实现。现在该节明确标注「输入换算尚未实现，
算例数值仍必须是无量纲值」，并说明参考量目前的两个用途（日志摘要、Sutherland 的 `T_ref`）。

**测试**（`tests/test_case_physics.py`，8 条）：无 `[freestream]` 时 `scales is None`；
参考量五条自洽断言；`mach` 只映射到来流速度（`u* = mach`）而不进参考量；Euler 下
`reynolds` / `sutherland` 报错；`sutherland` 默认值等于 `SUTHERLAND_AIR`；
`navier_stokes` 仍被拒；`reynolds` 正性校验先于「尚未实现」。

### Added（无量纲 Sutherland 粘性模型）

粘性通量的第一块：`solver/viscosity.py` 的 `Sutherland`。**不接线**（`model` 仍只允许
`euler`），所以现有算例的数值路径逐位不变。

按 ADR 0003 的参考量（`U_ref = a_∞`、`T_ref = T_∞`、`L_ref ≡ 1`）归一化后，有量纲的

    μ(T) = μ_suth (T/T_suth)^{3/2} (T_suth + S)/(T + S)

**只剩一个参数**：

    μ̂(T̂) = T̂^{3/2} · (1 + S*)/(T̂ + S*),    S* = S/T_ref

三条推论（都写成了测试）：

- **`μ̂(1) = 1`** —— 来流粘度归一化为 1，与 `ρ̂_∞ = T̂_∞ = 1` 同级自洽；
- **`μ_suth` 与 `T_suth` 被完全消掉** —— 所以算例不需要填 Pa·s，也不需要在哪个温度定义
  `μ_suth`；
- **`S*` 随来流温度反向变化**：200 / 300 / 1000 K → `S* = 0.552 / 0.368 / 0.110`；
  300 K 下 `T̂` 从 0.5 到 2 时 `μ̂` 变化 **2.9 倍**，这就是取常数粘度的失真量级。

`T_ref` 只能是 `T_∞`，不是可选项：ADR 要求 `R̂ = R T_ref/U_ref² = 1/γ`，而
`U_ref = √(γRT_∞)`，代入即得 `T_ref = T_∞`。

**与 `Re` 的关系**：`reynolds` 已固定 `μ_ref = ρ_∞ a_∞ L_ref/Re`（`L_ref ≡ 1`），与
`μ_ref = μ(T_∞)` 必须相等 —— 所以**给 Re 等价于反推 `μ_suth`**，配置上只需
`Re + S + T_ref` 三项。同时给 Re 与 Pa·s 的 μ 是超定，会静默二选一，属本仓反对的
「配了不生效」。

**测试**（16 条）：`μ̂(1)=1`（三个 `T_ref`）、`S*` 的分母是 `T_ref` 而非 `T_suth`、
与独立实现的有量纲公式在 5 个温度点逐点等价、单调递增、2.9 倍量级、非正温度与非正参数
报错、形状/dtype/device 保持。

### Fixed（跨变量统一限幅：二阶 MUSCL 的失稳从 t≈0.016 推到 t>0.54）

根因不是 CFL、不是梯度算子、不是边界处理，而是**逐变量限幅**：

`_limited_psi` 原先对每个变量各取一个限幅因子，于是面值 `U_c + ψ_var·Δ_var` 的各分量
用了不同插值比例 —— **不再是两单元守恒态的凸组合**。而 `p = (γ-1)(E - |m|²/(2ρ))` 中
那一项对 `(m, ρ)` 是凸函数、`p` 因而是**凹**函数：凹函数在凸组合处的值 ≥ 两端值的
凸组合，所以**只有凸组合才能保证 p > 0**。

实测证据（forestage 台阶肩部，失稳前一步）：两个单元的**平均压力是 +0.472 / +0.661**，
逐变量限幅把左侧面值外推到 **p = −0.581** —— 这就是「单元值都物理、面值却负压」的机制。
定位细节：只有 3 个单元越界，位于 x≈0.58、y≈0.206 的**台阶肩部凸角** z 底层，邻接
`SYMM1` 而非 wall，网格质量正常（非正交度 0.94° vs 全体 0.22°）。

改法一行：ψ 改为**所有面 × 所有变量**取同一个最小值（Zhang–Shu unified scaling），
返回 `(n_cells, 1)` 后按变量广播。

| | 崩溃时刻 | guard 触发（200 步内） |
|---|---|---|
| 逐变量限幅 | t ≈ 0.017 | — |
| **统一限幅** | **t ≈ 0.54（step 1000 仍健康）** | **0** |

- 崩溃时刻推迟 **30 倍**；200 步内面状态不再越界，ε-scaling 一次都不用触发。
- 精度代价小：Sod 400 单元的非结构 L1(ρ) 从 0.001603 变为 **0.001735**（+8%）。
- **仍未根除**：step 1000 之后仍会崩（新单元 2228），且是 p_min 缓慢下降、guard 触发数
  爬升的渐进恶化。1849 步（t=1.0）仍未走完 —— 详见 `docs/theory/unstructured_fvm.md` §8.5。
- **结构化路径仍逐变量限幅**（`_axis_slopes`）；同一论证对它也成立，但 Sod 上未观察到
  问题，改动会动 M1 基线，需单独评估。

**新增测试**：限幅因子形状必须是 `(n_cells, 1)`（形状即契约，改回逐变量会立刻失败）；
强膨胀+强剪切的合成场上，统一限幅下面状态的密度与压力都为正。

### Added（重构后的正性回退）

限制器保证守恒量落在相邻单元区间内，但 `p = (γ−1)(E − ½ρ|V|²)` 是它们的非线性组合
—— 各自有界并不蕴含 `p > 0`。梯度越准（尤其边界单元）重构越锐，越容易在凹角越界：
`lsq` 在 `forestage` 第 15 步就把**面状态**压到 p = −0.446，而同期**单元平均值**仍是
+0.21（只盯 `final.p.min()` 会看到"已经负了"却找不到源头，排查要分两级看）。

- **`reconstruct.guard_positive_states`**：哪一侧 `ρ ≤ 0` 或 `p ≤ 0`，就把**那一侧**
  换成该单元的块平均值（该侧退一阶），另一侧不动。两种网格共用，由 `integrate` 传入
  `options.gamma` 启用；不传则保持旧行为（显式档位，不是隐式开关）。
- **`muscl_face_states` / `muscl_face_states_unstructured`** 新增 `gamma` 形参。

`forestage` 20 步 A/B（minmod）：

| 梯度 | 回退 | p_min | 残差 RMS | ms/步 |
|---|---|---|---|---|
| GG | 关 → 开 | +0.55717 → +0.55801 | 1.9348e+01 → 1.9088e+01 | 399 → 459 |
| LSQ | 关 → 开 | **−0.02354 → +0.27152** | 2.1379e+01 → 2.0096e+01 | 532 → 561 |

- LSQ 的负压被治住；GG 只轻微变化（也会偶发越界，被回退掉少量面）。
- 成本：GG 每步 +15%（每 stage 多算两次压力），LSQ +5%。
- **默认仍是 `green_gauss`**：这里只验到 20 步，全程（≈1850 步）未跑 —— 「20 步没负压」
  不等于「全程没负压」，切默认前必须补完整时长验证。

**新增测试**（`tests/test_limiters.py` 4 条）：只换非正的那一侧、密度非正同样回退、
合法状态逐位不变、温和场上给不给 `gamma` 结果完全相同（防止 Sod 基线无声漂移）。

### Added（非结构梯度的第二种选择：逆距离加权最小二乘）

非结构 MUSCL 的梯度算子原来只有 Green–Gauss。现在加了逆距离加权最小二乘
（WLSQ），按 Syrakos 等 [arXiv:2111.02182](https://arxiv.org/abs/2111.02182)
的统一框架实现为 `LS(q)`：`[numerics].gradient = "green_gauss" | "lsq"`。

- **`solver/gradient.py` `lsq_gradient`**：只对**内部面**建约束（把零梯度 ghost 塞进
  最小二乘等于强加「该方向导数为 0」，正是 GG 边界偏低一半的来源）；`q = 3`（该文
  结论：光滑四边形/六面体网格最优，且边界单元仍保持二阶）；两侧单元对同一张面的贡献
  完全相同，一次 `index_add_` 即可。
- **秩判据不只看 LAPACK 的 `info`**：实测 Sod 的 1D 网格 400 个单元里有 14 个
  `info == 0` 却解出 4.5e14。加 `|det A| / ‖A‖³ > 1e-8` 后全部识别（该比值在 3D
  六面体上 ∈ [0.066, 0.19]，1D 秩亏单元 ≤ 1.4e-61，两侧各 7 个数量级）。秩亏单元
  **显式回退到 GG**。
- **`[numerics].gradient`**：结构化网格走逐轴差分、不使用该键，显式给出时
  `case/parse.py` 直接报错（避免「配了但不生效」）。

**在 `stru_hdf`（69 412 六面体）上的实测**（相对误差 均值/最大）：

| | 线性场 | tanh 场 | 内部均值 | 边界均值 | 单次耗时 |
|---|---|---|---|---|---|
| GG | 6.7e-2 / 5.3e-1 | 2.50e-1 / 5.83e-1 | 2.12e-2 | **4.62e-1** | 8 ms |
| LS(3) | **1.7e-14 / 1.2e-13** | **1.03e-1 / 2.26e-1** | 2.13e-2 | **1.78e-1** | 16 ms |

数学上更好是明确的：LSQ 对线性场精确（GG 在歪斜面上不精确）、边界单元误差降 2.6 倍、
内部单元两者打平（网格准正交）。

**但默认值仍是 `green_gauss`** —— 这条是实测撞出来的，不是保守：

| `forestage` 20 步 | 残差 RMS | ρ 范围 | p_min |
|---|---|---|---|
| GG | 1.935e+01 | [0.527, 3.178] | **0.5572** |
| LS(3) | 2.138e+01 | [0.949, 2.819] | **−0.0235** |

LSQ 从第 15 步起在台阶面与底壁的**凹角边界单元**出现负压。根因是限制器约束的是守恒
量、不是压力：`p = (γ−1)(E − ½ρ|V|²)` 是它们的非线性组合，各自有界不蕴含 `p > 0`。
GG 在边界把梯度压掉一半、恰好抹平凹角，把这个缺陷掩盖住了。

**所以：`lsq` 可用、有测试，但要当默认必须先补「重构后 p ≤ 0 就退回一阶」的正性
回退。** 详见 `docs/theory/unstructured_fvm.md` §6。

**新增测试**（`tests/test_gradient.py` 共 20 条）：LSQ 对线性场在**含边界单元**上精确、
1D 网格秩判据全判亏而 3D 全可解、秩亏单元回退后与 GG 逐位相等、未知格式报错、
重构真的按 `gradient` 换算子；另有 `case` 层的「结构化 + gradient 报错」用例。

### Added（非结构网格的梯度重构与限制器）

非结构算例此前只能一阶：MUSCL 走逐轴差分、需要 `StructuredMesh.shape`，非结构网格
拿不到。现在补上 Green–Gauss 梯度与比例限幅，`reconstruction = "muscl"` 在两种网格
上都可用，**配置写法不变**，不用按网格类型改字段。

- **`solver/gradient.py`**：`cell_gradient` / `face_values`。面值用**沿法向的投影比**
  插值，而不是两单元算术平均 —— 后者等于假设面心落在中心连线中点，非均匀网格上
  不成立（实测：写死 0.5 会把梯度从 2.0 算成 1.9286）。边界面取 owner 值（零梯度），
  与 `assemble` 的 ghost 约定一致。
- **`solver/reconstruct.py` `muscl_face_states_unstructured`**：以
  `phi(r) = limiter(1, r)` 复用**同一组**限制器（不需要第二份公式），逐单元取最严面
  的因子（Barth–Jespersen）。`minmod` 严格满足离散极值原理；另两个更锐利、允许轻微越界。
- **`integrate`**：`mesh` 参数接受 `StructuredMesh | UnstructuredMesh`，
  `_reconstruct` 按类型分派。`assemble` / `bc` / 各 stepper 一行未改 —— 两条路径的
  面状态接口本来就一致。
- **`cli`**：两种网格都把 mesh 传给 `integrate`（此前非结构网格传 `None`，等于把
  二阶强制压回一阶）。

**实测**：

| 算例 | 一阶 | 非结构 MUSCL |
|------|------|--------------|
| Sod 400 单元（minmod + SSP-RK3），L1(ρ) | 0.008432 | **0.001603**（5.3×） |
| forestage 69 412 六面体，20 步，ρ 范围 | [0.929, 2.963] | [0.527, 3.178] |
| 同上，每步耗时 | 275 ms | 388 ms |

第二/三行只说明「跑得动、不发散」（无 NaN、无负密度/负压）。3 个 stage 的 SSP-RK3
每步算一次梯度，耗时对比含时间格式差异，**不是**重构开销的性能结论（M4 才建基线）。

**已知局限**（详见 `docs/theory/unstructured_fvm.md`，本轮未修）：

- 边界单元梯度对线性场只有**精确值的一半**（边界面零梯度 ghost 的代价，且不随网格
  加密消失）→ 近边界重构偏耗散。修法：梯度外推或 LSQ。
- Green–Gauss 在**歪斜**网格上不是严格二阶；LSQ 未实现。
- **光滑区三个限制器完全相同**（`r ≥ 1` 时都取满，退化为无限幅中心重构），差异只
  出现在压缩区 `0 < r < 1`。写测试时拿光滑正弦场验证「换限制器有变化」会得到假失败。

**新增测试**：`tests/test_gradient.py`（14 条）覆盖面值投影比、均匀场零梯度、
线性场内部精确、非均匀网格、边界梯度已知偏低（characterization）、三个限制器的
线性精确性与压缩区差异、离散极值原理、缺 mesh 时报错，以及 Sod 端到端 L1 对比。

### Added（非结构场输出：`.vtu` / `series.pvd` / `every` 语义）

非结构 CGNS 算例此前能算但画不出场：`UnstructuredMesh` 只存 `faces` / `cells` / `patches`，
没有单元→顶点连接，无法反推体网格。现在整条链路打通，并且**默认就会留下东西**。

- **`mesh/unstructured.py`**：新增可选字段 `points` / `cell_nodes` / `cell_types`
  （`load_cgns` 内部本来就从 VTK 拿到了这三样，只是没存进容器）。`scale_mesh` 同步缩放
  `points`，但**不缩** `cell_nodes` —— 顶点编号不随尺度变化。
- **`postprocess/writers.py` `write_vtu`**：pyvista 三参数扁平格式（每个单元前置节点数）。
  等长单元整体展平，混合类型才逐单元拼接。网格没有原始几何时明确拒绝，不写残缺文件。
- **`postprocess/pvd.py` `write_pvd`**：`series.pvd` 时序索引。此前 `[output].pvd` 被解析后
  从未被使用（「参数被解析但不生效」的第七例）。`timestep` 写**物理时间**而非步号 ——
  文件名里的 `_000005` 很容易被读成 `t = 5`；`file` 写相对路径，输出目录整体搬走仍能打开。
- **`cli.py`**：`[output].every` 每 N 步写一帧 `<name>_000005.vtu`；`format` 与网格类型的
  校验提前到推进之前。`every` 恰整除总步数时**不重复写末态**，`series.pvd` 只有一条记录。
- **非结构网格的末态总是写一帧**：不设 `every` 时此前什么都不写，而结构化网格一直有末态
  `.vts` —— 同一个 `run` 有两种行为说不过去。
- **`every` 写到结构化算例上直接报错**：逐帧 `.vts` 尚未实现，静默忽略会让用户以为配置生效。

**实测**（`forestage.toml`，69 412 单元，一阶，`--max-steps 7`）：第 5 步一帧
`forestage_000005.vtu`（2.2 MB，t = 0.002701）+ 末态 `forestage.vtu`（t = 0.003781），
`series.pvd` 两条记录；pyvista 读回 `n_blocks=1`、`n_cells=69 412`、`n_points=88 400`、
字段 `rho/u/p`、bounds 与缩放后一致。`--max-steps 5` 时只剩一帧（末态复用，不重写）。

**新增测试**：`write_vtu` 往返（顶点数 / 类型码 / 按形心反查场值 / `-1` 补齐的混合单元）、
`write_pvd`（相对路径 / 小步长时间戳 / 子目录帧 / 空集合）、cli 的末态补帧与 `every` 报错。

### Added（M1：1D 可压 Euler 主链路）

算例 TOML → `.vts` 的完整链路已打通：`load_case` → `build_mesh` → `build_initial`
→ `integrate` → `write_vts` / `write_residual_csv`。

- **`solver/assemble.py`**：面通量 → 单元残差（DATA_MODEL §6 的 `dU/dt = -(1/V)∮F·n·A`）。
  owner 加、neighbor 减，最后统一取负再除体积；三个易错点分别由「内部面/边界面分段
  处理」「显式取负」「先散射后除体积」保证。**边界目前只有零梯度（透射）**。
- **`solver/time/`**：`rk4.py`（经典四阶，**非 SSP** —— 当前一阶空间离散的耗散已足以
  抑制振荡；将来引入 MUSCL 时必须换 SSP-RK3）、`cfl.py`（谱半径取面**两侧最大值**，
  只看 owner 会在间断处低估步长）、`integrate.py`（推进到 `t_end` 并记录残差历史）。
- **`case/`**：`schema.py`（冻结容器）、`parse.py`（TOML + §13 的 14 条校验）、
  `build.py`（配置 → 张量）。**合法但未实现的枚举值一律以 `CaseError` 拒绝**，不让用户
  以为参数生效了。退化方向的 patch 自动补 `symmetry`：1D 展开成 `(nx,1,1)` 后有 4 组
  退化 patch，要求用户手写四段无意义配置不合理。
- **`postprocess/`**：`writers.py`（`.vts`，`StructuredGrid`；pyvista 为可选依赖）、
  `residual.py`（残差 CSV）。只消费 `solver.state` 容器，不 import `solver.eos`。
- **`cli.py run <case>`**：串起全链路并输出步数/时间/残差与产物路径；
  `--cfl` / `--t-end` / `--max-steps` 供调试覆盖。
- **`cases/sod.toml`** 与 `tests/sod_exact.py`（Toro 精确解，仅测试用）。

**端到端实测**（400 单元，MUSCL + minmod，SSP-RK3，CFL=0.5，t=0.2，381 步）：
`L1(ρ)=0.002543`、`L1(u)=0.004140`、`L1(p)=0.001753`；ρ 与 p 严格落在初值区间内，
无过冲。误差排序 `p < ρ < u` 与理论一致（压力跨接触间断连续、速度在膨胀扇内梯度
最陡），说明误差主要来自接触间断的数值抹平而非解错。该组数字作为 M1 回归基线。

**注意 L1 对时间格式不敏感、但对空间格式敏感**：同算例换回经典 RK4 得到完全相同的
三个 L1（残差则从 `3.651043e+00` 变为 `3.651312e+00`），因为一阶空间离散的 O(h)≈1e-2
远大于 3/4 阶时间格式在 dt≈1e-3 下的差异。所以**判断时间格式是否生效不能看 L1** ——
那需要 `test_scheme_actually_selects_the_stepper`（单步结果对比）。反之空间格式的
差异在 L1 上一目了然（见下节 3.2–3.9 倍）。

### Added（MUSCL + 三个限制器）

- **`solver/limiters.py`**：`minmod` / `van_leer` / `van_albada`，全部向量化纯函数。
  约定 `limiter(back, fwd)` 返回**受限的中心差分斜率**；三者在 `back == fwd`（局部
  线性）时都返回 `back`，异号（局部极值）时返回 0 —— 后者正是防过冲的机制。
  `resolve_limiter` 对未知名字直接报错，不回退。
- **`solver/reconstruct.py`**：MUSCL 面状态重构。单元编号是 `i*ny*nz + j*nz + k`
  （k 最快），因此 `q.reshape(nx,ny,nz,nv)` 与内存布局一致，不需要重排。面方向由
  `normal.abs().argmax()` + 符号判定，不依赖 `index(i,j,k)` 反查。
- **`assemble` 增加可选 `face_states_fn`**：由调用方注入重构闭包，`assemble` 保持对
  网格类型无感知。重构只覆盖**内部面** —— 边界面固定零梯度，重构不改变这一点，把边界
  塞进重构会让每个实现都重复一遍边界语义。
- **`integrate` 增加 `mesh` 参数**：MUSCL 的逐轴差分要用 `shape`，缺了它明确报错并
  提示改用 `first_order`。
- **`case/parse.py`**：放开 `muscl`，并强制「`muscl` 必须配 `ssp_rk3`」。
- **边界单元刻意退化为一阶**：单元 0 与末单元缺一侧差分，斜率为 0。单侧差分会放大
  边界噪声，而 MUSCL 的收益主要在内部。这条由线性场测试的验证范围固定下来。

**实测（同一算例、同一 `ssp_rk3`、同样 381 步，只改重构阶数）**：

| 重构 | L1(ρ) | L1(u) | L1(p) |
|------|-------|-------|-------|
| `first_order` | 0.008432 | 0.013297 | 0.006829 |
| `muscl` + minmod | **0.002543** | **0.004140** | **0.001753** |

降幅 3.2–3.9 倍，步数完全相同 —— 是纯格式改进，不是靠多算。误差排序 `p < ρ < u`
在两种格式下都保持，说明改进没有破坏物理一致性。

### Added（边界条件 ghost：wall / symmetry / inlet / outlet / farfield）

边界不另设通量格式 —— 它只是给边界面一个外部状态，走同一套 HLLC。这样边界与内部
的离散一致，不会出现两套通量实现彼此漂移。

- **`solver/bc.py`**：`BoundaryRegion` + `make_ghost_states_fn`。`wall` / `symmetry`
  法向速度取反（`u - 2(u·n)n`），使界面质量通量恰为 0；`inlet` 取给定状态；
  `outlet` 零梯度外推 + 钉静压；`farfield` 按 `u·n` 符号在远场与零梯度间切换
  （简化判断，未按 Riemann 不变量区分声波方向）。`periodic` 未实现：需要面配对信息，
  而 `BoundaryPatch` 只存面号。
- **`assemble` 的 `FaceStates`**：把「内部面重构」与「边界面 ghost」打包成一个对象。
  两个回调平铺会让 stepper 超过 6 个参数，撞上复杂度门禁。
- **`integrate(..., boundary_regions=...)`**、**`case.build_boundary_regions`**。
- `_M1_SUPPORTED` 放开到 5 种，只剩 `periodic`。

**接通后暴露出的配置错误**（这条比新增功能本身更值得记）：

`cases/sod.toml` 的 `[boundary.x_max] p = 1.0` 一直是错的 —— 右侧初始压力是 0.1。
在零梯度路径下 `outlet` 的 `p` 根本没被读取，错误因此不显形；接通 ghost 后边界真的
钉压力，凭空造出 1.0 vs 0.1 的阶跃，波反射回计算域，`L1(ρ)` 从 `0.002543` 暴涨到
`0.107655`（42 倍）。修正为 `p = 0.1` 后 L1 精确回到原值。

**「参数被解析但不被使用」是最难发现的错误形态**：不报错，只让配置里写错的值一直
沉默，直到某天接通消费方。同一模式本轮出现五次（`scheme`、`reconstruction`、
`limiter`、`mesh`、`boundary_regions` 各漏传或未接通一次）。

新增 8 条测试：wall 法向速度取反 / 压力不变、inlet 给值、outlet 钉压、farfield
流向切换、未覆盖面报错、未知 kind 报错、必填字段缺失报错。

### Fixed（`StructuredMesh.index()` 与 `build_structured` 编号约定不一致）

`index()` 按 i 最快（`i + nx*j`），而 builder 实际生成的是 k 最快
（`k + nz*(j+ny*i)`）。实测 `(3,2)` 网格 6 个格点里只有 2 个角点碰巧对上，其余 4 个全错。

改 `index()` 去迁就 builder（文档本就要求两者一致），并把 `docs/DATA_MODEL.md` §4.3、
类与方法 docstring 由「x 最快（C 顺序）」改为「k 最快（Fortran 顺序）」。

防再次漂移的不是改过的 6 处断言（下次改 builder 照样能改测试来「修好」），而是新增的
`test_index_agrees_with_cell_centers`：拿 `index()` 的返回值去查 `cells.center`，要求它
等于该格点的物理坐标 —— 不看公式形式。覆盖 1D/2D/3D，其中 `(2,3,2)` 这类非立方形状
能抓「碰巧对称」的假通过（这次正是栽在这种巧合上）。

### Changed（破坏性：求解器内部改用无量纲量）

- **引入无量纲化**（[ADR 0003](docs/adr/0003-nondimensional-formulation.md)）：推翻原先
  「内部统一有量纲 SI、M1–M4 不启用无量纲化」的规定。`DATA_MODEL.md` §2 与
  `theory/README.md` §2.4 已同步改写。
  - **动因**：`CASE_FORMAT.md` 的 `sod.toml` 写的是 `rho=1.0 / p=1.0 / t_end=0.2` ——
    这些是 Sod 的标准**无量纲**初值，而文档同时声称 SI，示例与契约互相矛盾
    （按 SI 解释就成了「1 Pa 的激波管」，不对应任何标准算例）。
  - **参考量约定对齐 `asimu`**：由 `[freestream]` 自动推出，`L_ref = 1`、`U_ref = a_inf`、
    `T_ref = T_inf`、`p_ref = gamma * p_inf`、`t_ref = L_ref / U_ref`。
  - 无量纲气体常数取 `R* = R * T_ref / U_ref^2 = 1/gamma`（与「来流 rho* = T* = 1、
    p* = 1/gamma」自洽）。注：asimu 源码此处写的是 `U_ref^2 / T_ref`（与本式互为倒数），
    代入它自己的 EOS 会得 `rho*_inf = 1/(gamma^2 R) != 1`，故本仓库取使 `rho* = 1` 的那个。
  - **Sod 等以无量纲形式定义的算例不做缩放**（与 asimu 一致）：其经典初值已归一。
  - `[freestream]` 是「算例数值是否有量纲」的开关：给了就按 SI 归一化，没给就视为
    已是无量纲。`CASE_FORMAT.md` §5.2 已补该段定义，§13 补校验规则 13 / 14。
  - 代价：每个容器须明确无量纲口径。

### Added（结构化网格生成器）

- **`loaders.build_structured(shape, bounds, runtime)`**：均匀 1D / 2D / 3D 结构化网格。
  此前 `structured.py` 只有容器、没有生成器，1D 扩散与 Sod 算例无网格可用。
  - 内部一律展开成**六面体**（1D 即 `(nx,1,1)`、2D 即 `(nx,ny,1)`），面拓扑、几何度量、
    自检全部复用三维那一套，不为低维另写分支。
  - 代价说清：退化方向也产生边界面，1D 网格因此有 6 组 patch；非主方向在物理上
    等价于无限大平板，算例配 `symmetry` 即可。
  - `patches` 按 `x_min` / `x_max` / `y_min` … 命名，与 CASE_FORMAT §4.1 的坐标键一致；
    `default_kind` 只是占位，权威来源仍是算例 TOML（DATA_MODEL §4.3）。
  - 放在 `loaders.py` 而非 `structured.py`：面拓扑构建本就集中在 loaders，这样
    `structured.py` 保持「纯容器 + 索引」的职责，不必反向依赖 IO 层。

验证：1D(10) / 2D(4×3) / 3D(2×2×2) 的总体积分别 1.0 / 2.0 / 1.0，内部面 9 / 17 / 12，
边界面 42 / 38 / 24，六组 patch 面数合计与边界面总数逐一相等，`check_mesh` 均通过。

### Added（CGNS 边界条件读取）

- **`mesh/cgns_bc.py`**：读 CGNS 的 ZoneBC 树并填充 `BoundaryPatch`。此前 `patches` 恒为空 ——
  solver 一开工就没有任何边界条件可用，`CASE_FORMAT.md` §7 的 patch 双向核对也无从实现。
  - **只有 h5py 能读**：VTK 9.6 的 `vtkCGNSReader` 不暴露任何 BC API（实测确认，连
    `GetNumberOfBCDataArrays` 都不存在）。h5py 归入 `post` extra，代码里函数内 import。
  - **结构化**（`PointRange` + `GridLocation=Vertex`）：顶点范围 → 方向 → 该方向局部面 →
    全局面号，无损映射。为此 `loaders` 新增「(单元, 局部面号) → 全局面号」查找表；
    公开的 `build_faces` 签名保持不变。
  - **非结构**（`GridLocation=FaceCenter`）：BC 的元素范围指向 zone 下的 `Elements_t` 面元素集
    （TRI_3 / QUAD_4），按**顶点集合**匹配落地。刻意不走 `ParentElementsPosition` ——
    CGNS 与 VTK 的单元面编号顺序不同，逐类型手写映射表错一次就全盘错位，而顶点集合无歧义。
    一条 BC 的范围可能跨多个元素集（实测 `mix.cgns` 的 OUT 同时覆盖 tri_OUT 与 quad_OUT），
    因此逐集求交集。
  - **按 family 聚合** patch（`wall`/`symm`/`in` → wall/symmetry/inlet），判不出类型即报错，
    不静默当成 wall。
  - ADF 容器读不了（h5py 只支持 HDF5）；`load_cgns` 新增 `read_boundary` 开关供纯几何场景用。

### Fixed（BC 映射实测暴露的三处错误）

- **zone 名对不上**：VTK 报出的是它的类名（`vtkStructuredGrid`），CGNS 里是 `blk-1`。
  几何读取不用这个名字所以一直没暴露，接 BC 才撞上；单 zone 时回退到唯一的 `Zone_t`。
- **顶点范围多算一层**：顶点 `[1,100]` 对应单元 `[0,98]`（99 个），写成 `[0,99]` 会多出一整层，
  边界条件落到域外。
- **单元编号约定**：`_structured_cell_nodes` 经 `meshgrid(...).ravel()` 展开，是 **k 最快**，
  而 CGNS 自身是 i 最快。映射复现的是本项目内部顺序，测试专门钉住这一点。

验证：`lidcavity.cgns`（结构化 99×99×9）读出 3 个 patch —— symm 19602 + wall 2673 + in 891 = **23166**，
与边界面总数一致、无重叠、全部落在边界面区间。
`mix.cgns`（非结构 221 万单元 TET+WEDGE）读出 IN 14605 + OUT 15537 + WALL 28664 = **58806**，
同样与边界面总数一致、无重叠。

### Added（网格容器拆分）

- **`mesh/unstructured.py` / `mesh/structured.py`**：把原先定义在 `loaders.py` 里的 `Mesh`
  拆成两个容器 —— `UnstructuredMesh`（`faces`/`cells`/`patches`）与 `StructuredMesh`
  （多一个 `shape` 与 `index(i, j, k)` 逻辑索引映射）。理由：`Mesh` 是跨模块边界容器，
  却定义在 IO 适配层、且未登记进 `DATA_MODEL.md`，违反 AGENTS §2.2。只有 1 处构造点、
  `tests/` 无直接引用，现在拆成本最低；等 `solver/` 全量依赖后再改就贵了。
- **`boundary.validate_patches`**：构造期校验三条不变量 —— patch 名唯一、面编号落在
  `[0, n_faces)`、同一张面不出现在两个 patch（否则会重复施加边界条件）。用 `torch` 归约
  实现，不逐面遍历。两个容器复用同一份实现，避免各写一遍。
- **`tests/test_mesh_containers.py`**：1D / 2D / 3D 索引映射、`shape` 与单元数一致性、
  跨维误用（1D 传 `j`）、越界、以及边界分组校验的正反例。

### Changed（契约登记与类型检查）

- `docs/DATA_MODEL.md` §4.5 由文字描述改为字段表 + 不变量清单，两个容器正式成为
  「模块边界可传」的冻结容器。
- `docs/ARCHITECTURE.md` §4.3：`structured.py` / `unstructured.py` 由「未实现」标为 ★。
- `pyproject.toml`：两个新文件加入 basedpyright `strict` —— 契约容器不容类型漂移。
- `mesh.load_cgns` 返回类型由 `Mesh` 改为 `UnstructuredMesh`；`mesh/__init__.py` 导出两者。

### Added（CI 门禁）

- **`just ci`**：CI 专用**只读**门禁，与 `just check` 同源但去掉 `fmt`
  （`lint complexity type secrets lint-docs test`）。理由：`check` 的第一步 `fmt` 会就地
  重写文件，「改写后再判定通过」等于格式门禁从未生效。
- **`.github/workflows/ci.yml`**：五个 job —— `check`（`just ci`，阻塞）、`matrix`
  （py3.12 / 3.13，阻塞）、`slow` / `gpu`（非阻塞）、`audit`（`pip-audit --skip-editable`，
  阻塞）。所有 job 只调用 `just` 配方，不内联命令。先装 CPU 版 torch 以避开 GB 级 CUDA wheel。
  **未在 runner 上实跑过**；`slow` job 对 pytest「无匹配用例」的退出码 5 做了显式放行，
  `gpu` job 先探测 CUDA，无设备则跳过并告警。
- **`just test-slow` / `just test-gpu`**：按标记单独跑，供上述两个 job 调用。

### Fixed（工程配置）

- **`just complexity` 改用 `{{PYTHON}} -m lizard`**：原先调用裸 `lizard`，而它装在
  `~/.local/bin` 而非解释器环境里，CI runner 上会直接 `command not found`。

### Fixed（文档校准）

消的是**反向失真**：把已经实现的东西写成「尚未开始」，会让后续排期误判。

- `README.md` 状态段原写「只包含工程文档与数据契约，数值内核尚未实现」，
  `docs/README.md` 头部与 `CHANGELOG.md` 说明段同类。现统一改为以
  `docs/ARCHITECTURE.md` §7 状态表为唯一准绳，并声明本文不再重复维护该表
  ——重复维护过一次，就产生了「mesh 数值实现尚未开始」这类与 1053 行实现矛盾的记录。
- `docs/ARCHITECTURE.md` §4.3 目录树加 ★ 标注实际落地情况；`loaders.py` 的描述由错误的
  「VTS / VTU 读取」改为 CGNS；`structured.py` / `unstructured.py` 明确标注未实现。§7 工程配置行同步。
- `docs/CASE_FORMAT.md` §4.2 `format` 枚举补 `cgns`，并注明读取已实现、`case/` 接线未实现。
- `docs/TESTING.md` §9 CI 矩阵与 §10 本地命令改为与 workflow / justfile 实际一致。
- `README.md` 目录树补 `.github/`，`cases/` `testdata/` `benches/` 标注「待创建」。
- `CONTRIBUTING.md` 命令表补 `just ci`。
- **笔误**：原文写「`check` 由 4 步扩为 6 步」，实际列出 7 项。

### Added

- **文档骨架**：确立 `pycfd` 为基于 PyTorch 的有限体积 CFD 求解器，采用 `mesh` / `solver` / `postprocess` 三主干 + `core` / `case` 两薄支撑的分层。
- **`README.md`**：定位、四条不可让渡的设计选择（一套代码多后端 / 自动微分先行 / 契约优先 / 可验证）、M1–M4 能力规划、明确非目标、目录结构、文档索引。
- **`AGENTS.md`**：硬约束入口——依赖方向、张量契约（SoA、`(n_cells, n_vars)`、守恒量分量顺序）、数值内核写法（禁逐单元循环 / 禁 `solver/` 内 import numpy / 禁每步 H2D）、精度策略、依赖策略、目录职责、需人工确认的 6 类变更、工作流、文档同步义务、验证纪律。
- **`docs/ARCHITECTURE.md`**：分层依赖图与 5 条硬规则、三模块职责与目标文件布局、5 条关键设计决策（D1 PyTorch 后端 / D2 三主干 / D3 精度运行期参数 / D4 自动微分先行 / D5 面-单元散射装配）、端到端数据流、模块状态表、M0–M4 演进路线、扩展点对照表、已知风险与措施。
- **`docs/DATA_MODEL.md`**：三条铁律、单位与量纲（SI，无量纲化不启用）、`Runtime`（dtype/device 唯一来源）、网格容器（`Faces` / `Cells` / `BoundaryPatch` / `StructuredMesh` / `UnstructuredMesh`）、求解器容器（`Conserved` / `Primitive` / `Residual` / `SolverState` / `SolverConfig`）、残差装配的符号与 `index_add_` 散射约定及三个易错点、dtype/device 策略（含散射实测数据）、autograd Jacobian 约定、缓存与失效、契约变更流程。
- **`docs/CASE_FORMAT.md`**：算例 TOML v1 schema（`compute` / `mesh` / `physics` / `initial` / `boundary` / `time` / `numerics` / `output` / `restart`）、`sod.toml` 与 `channel2d.toml` 两份完整示例、12 条校验规则与报错优先级、版本演进规则。
- **`docs/TESTING.md`**：按「能发现哪类错误」排序的测试优先级、目录与 pytest 标记、收敛阶测试范式（含容差取值理由）、守恒性测试、Jacobian 自校验、架构约束测试（`ast` 扫描 import 图）、后端矩阵、golden `.npz` 约定、CI 五 job 矩阵、性能基线门槛。
- **`docs/theory/README.md`**：统一符号表（含代码标识与单位）、方程形式与约定（守恒形式、理想气体 EOS、时间离散、无量纲化立场）、11 条理论条目索引与撰写时机、验证算例表、写作要求。
- **`docs/adr/0001-pytorch-backend.md`**：记录以 PyTorch 作为唯一计算后端的决策——三条理由（一套代码覆盖 cpu/cuda × f64/f32、autograd 提供 Jacobian 第一实现、`index_add_` 散射可复现）、五种备选方案的放弃理由、正负后果（含依赖体积与消费级 GPU fp64 比例限制）、验证方式、重审条件。
- **`docs/adr/0002-three-module-split.md`**：记录三主干 + 两薄支撑的划分决策——两种极端切分的失效模式、`solver/` 内部允许细分子包的理由（跨主干是契约、主干内是组织手段）、四个被否决方案、负面后果与应对、执行方式、重审条件。
- **`docs/README.md`**：文档索引（按角色读的入口表、文档清单与状态、写作约定、待补清单）。
- **`CONTRIBUTING.md`**：环境准备（复用既有 torch 环境、非交互式 shell 的 `python` 不可用问题及处理方式）、常用命令、分支与 Conventional Commits 规范、代码要求、测试最低要求矩阵、文档同步义务、PR 描述要求、禁止事项。
- **`SECURITY.md`**：适用范围（本地计算库，无网络服务）、支持版本、私有上报渠道、依赖审计（`pip-audit` 阻塞合并）、不可信输入的已知风险（网格文件 / 算例路径越界 / 资源耗尽，均如实标注「当前不阻止」）、凭据管理、不在范围内的事项。

### Added（工程骨架，步骤 0–1）

- **`git init`**：仓库初始化于 `main` 分支。提交规范（Conventional Commits）自此可执行。
- **`pyproject.toml`**：hatchling 构建后端；`requires-python >= 3.12`；必需依赖 `torch` / `numpy`；extras `post`（pyvista/matplotlib）与 `dev`（pytest/pytest-cov/ruff/basedpyright/lizard）；ruff（line-length 100，`E,F,I,UP,B,SIM,PERF,NPY,ANN,RUF`）、basedpyright（`standard` + `core`/`mesh`/`solver` 局部 `strict`）、pytest（`gpu`/`slow`/`oracle` 标记、`pythonpath = ["src"]`）。
- **`justfile`**：`fmt` / `lint` / `type` / `test` / `check`，与 CI 同源；解释器按 `$PYCFD_PYTHON` → `./.venv` → 本机既有 torch 环境 → `python3` 依次解析。
- **`.gitignore`**：Python 产物、工具缓存、`output/` 运行产物。
- **`src/pycfd/` 包骨架**：`core` / `mesh` / `solver` / `postprocess` / `case` 五个子包；`cli.py` 仅提供 `--version`，`run` / `check-mesh` 待 `case/` 与 `solver/` 落地后接入（不提供「能跑但什么都没做」的占位子命令）。
- **`tests/test_architecture.py`**：以 `ast` 扫描 `src/pycfd` 的 import 图，断言 4 条依赖规则——`mesh` 不得依赖 `solver`/`case`/`postprocess`/`cli`；`core` 不得依赖任何领域模块；`postprocess` 仅允许消费 `solver.state`；`solver` 内不得 import `numpy`。另为扫描器本身写了 6 条「注入违例必须被捕获」的元测试，避免扫描器写错时断言静默空转。
- **`tests/test_cli.py`**：`--version` 与无参兜底的冒烟测试。

### Added（提交钩子与文档检查）

- **`.pre-commit-config.yaml`**：钩子全部用 `repo: local` 并委托 `just` 配方，不克隆远端 hook 仓库
  （本机 HTTP 代理会使拉取超时），同时保证 pre-commit 与 `just check` 永远同一套规则。
  已安装 `pre-commit` / `commit-msg` / `pre-push` 三类钩子。
- **`tools/check_commit_msg.py`**：commit-msg 校验 Conventional Commits，只拒绝并给出格式提示，不自动改写。
- **`tools/check_markdown_width.py`**：Markdown 行宽检查，按**显示宽度**计量（东亚宽字符算 2 列），
  支持基线豁免与行尾 `<!-- md-width-ok -->` 单行豁免。
- **`.editorconfig`**：统一编码、换行符、缩进；Markdown 不裁剪行尾空白（CommonMark 硬换行语义）。
- **基线文件**：`.secrets.baseline`（密钥扫描，当前扫描结果为空）、
  `.markdown-width-baseline.json`（历史文档 118 行超长豁免）。
- **`justfile` 新增配方**：`complexity`（lizard，CCN>15 / 函数长度>100 / 参数>6）、
  `secrets` / `secrets-baseline`、`lint-docs` / `docs-baseline`；
  `check` 由 4 步扩为 7 步：`fmt lint complexity type secrets lint-docs test`。

### Added（core 层）

- **`core/runtime.py`**：`Runtime(dtype, device)` —— dtype/device 的唯一来源。
  校验在构造时完成（只允许 f64/f32 与 cpu/cuda）。`tensor()` 是唯一张量构造入口，
  dtype 按契约推导：bool 保持 bool、浮点用 runtime dtype、整数恒 `int64`，并保证 C 连续。
  `from_spec(dtype, device)` 解析算例字符串；`DEFAULT_RUNTIME` = cpu + float64。
- **`core/errors.py`**：`PyCfdError` 基类 + `CaseError` / `MeshError` / `SolverError` /
  `IoError` / `MissingOptionalDependency`。后者把安装提示直接写进异常消息。
- **`core/timing.py`**：`Timer.section()` 按名称累计耗时、`summary()` 输出毫秒摘要。
- **测试**：`tests/test_runtime.py`、`tests/test_errors.py`、`tests/test_timing.py`。

### Added（mesh 基础容器与几何度量）

- **`mesh/topology.py`**：`Faces(owner, neighbor, area, normal, center, is_boundary)`，
  构造时校验六个字段形状；`n_interior` 按「内部面在前」的排序契约切片。
- **`mesh/cells.py`**：`Cells(volume, center)`，校验形状与单元数一致。
- **`mesh/boundary.py`**：`BoundaryKind`（`StrEnum`，取值与 CASE_FORMAT §7 一致）+ `BoundaryPatch`。
- **`mesh/metrics.py`**：`polygon_area_normal_center`（扇形三角化，三角形与四边形同一路径）、
  `cell_volume_from_faces`（散度定理逐面累加；边界面必须切片排除，否则 -1 会散射到末单元）。
- **`mesh/check.py`**：七条几何自检——体积正性、面积正性、法向归一、法向定向、
  内部面在前、`is_boundary` 与 `neighbor` 一致、总体积守恒；每条都给出最差单元/面的编号与数值。
- **测试**：`tests/test_mesh_geometry.py` 以可手算的单位立方体为基准（体积 1、面积 1、
  法向沿坐标轴），并含「该报错 / 该放行」双向对照，避免恒抛异常的假检查通过测试。

### Added（CGNS 网格读取）

- **`mesh/loaders.py`**：CGNS 读取 + 「单元→面」拓扑构造，两层分离：
  `build_faces_from_cells`（纯数组、不依赖 VTK、可单测）与 `load_cgns`（只负责把文件
  读成「点坐标 + 单元连接」）。几何经 VTK 读取，同时覆盖 HDF5 与 **ADF** 两种容器；
  支持结构化与非结构网格，单元类型 hexahedron / tetra / wedge / pyramid。
- **拓扑算法**：按单元类型展开面 → 顶点排序作键去重 → 出现 2 次为内部面、1 次为边界面
  → 法向由绕序决定（owner 取编号较小侧、模板统一朝外）→ 重排为「内部面在前」。
  另有**重复单元**与**非流形面**两项入口检查：前者会让体积翻倍且所有几何自检仍然通过，
  属最隐蔽的静默错误。
- **`metrics.cell_centroid_from_faces`**：由面几何按散度定理算形心，使 `Cells` 完全
  由 `Faces` 推出，不必保留单元顶点数组。
- **测试**：`tests/test_mesh_loaders.py` 以可手算的单位立方体/四面体为基准验证。

### 实测（真实网格，`just check` 之外的手工验证）

| 网格 | 容器 | 单元 | 面 | 内部面 | 边界面 | 耗时 |
|------|------|------|-----|--------|--------|------|
| lidcavity (100×100×10) | HDF5 结构化 | 88 209 | 276 210 | 253 044 | 23 166 | 0.74 s |
| cylinder (150×59×15) | HDF5 结构化 | 120 988 | 374 504 | 351 424 | 23 080 | 0.67 s |
| project1 (HEX) | **ADF** 非结构 | 59 256 | 198 486 | 157 050 | 41 436 | 0.28 s |

拓扑对账：`2×内部面 + 边界面 = 单元数×每单元面数` 在三套网格上均严格成立
（例：`2×157 050 + 41 436 = 355 536 = 59 256×6`），且全部几何自检通过。

### Added（混合单元类型支持）

- **`loaders.py` 支持同一网格内 TET / WEDGE / HEX / PYRAMID 混用**：按单元类型分组
  展开面，三角形面补齐到最长面（用**该面首顶点**填充，产生零面积三角形，对面积/
  法向/面心求和无影响；若用 -1 填充则 `points[-1]` 会静默取到最后一个点）。
- **`_local_faces_array`**：`WEDGE` / `PYRAMID` 的面模板同时含三角面与四边形面、
  长度不齐，`np.asarray` 会直接失败 —— 在类型内先补齐。
- ~~**`_vertex_centers`**~~：按类型只用**真实顶点**算中心（`cell_nodes` 已按最长单元
  补齐，整行求均值会让扁平单元的中心偏向首顶点）。**已在「Fixed（面拓扑与法向定向）」
  中删除** —— 法向改由绕序决定后不再需要几何定向。
- **测试**：新增 5 个用例（TET+WEDGE 共享三角面、体积求和、几何自检全通过、
  补齐不扭曲三角形面积、未知类型仍报错）。

### Fixed（面拓扑与法向定向）

三处独立缺陷，均用可手算的标准单元坐标与真实网格验证过：

- **面模板绕序不统一**：`wedge` / `pyramid` 的 `LOCAL_FACES` 绕序与 `hexahedron` /
  `tetra` 相反。按标准单元坐标逐面实测，朝外面数为 `hexahedron` 6/6、`tetra` 4/4、
  `wedge` **0/5**、`pyramid` **0/5** —— 后两者每个面都是反的。已统一为朝外。
  混合网格中 `wedge` 占 34 万个，这是此前「43% 内部面法向反向」的主因。
- **面键被补齐位污染**：三角面补齐到四边形面时，补位取的是各面自己的首顶点，
  同一张面在两种单元下会得到不同键，导致跨类型共享面去重失败。
  修复后 `mix.cgns` 面数 5 677 404 → **4 810 723**、内部面 3 885 236 → **4 751 917**，
  即此前约 86 万张内部面被错拆成两张边界面。修复后
  `2×内部面 + 边界面 = 单元数×每单元面数` 精确成立
  （`9 562 640 = 1 494 910×4 + 716 600×5`）。
- **owner 取错侧**：原先 owner 取「先出现的原始面」所属单元，来自哪侧随机，
  绕序方向随之随机。改为 **owner 取编号较小的单元、面绕序取该侧**，与 OpenFOAM
  等求解器的做法一致，法向因此由绕序天然决定。

随之调整：

- `build_faces` 新增**绕序自检**：同一张内部面在两侧单元下的面积向量必须严格反向。
  该判据不依赖几何中心，对任意长宽比成立（实测 `mix.cgns` 4 751 917 个内部面无例外）。
- `check_face_orientation` 新增关键字参数 `strict_geometric`，默认**不再**跑形心连线
  判据 —— 该判据在长宽比极大的扁平单元上必然误报（见「已知限制」）。
  既有调用不受影响（仅新增带默认值的关键字参数）。
- 删除不再需要的 `_orient_normals` / `_vertex_centers`：几何定向整套退出，纯靠绕序。
- 修正测试用例中不合规的四面体顶点顺序（`[0,1,2,6]` → `[0,2,1,6]`）：原顺序第 4 点
  落在底面右手侧的**反面**，有向体积为负，此前被几何定向掩盖。

### 已知限制（尚未实现 / 已实测的边界，非缺陷）

- **CGNS 的 BC 树未读取**：`Mesh.patches` 目前恒为空。BC 在 SIDS 的 `ZoneBC/dom-*`
  与 family 里，需另经 h5py 读取；**ADF 格式连 h5py 也读不了**。
- **多 zone 不支持**：`dualcone.cgns` 有 13 个 zone，当前明确报错而非静默只读第一个。
- **形心连线判据在极端扁平单元上不可用**（已绕开，非缺陷）：`mix.cgns`（221 万
  单元，TET+WEDGE）上有 992 个内部面满足 `normal·(c_nb − c_own) < 0`。这些面所在
  单元的长宽比约 **26000:1**（厚约 0.001、长约 26），相邻单元形心连线几乎沿面内
  方向、法向分量极小，不足以判定朝向。
  已确认问题出在**判据**而非法向：全部 4 751 917 个内部面的两侧绕序严格反向
  （点积 `-1.000000`，无一例外）、1984 个涉事单元体积全为正、且每个单元只涉及 1 个面。
  因此法向改由绕序决定（见上文 `Fixed`），`check_face_orientation` 的几何判据
  降为 `strict_geometric=True` 可选。若仍要在扁平网格上用几何判据，需改用与法向
  无关的四面体分解算形心（仅依赖顶点），目前未实现。
- `CASE_FORMAT.md` §4.2 的 `format` 枚举仍只有 `auto/vts/vtu`，待 `case/` 落地时补 `cgns`。

### 说明

- 契约类文档描述的是**目标态**。任何能力在实现并被 `just check` 或实际运行证实前，
  均视为「待实现」。
- **逐模块实现状态以 `docs/ARCHITECTURE.md` §7 的状态表为唯一准绳**，本文不重复维护该表
  （重复维护过一次，就出现了下面这段自相矛盾的记录）。
- 工程配置与 `src/pycfd/` 骨架已创建，`just check` 已跑通。CI workflow 已创建
  （`.github/workflows/ci.yml`），但**未在 runner 上实跑过**（仓库当前无 remote）。
- `mesh/` 已实现容器、几何度量、几何自检与 CGNS 读取；`solver/` / `case/` / `postprocess/`
  仍只有包级 docstring。**`mesh/` 的结构化 1D 与非结构 2D 生成尚未开始。**

### 待定

- 开源许可证未选定（候选：Apache-2.0 / MIT）。
- golden 数据来源未定（自建解析解 / 文献基准 / 外部参考解导入）。
- f32 GPU 路径的定位未定（实验档 vs 正式验收项）。
