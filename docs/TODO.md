# 待办：粘性链路的剩余接线

> 本文只列**可执行的下一步**与**验收判据**。模块状态以
> [ARCHITECTURE.md](ARCHITECTURE.md) §7 为唯一准绳，本文不复制状态表、不写"以后优化"这类
> 无法核对的事项。完成一项就删一项，删掉的记进 [CHANGELOG](../CHANGELOG.md)。

## 现在站在哪里

> **注意（历史快照）**：本节写于「三块零件互不连接」的时候。T1–T4 均已完成 ——
> `case/parse.py` 的 `_IMPLEMENTED["physics.model"]` 已含 `navier_stokes`，
> 粘性通量也已接入 `assemble`（下面几节各自有验收记录）。保留原文只为留住当时的
> 推理过程，**不要据此判断现状**；现状看 [ARCHITECTURE.md](ARCHITECTURE.md) §7。

粘性（`navier_stokes`）的三块**零件**已落地并且**互不连接**：

| 零件 | 位置 | 状态 |
|------|------|------|
| 无量纲 Sutherland `mu_hat(T_hat)` | `solver/viscosity.py` | 完成，16 条测试 |
| `[physics].reynolds` / `sutherland` 字段 | `case/schema.py`、`case/parse.py` | 完成，Euler 下给出即报错 |
| 面粘性通量 `viscous_flux` | `solver/viscous.py` | 完成，9 条测试（Couette/Fourier 解析对照 + 壁面摩擦） |
| `wall_no_slip` 壁面 + 边界面 ghost 差商 | `solver/bc.py`、`viscous.py` | 完成，4 条 ghost 测试 |

**但 `model = "navier_stokes"` 仍被 `_require_implemented` 拒绝**，因为下面两项没做。
最后一条是硬约束：`assemble` 里没有粘性通量，就没有任何算例会走到 `viscous_flux`。

## ~~T1. 壁面 no-slip ghost~~ ✅ 已完成

`BoundaryKind.WALL_NO_SLIP`（`kind = "wall_no_slip"`）：ghost 速度 `-u`（全部取反），
ρ / p 零梯度（绝热）。`viscous_flux` 新增 `ghost` 参数，边界面因此用真实法向差商。

验收结果：

- `test_no_slip_face_velocity_is_zero`：面心插值速度恰为 0。
- `test_no_slip_mass_flux_is_zero`：HLLC 质量通量为 0（壁面不传质）。
- `test_no_slip_ghost_produces_wall_friction`：均匀流 + 双壁面，剪应力精确等于
  `mu·2u_c/d`（`flux_x = 8U/Re·A`，两张壁面同号 —— 都是阻力）。
- `test_without_ghost_wall_friction_is_missing`：对照，不给 ghost 时通量全零。

实测推翻了我一个先验：我原以为两张壁面的通量应该随法向反号，实际同号 —— 它们都在阻滞
同向流动，都是阻力。"流出为正"口径下同号才对。

剩下一项没做：**等温壁**（给 `T_wall`）。现在只有绝热，列在"已知不做"。

## ~~T2. `assemble` 接入粘性通量~~ ✅ 已完成

`assemble(..., viscous=ViscousFluxes)`：内部面与边界面都并入，默认 `None` 时逐位不变。

验收结果：

- Euler 算例逐位不变 —— 329 条既有测试未改断言全通过。
- `test_viscous_flux_reaches_interior_and_boundary_faces`：人为通量下核对每个单元的散射
  代数计数（专防"只接内部面"这种隐蔽错误）。
- `test_uniform_flow_with_constant_viscosity_still_has_zero_residual`：均匀流 + 真实
  `viscous_flux`，残差为零。

## ~~T3. `build/` 产出 `ViscousModel`，放开 `model` 枚举~~ ✅ 已完成

`build_viscous_model(case)` 把 `[physics]` + `[freestream]` 转成 `ViscousModel`；
`S* = S/T_∞` 的无量纲化只发生在这里一次。`model = "navier_stokes"` 已放开。

配套校验（都在 `parse` 阶段，各有测试）：

- `navier_stokes` 缺 `[freestream]` → 报错（`S*` 没有替代来源）。
- `navier_stokes` 缺 `reynolds` → 报错。
- Euler 下显式给 `reynolds`/`sutherland` → 报错（配了不生效）。

## ~~T4. 粘性时间步限制~~ ✅ 已完成

`cfl_dt(..., viscous=model)` 取「对流 / 显式扩散」两个限制的较小值。

**踩到一个真问题**：第一版用 `Δx = V^(1/3)` 估特征长度，结果粘性限制**从不生效**
（实测所有 Re 的 `dt` 都等于对流值）—— 因为 `V^(1/3)` 等于假设单元是立方体，1D 网格上
真实 `Δx = V/A`，被高估了约 2.5 倍。改用 `Δx = V / max_f A_f`（立方体上等于边长、1D 上
精确、薄片上等于厚度）后，粘性限制才正常起作用。

验收结果：

- `test_viscous_dt_scales_with_spacing_squared`：n=8→16，`dt` 精确降为 1/4。
- `test_large_reynolds_returns_convective_dt`：Re=1e12 时与对流值**完全相等**。
- `test_viscous_dt_is_smaller_than_convective`：Re=1 时确实更紧。

## 端到端验证（`tests/data/couette_decay.toml`）

两块静止无滑移平板夹住初始均匀流（M≈0.85、Re=200）。t=0.05 后 `u_x` 剖面：

```
0.639  0.956  0.996  1.000  ...(中心保持 1.000)...  0.996  0.956  0.639
```

壁面减速、中心不动、剖面**对称**，影响深度约 3 层（`sqrt(νt) ≈ 0.016`）—— 与
Rayleigh/Stokes 第一类问题的边界层增长量级一致。无粘时这个剖面**完全不会出现**。

这个算例现在**有门禁**：`tests/test_fixture_cases.py::test_couette_decay_fixture_decays_and_shears`
按该文件自己的 `t_end` / `max_steps` 跑完，断言「贴壁均值 < 0.9、中心均值 > 0.99、状态有限」。
在此之前它只是文档里的一句话，任何人都可以把字段改坏而没人发现。

## 已完成补充（原「已知不做」里的等温壁）

`wall_no_slip` 现在支持 `temperature`（可选）：给出即**等温壁**，不给则绝热。
ghost 温度取 `T_ghost = 2 T_wall - T_owner`，使面心温度恰为 `T_wall`；`T_ghost <= 0`
时报错而不是让 `sqrt(T)` 静默给 nan。

端到端验证（`tests/test_viscous_integration.py`）：冷壁（`T_wall = 0.8`）必须让总能量
下降、近壁温度低于中心；同样场景换成绝热壁，总能量守恒到 1e-10。

## 常数粘度通道（为可核对的导热验证）

`[physics].viscosity = "constant"` ⇒ `mu_hat ≡ 1`。有了它，`k` 也是常数，等温壁之间的
线性温度场成为**精确**稳态 —— 实测漂移 `0`（n=8）/ `1.1e-13`（n≥16），假流动 `~1e-17`。
这比收敛阶更有说服力：它不依赖解析解的截断误差，也不被 `k(T)` 的物理非线性掩盖。

用 Sutherland 时同一个场景只能做到 `5.5e-5` 且不随网格收敛 —— 那份偏差是**物理的**
（精确稳态满足 `k(T)·dT/dx = C`，剖面本来就不是直线），不是格式精度问题。

顺带澄清一处易混淆：**`prandtl` 一直是常数**（层流），随温度变的是 `mu_hat`。

## 非正交网格修正（已完成）

面法向梯度按 Ferziger–Perić 分解：``∇φ·n = (φ_R−φ_L)/|d|·(n·d̂) + [∇̄φ − (∇̄φ·d̂)d̂]·n``。
第一项是两点正交贡献，第二项补切向。三条性质都有测试：

- **正交网格上修正项恒为零**，退化为原差商 —— 既有正交算例逐位不变（356 条测试全绿）。
- **线性场在任意歪斜网格上精确**：手搓 `d = (1,0.5,0)`、`n = (0,1,0)`（`cosθ ≈ 0.447`）
  的几何，取 `φ = 2x+3y`，解析值 `∇φ·n = 3`。旧写法给 `3.5/0.5 = 7`（高估 2.33 倍，
  正是 `1/cos²θ`），新写法给 3（到 1e-12）。
- 向量场同样精确（逐分量）。

**仍存的限制**：修正项里的 `∇̄φ` 默认来自 Green–Gauss，而 GG 在歪斜网格上不是严格二阶。
**这不是缺 WLSQ**——`lsq_gradient` 早已实现，非结构算例配 `[numerics].gradient = "lsq"`
即可（经 `ViscousOperator.gradient_method` 传到粘性通量，已有测试）。真正缺的是结构化网格
上的选项：`[numerics].gradient` 在结构化网格被禁用（正交网格上 GG 已足够），所以那边固定
GG。若将来有强歪斜的结构化网格需求，要么放开该键，要么给 GG 加梯度修正。

## 待办：格点型的 Dirichlet 边界节点（`wall_no_slip` 在格点型下未实现）

求解器已切到**格点型**（`case/build.py::build_mesh` 返回对偶网格，`docs/DATA_MODEL.md`
§4.6 / §4.7）。Euler 算例全部正常，但 **`wall_no_slip` 在格点型下没有正确实现**：

- 粘性壁面剪切来自「法向差商」，而格点型的边界节点**就落在壁面上** ——
  `faces.center` 与 `cells.center[owner]` 重合，`viscous.py` 里
  `to_ghost = 2*(x_face - x_owner)` 变成 0，「ghost 按面镜像」的前提不成立。
- 照跑的结果是**壁面摩擦恒为 0**：不报错、不崩、残差照降，只有「贴壁速度不减」这一条
  能抓到它（`test_fixture_cases.py::test_couette_decay_fixture_decays_and_shears`
  就是靠这句断言抓到的，实测贴壁均值 1.0000 vs 期望 < 0.9）。
- 现状：`case/build.py::_reject_no_slip_on_node_centered` **明确拒绝**该组合
  （「不静默降级」），Couette 夹具与对应断言暂时 `skip`。

**要做的**：Dirichlet 边界节点机制 —— 把壁面节点的速度钉成给定值（无滑移即 0，移动壁
即壁速），壁面剪切改由「内部节点 ↔ 壁面节点」之间的**常规两点差商**给出（那条边是
内部对偶面，`Δ` 不为 0）。连带要定：

1. 等温壁 / 绝热壁在节点上如何施加（温度或内能钉值）；
2. 壁面节点是否参与正性修正与 `max_update_fraction`（钉值后不该被缩放）；
3. 隐式路径的 Jacobian：钉住的节点应表现为「该行的对角占优」，否则 LU-SGS 会把
   BC 抹掉；
4. 恢复 `couette_decay.toml` 的夹具与 `test_fixture_cases.py` 的两处 `skip`。

## 待办：MUSCL 路径的边界梯度还没接 ghost

`solver/viscous.py` 的梯度重构已经能拿到 ghost（`cell_gradient(..., ghost=...)`，边界面
面值取 `(owner+ghost)/2`，贴壁单元梯度对线性场精确）。两个 MUSCL 实现仍没有 ghost
可用 —— `_reconstruct` 只收到 mesh/faces，边界语义在 `bc.py`，于是贴壁单元继续走缺省
口径（零梯度），近壁重构偏耗散。推导见
[theory/unstructured_fvm.md](theory/unstructured_fvm.md) §2.1。

**要接通**：`integrate._build_face_states` 里 ghost 已经在手（`make_ghost_states_fn`），
把它传给 `_reconstruct` → `muscl_face_states{,_unstructured}` → `cell_gradient`。

**两个必须先定的点**，否则会踩已经排除过的坑：

1. **限制器不能把 ghost 当邻单元值**。`r_f = (q_d − q_c)/(∇q_c·(x_f − x_c))` 的前提是
   `q_d` 是真实邻单元；代进镜像 ghost（`−q_c`）会让 r 与场的形状脱钩，贴壁整层被压成
   一阶。边界面不参与 `_limited_psi` 的最小化，只有**面值**用 ghost。
2. **边界面的两侧状态不要改成中点**。那是 `assemble` 的黎曼输入，改了会让无滑移壁的
   质量通量不为零（`test_bc.py::test_no_slip_mass_flux_is_zero`）。

**验收判据**：贴壁单元相邻内部面的重构面值对线性场精确；`test_gradient.py` 的
characterization 与 ghost 两条各自仍通过；全量 `pytest -q` 全绿。

## 已知不做（明确排除，避免被当成遗漏）

- **面粘度迭代**：现在取面温度上的 `mu_hat`，严格做法要迭代。空气的 `mu_hat` 变化温和，
  先记在理论条目里。
- **湍流模型**：不在 M2 范围。

## 与其它文档的关系

| 想知道 | 看 |
|--------|-----|
| 为什么这样归一化 | [adr/0003](adr/0003-nondimensional-formulation.md) |
| 粘性通量的公式与局限 | `src/pycfd/solver/viscous.py` 模块文档 |
| `S*` 与 `T_ref` 的推导 | `src/pycfd/solver/viscosity.py` 模块文档 |
| 算例里怎么写 `[physics]` | [CASE_FORMAT.md](CASE_FORMAT.md) §5.1 |
