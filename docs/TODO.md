# 待办：粘性链路的剩余接线

> 本文只列**可执行的下一步**与**验收判据**。模块状态以
> [ARCHITECTURE.md](ARCHITECTURE.md) §7 为唯一准绳，本文不复制状态表、不写"以后优化"这类
> 无法核对的事项。完成一项就删一项，删掉的记进 [CHANGELOG](../CHANGELOG.md)。

## 现在站在哪里

粘性（`navier_stokes`）的三块**零件**已落地并且**互不连接**：

| 零件 | 位置 | 状态 |
|------|------|------|
| 无量纲 Sutherland `mu_hat(T_hat)` | `solver/viscosity.py` | 完成，16 条测试 |
| `[physics].reynolds` / `sutherland` 字段 | `case/schema.py`、`case/parse.py` | 完成，Euler 下给出即报错 |
| 面粘性通量 `viscous_flux` | `solver/viscous.py` | 完成，9 条测试（Couette/Fourier 解析对照 + 壁面摩擦） |
| `wall_no_slip` 壁面 + 边界面 ghost 差商 | `solver/bc.py`、`viscous.py` | 完成，4 条 ghost 测试 |

**但 `model = "navier_stokes"` 仍被 `_require_implemented` 拒绝**，因为下面三项没做。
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

## T2. `assemble` 接入粘性通量

**改哪里。** `assemble` 已经占 4 个参数，再加一个不会撞复杂度门禁：加
`viscous: ViscousFluxes | None = None`，其中 `ViscousFluxes` 是**预计算**的
`(n_faces, 5)` 通量（因为算它需要 `cells`，而 `assemble` 只收 `faces`）。内部面
`flux += viscous.flux[:n_interior]`；边界面按 T1 的 ghost 语义处理。

**验收。**
- **Euler 算例逐位不变**：现有全部测试（323 条）不改断言即可通过，`sod` 的 e2e 数值与
  当前 HEAD 完全一致（用 `math.isclose(rel_tol=0)` 或直接比对输出文件）。
- 均匀流 + 常粘性：残差仍为零（粘性只响应梯度）。
- 粘性算例的残差随 `Re` 增大单调趋于 Euler 残差。

## T3. `build/` 把配置转成 `ViscousModel`，放开 `model` 枚举

**改哪里。** `case/build.py` 目前不产出 `ViscousModel`。需要：
`Sutherland.from_dimensions(physics.sutherland, freestream.temperature)` 提供 `S*`，
`reynolds` / `prandtl` / `gamma` 直接搬。**注意 `T_ref` 只能取 `T_∞`**，所以 NS 算例
必须给 `[freestream]` —— 缺了要在 `parse` 阶段报错，而不是在 build 里 KeyError。

**验收。**
- `parse`：`navier_stokes` 缺 `[freestream]` → 明确报错（"NS 需要 T_∞ 来定 S*"）。
- `parse`：`navier_stokes` 缺 `reynolds` → 明确报错。
- 放开 `_IMPLEMENTED["physics.model"]` 后，上面两条校验仍各有一条测试。
- `just ci` 全绿；新增一个 `cases/` 下的 NS 算例（如平板 Couette）能跑完。

## T4. 粘性时间步限制（**与 T2/T3 必须同一批落地**）

**为什么。** `cfl_dt` 只按对流波速限制。粘性算例在细网格上 `Δt_visc ∝ Δx²/ν` 会比
对流 `Δt` 小一到几个量级，只算对流的步长会**直接发散**，而现象是"跑了 3 步就 nan"，
很难定位。

**改哪里。** `solver/time.py` 的 `cfl_dt` 加粘性项：
`dt = min(dt_conv, C_visc·Δx²·Re/(2·mu_hat))`。`C_visc` 是显式扩散的安全系数，
取 0.5 并在文档说明来源。

**验收。**
- 单测：纯导热（`u = 0`、温度梯度）在固定网格上稳定，且 `dt` 随 `Δx²` 缩放（加密一倍，
  `dt` 降为 1/4）。
- 单测：`Re → ∞` 时 `dt` 回到对流的 `cfl_dt`（不因加入粘性项而变慢）。

## 已知不做（明确排除，避免被当成遗漏）

- **非正交网格的非正交修正**：`viscous_flux` 只做插值 + 法向差商，歪斜网格上有误差。
  做它需要面法向与中心连线不共线时的显式修正项，属独立议题，`docs/theory/viscous_flux.md`
  落地时一并讨论。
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
