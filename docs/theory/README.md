# pycfd 数值理论手册

> 状态：**骨架**。正文随各里程碑引入对应格式时逐篇补写，不提前写空章节。
> 相关：[DATA_MODEL.md](../DATA_MODEL.md)（张量契约）· [CASE_FORMAT.md](../CASE_FORMAT.md)（参数含义）

---

## 1. 符号表

本仓库所有文档、代码变量名与注释统一使用下表符号。新增符号必须先登记。

| 符号 | 代码标识 | 含义 | 单位 |
|------|----------|------|------|
| $\mathbf U$ | `Conserved.q` | 守恒量向量 `[rho, rho*u, rho*v, rho*w, E]` | 见 DATA_MODEL §5.1 |
| $\rho$ | `q[:,0]` | 密度 | kg/m³ |
| $\mathbf V$ | `prim.vel` | 速度矢量 | m/s |
| $p$ | `prim.p` | 静压 | Pa |
| $T$ | `prim.T` | 温度 | K |
| $E$ | `q[:,4]` | 单位体积总能量 | J/m³ |
| $e$ | — | 单位质量内能 | J/kg |
| $\gamma$ | `physics.gamma` | 比热比 | — |
| $R$ | `physics.gas_constant` | 气体常数 | J/(kg·K) |
| $a$ | — | 声速 | m/s |
| $\mathbf F$ | — | 通量矢量 | — |
| $\hat{\mathbf F}$ | `flux_f` | 数值通量（面法向投影 × 面积） | — |
| $\mathbf n$ | `Faces.normal` | 单位外法向 / owner→neighbor 法向 | — |
| $A_f$ | `Faces.area` | 面积 | m² |
| $V_i$ | `Cells.volume` | 单元体积 | m³ |
| $\Delta t$ | `SolverState.dt` | 时间步长 | s |
| $\mathrm{CFL}$ | `time.cfl` | Courant 数 | — |
| $\mathbf R$ | `Residual.dudt` | 残差 $d\mathbf U/dt$ | 见 DATA_MODEL §5.3 |
| $\lambda$ | — | 谱半径 / 最大特征速度 | — |
| $\phi$ | — | 限制器函数 | — |
| $\nabla \mathbf U$ | `cell_gradient` 返回值 | 单元梯度（Green–Gauss） | $\mathbf U$ 的单位 / m |
| $r_f,\ \psi_i$ | — | 面比值（邻差/外推增量）、单元限幅因子 | — |
| $h$ | — | 网格尺度 | m |

**索引约定**：$i$ 循环单元，$f$ 循环面；`owner(f)` 与 `neighbor(f)` 分别为面 $f$ 的左右单元。

## 2. 方程形式与约定

### 2.1 守恒形式

积分形式（有限体积的出发点）：

$$
\frac{d}{dt}\int_{V_i} \mathbf U \, dV + \oint_{\partial V_i} \mathbf F(\mathbf U)\cdot\mathbf n \, dS = 0
$$

离散形式（本仓库实际实现的）：

$$
\frac{d\mathbf U_i}{dt} = -\frac{1}{V_i}\sum_{f \in \text{faces}(i)} \hat{\mathbf F}_f
$$

**符号约定务必与 [DATA_MODEL.md](../DATA_MODEL.md) §6 一致**：`owner` 得 $+\hat{\mathbf F}$、`neighbor` 得 $-\hat{\mathbf F}$，最后整体取负、除体积。

### 2.2 理想气体状态方程

$$
p = (\gamma - 1)\left(E - \tfrac{1}{2}\rho |\mathbf V|^2\right), \qquad
T = \frac{p}{\rho R}, \qquad
a = \sqrt{\gamma R T}
$$

### 2.3 时间离散

- **显式**：前向 Euler（一阶）、经典 RK4（四阶，但受 CFL 约束更强）。
- **隐式**（M3）：后向 Euler / BDF2 的 dual-time 形式，内层伪时间迭代用 LU-SGS 或 GMRES。

### 2.4 无量纲化

求解器内部**一律无量纲**，有量纲只出现在 `case/` 输入与 `postprocess/` 输出两个边界。
参考量由 `[freestream]` 自动推出（`U_ref = a_inf`、`p_ref = gamma * p_inf`、`R* = 1/gamma`），
约定与 `asimu` 一致；详见 [DATA_MODEL.md](../DATA_MODEL.md) §2 与
[ADR 0003](../adr/0003-nondimensional-formulation.md)。

## 3. 理论条目索引

每篇在引入对应实现时补写，正文须包含：离散推导、稳定性条件、误差阶、验证方式。

| 条目 | 计划内容 | 撰写时机 | 状态 |
|------|----------|----------|------|
| `fvm_basics.md` | 有限体积基础、面-单元关系、守恒性来源 | M0 | 待写 |
| `diffusion.md` | 标量扩散的离散、边界处理、二阶精度条件 | M0–M1 | 待写 |
| `inviscid_flux.md` | Euler 通量、Roe / HLLC / Van Leer 的构造与优劣 | M1 | Van Leer 1982 已写；Roe/HLLC、Hänel 待补 |
| `reconstruction.md` | MUSCL、限制器（minmod / van Leer / van Albada）、TVD 条件 | M1 | 待写 |
| `boundary_conditions.md` | 壁面 / 远场 / 入口出口 / 对称 / 周期的 ghost 构造 | M1 | 待写 |
| `time_integration.md` | Euler / RK4 稳定性域、CFL 与 dt 估计（谱半径） | M1 | 待写 |
| `unstructured_fvm.md` | 非结构面几何、梯度重构（LSQ / Green-Gauss） | M2 | Green–Gauss + 限幅已写；LSQ 未做 |
| `dual_time.md` | dual-time 推导、BDF1/BDF2、存储项符号与量纲 | M3 | 待写 |
| `lu_sgs.md` | LU-SGS 双扫推导、对角正性处理、与伪时间步的关系 | M3 | 待写 |
| `gmres.md` | GMRES 算法、重启策略、预条件（ILU0 / LU-SGS sweep） | M3 | 待写 |
| `jacobian_autograd.md` | 用 `torch.func.jacrev` 求块 Jacobian 的方法与限度 | M3 | 待写 |

## 4. 验证标准

| 算例 | 用途 | 判据 |
|------|------|------|
| 一维标量扩散（正弦初值） | 二阶精度验证 | 观测阶数 2.0 ± 0.2 |
| Sod 激波管 | Riemann 求解器正确性 | 激波/接触/膨胀波位置与文献值一致，L1 误差随网格收敛 |
| 等熵涡（Isentropic Vortex） | 二维格式精度与耗散 | 观测阶数达设计阶 |
| 封闭域自由衰减 | 守恒性 | 质量/动量/能量相对漂移 < 1e-12（f64） |

判据的实现见 [TESTING.md](../TESTING.md) §3–4。**不接受「曲线看起来像」**作为验证证据。

## 5. 写作要求

1. 每个公式必须给出**符号定义与单位**，不得只写公式。
2. 离散推导必须能对应到代码中的一个函数名（写进条目末尾的「实现位置」小节）。
3. 稳定性条件与误差阶必须写明**适用前提**（如「一维均匀网格」），不泛化。
4. 引用外部文献时给出标题与出处，不写「众所周知」。
