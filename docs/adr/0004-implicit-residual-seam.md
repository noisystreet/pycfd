# ADR 0004 — 为隐式时间推进预留残差算子接缝

- **状态**：**部分采纳** —— 步骤 1–2（抽 `SpatialOperator` + 逐位一致重构）**已完成**；
  步骤 3（隐式 `TimeIntegrator`）待 M3。完成记录见 §6。
- **影响范围**：`solver/time/integrate.py`、`solver/assemble.py` 的调用方式；
  **不影响**任何现有算例的数值结果。
- **相关**：[../ARCHITECTURE.md](../ARCHITECTURE.md) §7/§8 ·
  [../DATA_MODEL.md](../DATA_MODEL.md) §5 · `tests/test_architecture.py`

---

## 1. 背景

### 1.1 当前显式路径的耦合点

`integrate()`（`solver/time/integrate.py:199`）的主循环只有三步：算步长、调
`stepper`、判收敛。真正的组装藏在 `stepper` 里：

```
state, residual = stepper(state, faces, gamma=..., dt=..., face_states=..., viscous=...)
```

`_Stepper` 的签名把**拓扑**（`faces`）、**离散选择**（`face_states` / `viscous`）与
**时间推进**（`dt`）一起收下，而 `rk4_step` 内部会调 4 次 `assemble`。也就是说
「组装残差」今天已经是内嵌能力，但**没有以可复用的形式暴露**。

三处硬编码把显式假设写死了：

| 位置 | 内容 | 隐式的冲突 |
|---|---|---|
| `integrate.py:223` | `_resolve_stepper` 按名字查表 | 隐式不是「一种 RK」 |
| `integrate.py:243` | `cfl_dt(...)` 无条件算步长 | 隐式不受 CFL 限制，步长由精度定 |
| `IntegrateOptions:43` | `cfl` / `scheme` / `residual_tol` | 隐式要伪时间容差、线性求解参数 |

### 1.2 M3 需要什么

按 `ARCHITECTURE.md §8`，M3 包含 autograd Jacobian、LU-SGS、GMRES + 预条件、dual-time。
对残差算子的要求是**可重复调用**：

- 牛顿迭代每步要算一次 $R(U^k)$；
- 矩阵-free GMRES 每个 Krylov 步要算一次 $J\cdot v$（可经 jvp/vjp 得到，不必显式
  组装 Jacobian）；
- dual-time 的内层迭代要在**同一个物理时刻**多次组装。

这三条都要求「给定状态，返回残差」是一个**独立、幂等、可反复调用**的操作。

## 2. 问题

不抽接缝的后果不是「代码难看」，而是**两套流程会漂移**：

若 M3 直接新增 `integrate_implicit()`，它必须自己重写残差收敛判据、`on_step` 回调、
`remaining` 收尾、`IntegrationReport` 组装。这些逻辑现在只有一份（`integrate.py:236–291`），
复制一份之后，任何一处修正（例如 §7 的「浮点累加要用 `remaining` 收尾」）都要改两遍，
漏改的那一份会以「隐式算例偶发不收敛」的形式出现。

## 3. 方案对比

| | A. 全协议抽象 | B. 平行函数 | **C. 只抽残差算子** |
|---|---|---|---|
| 显式路径改动 | 大（`_Stepper` 全废） | 无 | **小（内部改用算子）** |
| 隐式接入成本 | 低 | 中（复制主循环） | 中（另写 `TimeIntegrator`） |
| 现在设计出错的风险 | 高（M3 需求未落地） | 低 | **低** |
| 流程漂移风险 | 低 | **高** | 低 |
| 可独立验证 | 难 | 难 | **易（显式结果必须逐位不变）** |

**A 的问题**是预测过度：`TimeIntegrator` 的接口形状取决于 GMRES 与 dual-time 的具体
组织方式，现在定下来大概率要返工。**B 的问题**是 §2 说的漂移。

## 4. 决策

**只抽 `SpatialOperator`（残差算子），不抽 `TimeIntegrator`。**

理由：残差算子是显式与隐式**都必须有**的（显式每步算一次，隐式每牛顿步算一次），
它的接口是**确定的**；而时间推进的组织方式在 M3 落地前是**不确定的**，不该提前固化。

`integrate()` 的主循环、收敛判据、`on_step`、`IntegrationReport` **保持唯一一份**，
只是把「怎么算残差」换成调用算子。

## 5. 接口草图

```python
class SpatialOperator(Protocol):
    """给定状态，算出 ``dU/dt``。显式与隐式共用。"""

    def residual(self, state: Conserved) -> Residual:
        """组装一次残差。**必须是幂等的** —— 隐式的牛顿每步都会重复调。"""


class ExplicitOperator:
    """现有 ``assemble`` + ``FaceStates`` + ``ViscousOperator`` 的包装。

    构造即完成 ``_build_face_states`` / ``_build_viscous_operator``（现
    ``integrate.py:225–226``）的一次性准备工作。
    """

    def residual(self, state: Conserved) -> Residual:
        return assemble(state, self.faces, gamma=self.gamma, face_states=self.face_states,
                        viscous=self.viscous)
```

> **实施时的修正**：本 ADR 初稿在协议里画了 `apply_jacobian`（矩阵-free 的 `J·v`）。
> 落地时**没有加**：显式实现只能 `raise NotImplementedError`，加一个永远不可用的方法
> 换来的是 lint 与覆盖率噪音。`Protocol` 是结构性的，M3 需要时给协议补一个方法
> **不会破坏已有实现** —— 这正是当初选「只抽残差算子」而不选「全协议抽象」的同一个理由：
> 不为未落地需求预付接口成本。

对 `integrate()` 的改动只有一处：

```diff
-        state, residual = stepper(
-            state, faces, gamma=..., dt=dt, face_states=face_states, viscous=viscous
-        )
+        state, residual = stepper(state, operator, dt=dt)   # stepper 内部调 operator.residual
```

`rk4_step` / `ssp_rk3_step` 从「接收 faces + face_states + viscous」改为「接收算子」，
**内部组装次数与顺序不变** —— 这是可以逐位核对的不变量（§6 步骤 2）。

## 6. 触发条件与迁移步骤

**现在不做**。理由：M3 尚未开工，而 `ARCHITECTURE.md §8` 明确「M0 严格不写数值算法」
—— 提前重构一条已验证正确的热路径，收益是假想的，风险是真实的。

触发条件（任一满足即执行）：

1. M3 的隐式算例进入实现阶段；
2. 需要 `torch.compile` 而 `_Stepper` 的闭包捕获阻碍了图捕获（M4 可能先触发）。

迁移分三步，每步独立可验证：

| 步 | 内容 | 验收 | 状态 |
|---|---|---|---|
| 1 | 新增 `SpatialOperator` 协议 + `ExplicitOperator` | 纯新增，`just check` 不变 | **已完成** |
| 2 | RK 函数改吃算子，`integrate` 相应调整 | 末态**逐位一致**（f64，`atol=0`） | **已完成** |
| 3 | 隐式 `TimeIntegrator` 消费同一协议 | 新增隐式算例；jacrev vs 解析 Jacobian 自校验 | 待 M3 |

**步骤 2 的实测结果**（三个算例，88 步，f64）：

| 算例 | 路径 | `bitwise` | `max\|Δ\|` |
|---|---|---|---|
| `euler_rk4` | RK4 + 一阶 | `True` | `0.000e+00` |
| `euler_muscl` | SSP-RK3 + MUSCL/van_leer | `True` | `0.000e+00` |
| `ns_muscl` | NS + SSP-RK3 + MUSCL/minmod | `True` | `0.000e+00` |

三条不变量已固化为 `tests/test_operator.py`：算子与直接 `assemble` 逐位一致、算子无
跨调用状态（换状态必须换残差）、`face_states` 未被静默丢弃。

第 2 步的验收标准是本文最关键的一条：**行为不变的证据必须是逐位相等，不是「看起来一样」**。
`tests/test_convergence_us1d.py` 的阶数表与 `test_sod_e2e.py` 正好提供这个基线。

## 7. 风险与未决问题

- **Jacobian 来源未定**：倾向矩阵-free（jvp/vjp）而非显式组装 —— 有限体积装配的
  Jacobian 稀疏带宽随重构阶数增长，显式组装在 3D 非结构上代价过高。但这依赖
  `torch.func` 在本项目的实测表现，**未验证**。
- **预条件与算子接口**：LU-SGS 需要按网格顺序的双扫，与「纯张量算子」的抽象有张力。
  可能需要算子额外暴露**单元邻接**，届时协议要扩。这是本文最可能返工的点。
- **`apply_jacobian` 已决定推迟**（实施时修正 §5）：它在显式路径上只能是
  `raise NotImplementedError`。`Protocol` 是结构性的，M3 补方法不破坏已有实现。
- **双时间推进的步长语义**：物理步长（精度）与伪时间步长（稳定性）是两套 CFL，
  `IntegrateOptions.cfl` 单一字段届时必须拆。本文未决议。
- **`_Stepper` 类型别名**：改动会牵动 `solver/time/__init__.py` 的导出，属机械性变更。

## 8. 与既有约定的关系

- **依赖方向不变**：`SpatialOperator` 在 `solver/` 内部，`assemble` 仍只依赖 `mesh` /
  `core`（AGENTS §2.1）。
- **张量契约不变**：`residual()` 返回既有的 `Residual` 容器，不新增裸张量跨模块传递
  （AGENTS §2.2）。
- **不改变精度策略**：仍默认 `float64`，`apply_jacobian` 在 f32 下的可用性由 M4 单独验。
- **本文档不承诺任何数值结论** —— §5 的代码是草图，不是可执行实现。
