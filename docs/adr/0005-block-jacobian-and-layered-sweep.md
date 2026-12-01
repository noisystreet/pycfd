# ADR 0005 — 块 Jacobian 走面级装配，LU-SGS 走分层扫描

- **状态**：**部分采纳** —— 块 Jacobian 与分层扫描序**已实现**（`solver/jacobian.py`、
  `solver/linalg/sparse.py`）；LU-SGS 求解器本身与时间推进接入**待做**。
- **影响范围**：新增 `solver/linalg/`、`solver/jacobian.py`；**不影响**任何现有算例的
  数值结果（`integrate()` 未改动，显式路径逐位不变）。
- **相关**：[0004-implicit-residual-seam.md](0004-implicit-residual-seam.md) §7 ·
  [../ARCHITECTURE.md](../ARCHITECTURE.md) §5 D4/§8 · [../DATA_MODEL.md](../DATA_MODEL.md) §8

---

## 1. 背景

ADR 0004 把残差算子抽成了 `SpatialOperator`，并留下两条**未验证**的风险：

1. 「Jacobian 来源未定：倾向矩阵-free（jvp/vjp），但这依赖 `torch.func` 在本项目的
   实测表现，**未验证**」；
2. 「LU-SGS 需要按网格顺序的双扫，与『纯张量算子』的抽象有张力 …… 这是本文最可能
   返工的点」。

本文把这两条都给出了实测结论，并记录由此产生的两个实现选择。

## 2. 实测：`jacrev` 的代价是 O(n²)，不是 O(n)

`docs/DATA_MODEL.md` §8 的草图是

```python
J = torch.func.jacrev(torch.func.vmap(residual_fn))(q)   # (nc,5,5)
```

它对**单个单元**的残差求导，取的是块对角。但若照字面实现成「对整个残差向量求导」
（最直接的写法），产出是 `(5·nc) × (5·nc)` 的**稠密**矩阵。实测
（`agent_space/probe_jacrev.py`，1D 单元链，f64，纯 CPU）：

| 单元数 | 稠密矩阵规模 | 耗时 |
|---|---|---|
| 32 | 160 × 160 | 7.1 ms |
| 128 | 640 × 640 | 35.9 ms |
| 512 | 2560 × 2560 | 895.9 ms |

128→512 单元只放大 4 倍，耗时涨 **25 倍** —— 严格 O(n²)。外推到平板细网格
（399 168 单元）是数十小时算一次 Jacobian，不可用。

同一探针确认了三件正面结论：

- `jacrev` **能**穿过现有 `assemble`（`index_add_` 不阻碍求导）；
- 与中心差分一致到最大相对差 **8.3e-10**；
- 非零元严格线性增长（2350 → 9550 → 38350），稀疏结构恰为面邻接、无远邻耦合。

## 3. 决策

### 3.1 块 Jacobian 按**面**装配，不做整残差求导

利用决策 D5 的面-单元散射架构，拆成面级一阶导数：

$$
J_f^{L} = \frac{\partial (F\cdot n)_f A_f}{\partial q_L},
\qquad
J_f^{R} = \frac{\partial (F\cdot n)_f A_f}{\partial q_R}
$$

每条面两个 5×5 块（`jacrev` + `vmap` 到全部面上，复杂度 O(n_faces)），再由
`index_add_` 散射出块对角与邻块。全程不形成全局矩阵。

**这是「一阶 Jacobian」**：块取自一阶面状态，不含 MUSCL 重构对邻居的依赖。这是隐式
CFD 的标准做法（defect correction —— 隐式算子用一阶近似，残差仍用高阶），代价是
收敛率而非正确性：稳态解由残差决定，不受影响。

### 3.2 LU-SGS 的双扫用**分层**代替逐单元顺序

LU-SGS 的前扫/后扫本质串行：处理单元 `i` 时要用已算出的 `ΔU_j`。而 AGENTS §2.3
禁止逐单元 Python 循环，在 399k 单元上逐单元调度 kernel 同样不可行。

解法是按依赖关系分层（BFS 层号 = 到起点的最短跳数）：

- 同层单元之间无先后约束 ⇒ 一层整体批量处理；
- 层间严格有序 ⇒ 外层循环次数等于**网格直径**（平板细网格约 255），不是单元数。

## 4. 未决：并列面（tie）

BFS 分层下，同一层的两个相邻单元之间的面**既不属于前扫也不属于后扫**（无先后关系）。

- 结构化网格恒为空（层号 = `i+j+k`，严格单调）；
- 一般非结构网格**可能存在**，此时线性求解器会漏掉这部分耦合。

本实现**不静默丢弃**它们：`LayerSchedule.n_ties` / `tie_faces` 显式暴露，由调用方
决定是接受近似（等价于层内 Jacobi）还是改序。

**已实测（`agent_space/probe_ties_plate.py`）**：平板细网格 `project1.cgns`
（399 168 单元、1 174 464 内部面、ICEM 单 zone 六面体）——

| 指标 | 值 |
|---|---|
| 并列面 | **0 / 1 174 464 = 0.00%** |
| 层数 | **289**（层号 0–288） |
| 每层单元数 | min 1 / mean 1381 / max 2376 |
| 内部面度数 | min 3 / mean 5.885 / max 6 |
| 覆盖校验 | `lower + upper + tie` = 1 174 464 ✓ |

⇒ 这张网格的对偶图是**二部图**，分层扫描不漏任何耦合，无需补扫。

**但这不是「非结构网格」的性质**：判据是「无并列面 ⟺ 对偶图二部（无奇环）」。
三角/四面体网格天然含 3 环（`agent_space/probe_ties.py` 的 K3 是 33.3%、K4 是 50.0%），
任何分层方案在那里都必然产生并列面。结构化/张量积网格之所以为 0，是因为层号可写成
`i+j+k` 这类严格单调函数。**换网格必须重量，不能沿用本表的结论。**

**性能待观察**：289 层意味着每扫一次要 289 次批量 kernel，两次扫 ≈ 578 次。
这是分层并行的固有代价，需与显式单步（399k 单元约 42 ms @ `--compile all`）对比后再定
是否值得。若层数主导开销，可考虑把 `n_levels` 压到 `1`（纯块 Jacobi）或按块分组的折中。

**已实测（`agent_space/bench_lusgs.py` / `bench_lusgs_levels.py`）**：平板细网格
399 168 单元、1 174 464 内部面，RTX 4060 Laptop。

| 操作 | f32 | f64 |
|---|---|---|
| 显式残差装配（`assemble` 一次） | **17.0 ms** | **38.8 ms** |
| 块 Jacobian 装配（`jacobian.build`） | 254.9 ms | 546.4 ms |
| LU-SGS 一次双扫 | **82.5 ms**（5.0× 残差） | **91.6 ms**（2.4× 残差） |
| 外推 4 次扫/步 | 330 ms | 366 ms |
| 块显存 | 262 MB | 524 MB |

层数缩放（f32，把层号合并后重量同一双扫）：

| 合并倍数 | 层数 | 并列面 | 双扫 ms | 每层 µs |
|---|---|---|---|---|
| 1 | 289 | 0 | **81.8** | 142 |
| 2 | 145 | 587 232 | 56.7 | 196 |
| 4 | 73 | 880 848 | 46.3 | 317 |
| 8 | 37 | 1 027 656 | 43.5 | 588 |
| 16 | 19 | 1 101 086 | **43.6** | 1147 |

**读数**：

1. 耗时在 ~43.5 ms 处触底 ⇒ 其中约 **38 ms 是 289 层的逐层开销**（≈66 µs/层），
   剩余 **43.5 ms 是算术/访存地板**（2 × 1.17 M 面 × 25 个 float 的 gather + einsum +
   scatter）。
2. **合并层不是好交易**：降到 73 层只省 44%，却制造 88 万条并列面（占内部面 75%），
   Gauss-Seidel 传播几乎退化成 Jacobi。不建议。
3. **盈亏平衡点**：显式 SSP-RK3 一步 = 3 × 17 ms ≈ 51 ms（f32）。4 次扫的隐式步
   330 ms ⇒ **步数必须减少 6.5 倍以上才划算**。再算上每次 Newton 重建 Jacobian
   的 255 ms，若每步都重建则是 585 ms ⇒ 需要 11 倍。
4. 因此**必须配「冻结 Jacobian / 周期重建」**（modified Newton），否则重建成本会吃掉
   隐式的全部收益。

> benchmark 用的是均匀来流状态，Jacobian 不代表边界层解；但耗时由访存与层数主导，
> 与场值近乎无关，量级可信。

## 5. 验收标准

| 项 | 判据 | 状态 |
|---|---|---|
| 块 Jacobian 与残差一致 | `apply(J,Δ)` vs 稠密 `jacrev` 乘积，`rtol=1e-8` | **通过**（`tests/test_jacobian.py`） |
| 块对角与稠密对角块一致 | `rtol=1e-8` | **通过** |
| 分层覆盖全部内部面 | `lower ∪ upper ∪ tie` = 全部内部面 | **通过**（`tests/test_linalg_sparse.py`） |
| 显式路径不受影响 | 全量测试全绿 | **通过**（423 passed，原 416） |

## 6. 与既有约定的关系

- **依赖方向不变**：新模块在 `solver/` 内部，只依赖 `mesh/` 与 `solver/` 自身；
  `tests/test_architecture.py` 的 import 图扫描未触发。
- **张量契约**：`BlockJacobian` 是冻结 dataclass，构造期校验 `(n,5,5)`；不传裸张量。
- **无逐单元循环**：分层的循环次数是网格直径与连通分量数；CSR 构建与分桶全部向量化。
- **精度**：块用 `state.q` 的同 dtype 计算，不引入隐式提升。

## 7. 遗留风险

- ~~**并列面**（§4）：未在真实非结构网格上量过~~ —— **已量**：平板细网格 0/1 174 464。
- ~~**粘性 Jacobian 完全缺失**~~ —— **已补，但只补了对角**。`jacobian.build` 现在接受
  `viscous=`，把粘性刚度以**标量谱半径**加进块对角（Blazek 3rd ed 式 6.19 + 6.51：
  `s_i = max(4/3, γ/Pr)·ν_i·Σ_f A_f²/V_i²`），`left`/`right` 仍是纯无粘的。
  **这不是妥协，是标准做法**：粘性刚度本来就是局部的（只依赖单元自己的面环），
  谱半径近似已足够压住 `I/Δτ`。
  实测（`tests/test_lusgs_analytic.py`，双周期盒剪切波 N=16 / Re=100）：
  `cfl = 5 / 20 / 100 / 500` 全部收敛且给出**相同**的 357 步（显式 rk4 是 799 步）——
  **CFL 饱和**，说明限制收敛的已是物理与算子质量，不是稳定性。
  符号踩过坑：粘性在 `∂R/∂U` 里是**负**贡献，必须 `diag -= s`；写成 `+=` 会把它变成
  反阻尼，表现为大 CFL 立刻发散（实测 `cfl=5` 压力变负）。
  **仍未覆盖**：边界面（壁面摩擦）的粘性刚度尚未进对角。
- ~~**隐式 CFL 天花板只有 ~2**~~ —— **已解，成因与我们原先的判断不同**。平板细网格上
  `cfl=5` 就会在前缘单元 2375 负压中止，我最初归因于「一阶 Jacobian 不含 MUSCL 链式项」。
  读 Blazek §6.2.4 后确认真正的缺口是**两处稳定化**，与 Jacobian 精度无关：
  1. **隐式耗散 `½ω·σ_i·I`**（式 6.58 的 `½ω(r̂c)_i`，`1 < ω < 2`）—— 让大 CFL 下对角
     占优。我们原来完全没有这一项。
  2. **Δτ 不该再计入粘性扩散限制**（§6.2.4 原文：「the viscous eigenvalue should be
     omitted, since the viscous terms are already contained in the implicit operator」）。
     粘性刚度已进块对角，再拿它限 Δτ 是**双重保守**。
  实测（`scheme="euler"`、`jacobian_every=20`、`omega=1.5`）：
  `cfl=10 → 100` 稳定；200 步走到 `t=6.5e-2`，而修之前 `cfl=2` 要 3000 步才到 `6.4e-3`
  —— **每步推进的伪时间差约 30 倍**。文献里稳态常用 CFL 1e4–1e6 靠的就是这个稳定项，
  不是更精的 Jacobian。
  **仍未做**：偏置块 `L`/`U` 上的 `±½ω r̂ I`（式 6.57/6.59）。目前只加了 diag（式 6.58
  的简化形式）。若后续 CFL 还要往上推，那是下一个旋钮。
- **边界面 Jacobian 只覆盖零梯度 ghost**：壁面/入口/出口的 ghost 对 owner 的依赖
  尚未纳入块中。初版把边界面块写成 `J_L` 而漏了 `J_R`，被 matvec 用例抓到；
  真正的 BC 依赖需要按 `BoundaryKind` 分别求导，属下一步。
- **一阶 Jacobian 与高阶残差的不匹配**：收敛率会随网格雷诺数变差，需要用实测的
  收敛史判断是否要引入重构项的链式贡献。

## 8. 文献对照：分层 vs 多色，以及期望值校准

调研（arXiv 检索「LU-SGS」8 条、「lower-upper symmetric Gauss-Seidel」8 条）后，
有三条会影响本方案的事实。**这不是综述，只记录会改变决策的部分。**

### 8.1 GPU 上的双扫主流解法是「多色」，不是「分层」

arXiv:2509.06347（Liu / Ji / Fu / Xu, 2025, *A Geometric Multigrid-Accelerated CGKS
for Fast Convergence in High-Speed Flows on GPUs*）§4 给出了完整算法：

- **Algorithm 1**：贪心着色，相邻单元必须异色；结构化网格 2 色，非结构网格色数更多；
- **Algorithm 2**：前扫 `c = 1 → N_color`，后扫 `c = N_color → 1`，只累加
  `Cl(j) < Cl(i)` / `Cl(j) > Cl(i)` 的邻居。

合法着色下不可能出现「同色相邻」，所以 **`Cl(j) ≠ Cl(i)` 恒成立，并列面恒为 0，
与网格无关**。这比本 ADR §4 的 BFS 分层更彻底。

| | 序步数 | 一次前扫的信息传播距离 |
|---|---|---|
| 本 ADR 的 BFS 分层 | 289（= 网格直径） | **贯穿全网格** |
| 多色（2 色） | 2 | 仅 1–2 跳 |
| 串行 LU-SGS | `n_cells` | 贯穿全网格 |

**取舍是明确的**：多色 LU-SGS 在 2 色时传播不了多远，本质是**平滑器（smoother）**，
不是求解器 —— 论文自己就把它当几何多重网格的粗网格平滑器用，且要求 **4–6 次扫**、
CFL 只需 > 10（太大反而到不了机器零）。

本项目要的是「替代显式时间推进、把 12500 步压下来」，需要传播强度 ⇒ **保留分层**。
且实测这张网格 `n_ties = 0`（§4），分层是**精确**的，不是近似。

### 8.2 期望值校准：LU-SGS 单独可能给不了数量级加速

同组前作 arXiv:2402.02075（2024, 3D hybrid unstructured）原文：

> “the implicit lower-upper symmetric Gauss-Seidel (LU-SGS) method offers **limited
> convergence acceleration**.”

同一篇里 10× 的加速来自**几何多重网格**，LU-SGS 只是零件。2509.06347 的
13–100× 同样是「多色 LU-SGS + 三重 V-cycle 多重网格」的合计效果。

**所以：若本项目 LU-SGS 单独只快 3–5 倍，属文献里的正常结果，不是实现错了。**
换个角度说，多重网格应进路线图，不能指望 LU-SGS 单独解决收敛慢。

### 8.3 Jacobian：精确块恰好是被验证更好的那条

2509.06347 用的是谱半径近似（其式 22，`r_ij ≥ |U·n| + a_s`）以省显存。
但 arXiv:2406.07441（2024, GPU Implicit Kinetic Meshfree）专门对比：

> “the GPU solvers with the **exact** computation of the Jacobian vector products are
> computationally more efficient and **yield better convergence rates** than the
> solvers with approximations.”

本仓 `solver/jacobian.py` 算的是精确 5×5 块（autograd），与该结论一致。

### 8.4 显存代价（必须记账）

块是**存下来**的（不是 matrix-free）。平板细网格 `project1.cgns`：

| 量 | 规模 | f64 | f32 |
|---|---|---|---|
| `left` + `right` | 2 × 1 174 464 × 25 | **470 MB** | 235 MB |
| `diag` | 399 168 × 25 | 80 MB | 40 MB |
| 合计 | | **≈550 MB** | ≈275 MB |

f64 下在 7.6 GB 的 RTX 4060 Laptop 上放得下，但加 GMRES 的 Krylov 基会紧张。
文献全部走 matrix-free（每扫重算 `T(W+ΔW)`），正是为此。
**本实现的接口须留成可切换**（存块 / matrix-free），不要写死。

## 9. 可直接沿用的工程默认值

来自 arXiv:2509.06347 的实测扫描，省一轮试错：

| 参数 | 推荐 | 依据 |
|---|---|---|
| 每时间步扫数 | **4–6** | 扫数过低明显恶化；各算例一致 |
| CFL | **10–20** | > 10 即足够；过大反而使残差停在 1e-6 量级到不了机器零 |
| 边界强间断 | 需额外保护 | 该文靠 DF 因子在间断区退回显式；我们暂无对应机制，属风险 |
