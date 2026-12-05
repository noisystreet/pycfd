# 无粘数值通量

> 状态：**部分写完**。本条目当前只覆盖 **Van Leer (1982) 通量向量分裂**（`flux = "van_leer"`，
> 已实现）；Roe、HLLC 与 Hänel 变体**待补**，补写前不写空章节。
> 相关：[../CASE_FORMAT.md](../CASE_FORMAT.md) §9（参数含义）·
> [../DATA_MODEL.md](../DATA_MODEL.md) §6（通量符号约定）·
> [unstructured_fvm.md](unstructured_fvm.md)（非结构面几何与梯度）

---

## 1. 符号与约定

沿用 [README.md](README.md) §1 的符号表，另有：

| 符号 | 含义 | 单位 |
|------|------|------|
| $\hat{\mathbf F}_f$ | 面 $f$ 的数值通量（法向投影 × 面积） | 与 `q` 一致 |
| $\mathbf F_c$ | 对流物理通量 $\mathbf F\cdot\mathbf n$ | — |
| $V$ | 面法向**逆变速度** $\mathbf V\cdot\mathbf n$（本仓称 `un`） | m/s |
| $c$ | 声速 | m/s |
| $M$ | 该侧法向马赫数 $V/c$ | — |
| $M_n$ | **面**对流马赫数（式 4.62） | — |

`owner` 得 $+\hat{\mathbf F}$、`neighbor` 得 $-\hat{\mathbf F}$（DATA_MODEL §6）。

## 2. Van Leer (1982) 通量向量分裂

### 2.1 分裂形式

把对流通量按法向马赫数分裂为两支（Blazek 3rd ed. 式 4.60）：

$$\mathbf F_c = \mathbf F_c^{+} + \mathbf F_c^{-}$$

两个**分裂马赫数**（式 4.63 / 4.64）：

$$
M^{+} = \begin{cases}
M & M \ge +1\\
\tfrac14 (M+1)^2 & |M| < 1\\
0 & M \le -1
\end{cases}
\qquad
M^{-} = \begin{cases}
0 & M \ge +1\\
-\tfrac14 (M-1)^2 & |M| < 1\\
M & M \le -1
\end{cases}
$$

**面**对流马赫数取两者之和（式 4.62）：

$$M_n = M^{+}_L + M^{-}_R$$

### 2.2 分支选择只看 $M_n$

$$
\mathbf F_c =
\begin{cases}
\mathbf F_c(\mathbf U_L) & M_n \ge +1\\
\mathbf F_c^{+}(\mathbf U_L) + \mathbf F_c^{-}(\mathbf U_R) & |M_n| < 1\\
\mathbf F_c(\mathbf U_R) & M_n \le -1
\end{cases}
$$

**这一条是最容易写错的地方**，也是本仓实现第一版的真实缺陷：当时用「各侧自己的 $M$」
判超声速。当 $M_L \ge 1$ 而 $M_R < 1$（激波处最典型）时，$M^{-}(M_R)$ 仍走亚声速分支、
不为零，于是 $\mathbf F_c^{-}(\mathbf U_R)$ 被加了进来 —— **混入下风贡献，迎风性被破坏**。

数值上差多少：取 $M_L = 2.54$、$M_R = 0.17$，误用各侧 $M$ 得到的通量是
$\mathbf F_c(\mathbf U_L)$ 的 **99.3%**（不是 100%）。单看数值"差不多"，但那是**下风
信息流进了激波面**，性质是错的。`tests/test_flux_van_leer.py::test_supersonic_face_takes_upwind_flux_only`
钉住这一条。

### 2.2b 亚声速分支要**逐侧**判 $|M| < 1$

$|M_n| < 1$ **推不出**单侧 $|M| < 1$。取 $M_L = 0.9$、$M_R = 1.5$：

$$M_n = \tfrac14 (1.9)^2 + 0 = 0.9025 < 1$$

按式 (4.62) 走亚声速分支，但式 (4.64) 对该侧的定义是 $M_R \ge +1 \Rightarrow M_R^{-} \equiv 0$。
若两侧一律套 (4.67) 的闭式，下风侧会得到 $-\tfrac14 \rho_R c_R (M_R-1)^2$
—— 凭空多出一份下风贡献。

正确做法：**每一侧先按 (4.63)/(4.64) 分段**（$M \ge 1$ 给 $\mathbf F_c(\mathbf U)$、
$M \le -1$ 给 0），只有 $|M| < 1$ 的那一侧才用 (4.66)/(4.67) 闭式；面判据 $M_n$ 只负责
「整条通量取上风物理通量」的分支。这不是新公式 —— $f^{\pm}_{mass} = \rho c M^{\pm}$ 是通式，
(4.67) 只是它在 $|M| < 1$ 的展开。

实测（Sod、400 单元、MUSCL + minmod、$t = 0.2$）：两侧一律套闭式时，稀疏波尾端声速点
（$x \approx 0.5012$、$M = 1.019$）出现**单单元跳变** $|\Delta\rho| = 0.091$（$\rho$ 从
0.3955 跳到 0.4868，精确值 0.4263）；改为逐侧分段后该点跳变消失，全场最大跳变回到激波处
（$|\Delta\rho| = 0.049$，与 HLLC 的 0.051、Roe 的 0.051 同量级）。
实现见 `solver/flux/van_leer.py::_split_flux`，测试见
`tests/test_flux_van_leer.py::test_subsonic_face_with_supersonic_neighbour_drops_downwind_side`。

### 2.3 亚声速分支的分量形式

（式 4.66 / 4.67，**该侧** $|M| < 1$ 时；逐侧分段见 §2.2b）

$$
f^{\pm}_{mass} = \pm \tfrac14 \rho c (M \pm 1)^2
$$

$$
\mathbf f^{\pm}_{mom} = f^{\pm}_{mass}\left[\mathbf v + \mathbf n\,\frac{-V \pm 2c}{\gamma}\right]
$$

$$
f^{\pm}_{energy} = f^{\pm}_{mass}\left[\frac{\big((\gamma-1)V \pm 2c\big)^2}{2(\gamma^2-1)}
+ \frac{|\mathbf v|^2 - V^2}{2}\right]
$$

注意动量式里的系数：本仓代码用 $\dfrac{(\gamma-1)V \pm 2c}{\gamma} - V$ 表示
$\dfrac{-V \pm 2c}{\gamma}$，两者恒等（差一次代数变形），写成前者是为了让
"替换法向分量"的意图在代码里可见。

### 2.4 可验证的性质

| 性质 | 表述 | 怎么钉 |
|------|------|--------|
| **一致性** | $f^{+}(\mathbf U) + f^{-}(\mathbf U) = \mathbf F_c(\mathbf U)$ | 随机亚声速状态逐面比 `physical_flux` |
| **均匀流无耗散** | 两侧同状态 ⇒ 通量 = 物理通量 | 直接比 |
| **迎风性** | $M_n \ge 1$ ⇒ 通量 = $\mathbf F_c(\mathbf U_L)$，下风状态不参与 | 换两个不同的 $\mathbf U_R$，通量不变 |
| **单侧超声速** | $M_R \ge 1$ ⇒ $M_R^{-} \equiv 0$ | 两个 $M_R > 1$、密度差 2 倍的 $\mathbf U_R$ ⇒ 通量不变 |
| **面积口径** | $\hat{\mathbf F} \propto A_f$ | 缩放面积比 |

$(\gamma^2-1)$ 里的两个 $\gamma$ 不能约成一个：$2(\gamma-1)$ 是错的，会在
$M \to 0$ 时把能量通量放大 $\gamma+1$ 倍。

## 3. 耗散与适用边界

FVS 的耗散是**内建**的（来自分裂本身），**不需要熵修正** —— 这是它相对 Roe 的一个
工程优点（Roe 在 $|\lambda|\to 0$ 处需 Harten 修正才能避免违反熵条件的膨胀激波）。

代价同样明确。Blazek 3rd ed. §4.3 原文：

> "The flux-vector splitting scheme of Van Leer performs very well in the case of the Euler
> equations. But several investigations … carried out with the Navier-Stokes equations revealed
> that **splitting errors in the momentum and the energy equations smear the boundary layers**
> and also lead to **inaccurate stagnation and wall temperatures**."

即：**Euler 尚可，NS 边界层不宜**。本仓的定位也据此 —— 它作为「更强耗散」的对照档，
而不是推荐格式。

## 4. 本仓实测

| 算例 | 通量 | 结果 |
|------|------|------|
| `dual_ellipsoid`（Ma=10.16、272 232 单元、cuda+f32、一阶、隐式 LU-SGS） | Roe | 第 **46** 步出现 `p<0` |
| 同上 | **Van Leer** | 第 **31** 步出现 `p<0`（**更早**） |
| 同上（对照） | HLLC | 第 53 步（HANDOFF 记录） |
| `sod`（400 单元、MUSCL） | Van Leer | Δρ `0.091`（声速点）→ `0.049`（激波），ρ L1 `0.00300`→`0.00288` |

结论：**耗散更大不等于更稳**。该算例的问题在残差方向（见 [ADR 0006](../adr/0006-positivity-at-high-mach.md)），
不在耗散量 —— 修正面马赫数判据（§2.2）后重测，崩溃步数与崩点**均未改变**（仍 31 步 / 单元 269662）。

## 5. 稳定性条件

显式推进的步长界按 CFL 与面谱半径给出（$>\mathrm{CFL}\cdot V_i/\sum(|V|+c)_f A_f$，
见 [time_integration.md](time_integration.md)，待写）。FVS 不引入额外的稳定性约束，
也不要求熵修正参数。

**适用前提**：上述「无额外约束」只在理想气体、无源项、$|M_n|$ 判据按 §2.2 实现时成立。

## 6. 验证方式与现状

- 单元测试：`tests/test_flux_van_leer.py`（8 条，含 §2.4 的四条性质与有限性）。
- **未做**：Sod 激波管的 L1 收敛阶（`inviscid_flux.md` 的其余格式补齐后一并做，
  判据见 [README.md](README.md) §4）。因此本条目**不声称**任何收敛阶。

## 7. 实现位置

| 内容 | 位置 |
|------|------|
| 分裂马赫数 $M^{\pm}$（式 4.63/4.64） | `solver/flux/van_leer.py::_split_mach` |
| 亚声速分支（式 4.66/4.67） | `solver/flux/van_leer.py::_subsonic_split` |
| 面马赫数与分支选择（式 4.62/4.68） | `solver/flux/van_leer.py::van_leer_flux` |
| 该侧派生量（$\rho$、$\mathbf v$、$V$、$c$） | `solver/flux/_core.py::side_state` |
| 物理通量 $\mathbf F\cdot\mathbf n$ | `solver/flux/_core.py::physical_flux` |
| 注册与选择 | `solver/flux/__init__.py`（`FLUX_SCHEMES`）、`case/parse.py`（`_IMPLEMENTED`） |

外部文献：B. van Leer, *Flux-vector splitting for the Euler equations*, Proc. 8th Int. Conf.
on Numerical Methods in Fluid Dynamics (1982)；J. Blazek, *Computational Fluid Dynamics:
Principles and Applications*, 3rd ed., §4.3 式 (4.60)–(4.68)。
