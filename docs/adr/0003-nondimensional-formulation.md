# ADR 0003 — 求解器内部使用无量纲量

- **状态**：已接受（v2；参考量约定对齐 `../asimu`，见 §5）
- **影响范围**：全部求解器代码、`case/` 输入解析、`postprocess/` 输出、算例 TOML、验证判据
- **相关**：[../DATA_MODEL.md](../DATA_MODEL.md) §2 · [../theory/README.md](../theory/README.md) §2.4 ·
  [../CASE_FORMAT.md](../CASE_FORMAT.md) §5

---

## 1. 背景

本仓库此前在 [DATA_MODEL.md](../DATA_MODEL.md) §2 规定「内部统一**有量纲 SI**，无量纲化
在 M1–M4 **不启用**」。本次推翻该条，理由如下。

### 1.1 既有契约与算例示例互相矛盾

[CASE_FORMAT.md](../CASE_FORMAT.md) §12.1 的 `sod.toml` 写的是 `rho=1.0 / p=1.0 /
t_end=0.2`、`rho=0.125 / p=0.1`。这些是 **Sod 激波管的标准无量纲初值**。若按 SI 解释，
它就成了「1 Pa 压力的激波管」，不对应任何标准算例、也无法与文献对比。契约声称 SI，
示例却事实上是无量纲的。

### 1.2 通用性：数值参数不应随物理尺度漂移

同一求解器要跑实验室尺度（$L\sim10^{-2}$ m）与工程尺度（$L\sim10^{1}$ m）。有量纲时
`cfl` 的等效取值、收敛容差、正性修正阈值都要随尺度重调，算例之间无法比较「数值格式
好不好」。无量纲化把数值参数与物理尺度解耦。

### 1.3 与 `../asimu` 保持一致

同组织的 `asimu` 已在生产使用一套无量纲约定（`src/physics/reference.rs`、
`src/io/nondimensional.rs`）。两个项目共享数值经验，参考量取法若不同，同一算例在两边
会得到不可比的 `cfl`/残差量级，经验无法互相验证。因此本决策**采用 asimu 的约定**。

## 2. 决策

**求解器内部一律使用无量纲量；有量纲只出现在输入、输出两个边界。**

### 2.1 参考量由来流自动推出

算例**不显式声明**参考量，由 `[freestream]` 的 `mach` / `pressure` / `temperature`
配合 EOS 推出：

| 量 | 定义 | 取值来源 |
|----|------|----------|
| $L_{\text{ref}}$ | 恒为 $1$ | 常量，不由算例给 |
| $U_{\text{ref}}$ | $a_\infty=\sqrt{\gamma R T_\infty}$ | 来流声速 |
| $T_{\text{ref}}$ | $T_\infty$ | 来流温度 |
| $\rho_{\text{ref}}$ | $\rho_\infty=p_\infty/(RT_\infty)$ | 来流密度 |
| $p_{\text{ref}}$ | $\rho_{\text{ref}}U_{\text{ref}}^2=\gamma p_\infty$ | 导出 |
| $t_{\text{ref}}$ | $L_{\text{ref}}/U_{\text{ref}}$ | 导出 |

由此无量纲来流为 $\hat\rho_\infty=1$、$\hat T_\infty=1$、$\hat p_\infty=1/\gamma$。

**为什么用声速作速度参考**：它是来流唯一有量纲的速度尺度，不需要用户额外给参数；
且 $p_{\text{ref}}=\gamma p_\infty$ 让压力的无量纲化直接落在 $1/\gamma$ 上，
与 asimu 的算例参数、`cfl` 经验完全一致。

> 补充说明：上一版 ADR 曾以「会引入 $\gamma$ 因子、导致 EOS 分叉」为由否决声速参考。
> 该论断**是错的**：$p_{\text{ref}}=\rho_{\text{ref}}U_{\text{ref}}^2$ 时状态方程
> $\hat p=(\gamma-1)\big(\hat E-\tfrac12\hat\rho|\hat{\mathbf u}|^2\big)$ 两边同除
> $p_{\text{ref}}$ 恒成立，$\gamma$ 只出现在来流**数值** $\hat p_\infty=1/\gamma$ 上，
> 不影响公式**结构**。

### 2.2 无量纲气体常数

取

$$\hat R=\frac{R\,T_{\text{ref}}}{U_{\text{ref}}^2}=\frac{1}{\gamma}$$

理由是它与 $\hat\rho_\infty=1$、$\hat T_\infty=1$、$\hat p_\infty=1/\gamma$ 自洽：
$\hat\rho=\hat p/(\hat R\hat T)$ 反算来流恰好得 1。

> **与 asimu 的差异**：asimu 的 `ReferenceScales::nondimensional_gas_constant()` 返回
> $U_{\text{ref}}^2/T_{\text{ref}}=\gamma R$（本式的倒数）。用该值代入它自己的
> `density(p,T)=p/(R T)` 会得到 $\hat\rho_\infty=1/(\gamma^2R)\ne1$，与「$\rho_{\text{ref}}
> =\rho_\infty$ 故 $\hat\rho_\infty=1$」冲突。本仓库取自洽的 $1/\gamma$；
> 实现时以「$\hat\rho_\infty=1$ 且 $\hat p_\infty=1/\gamma$」为断言钉住。

### 2.3 转换只发生在两个边界

- **进入**：`case/` 解析完 TOML 后**原地缩放** CaseSpec（坐标、时间、边界条件、
  粘性参数），再交给 `solver/`。
- **离开**：`postprocess/` 用同一参考量还原为有量纲。

`mesh/` 与 `solver/` 内部只见到无量纲量。默认输出无量纲（便于与文献逐点对比），
需要 SI 时由算例显式开启。

### 2.4 Sod 等以无量纲形式定义的算例不做缩放

asimu 对 `case.sod` 直接跳过无量纲化。本仓库沿用：Sod 的经典定义本身就是无量纲的
（$\rho_L=1$、$p_L=1$、$t=0.2$ 已按 $a_L$ 与 $L$ 归一），再套一次参考量会把它变成
$\hat p=1/\gamma$、$\hat t=0.2/t_{\text{ref}}$，算例文件失去与文献初值的直接可比性。

**判定方式由算例文件显式决定，不靠推断**：给了 `[freestream]` 就走 §2.1 归一化
（数值按 SI 读入）；没给就视为「数值已是无量纲」，不做任何缩放 —— 见
[CASE_FORMAT](../CASE_FORMAT.md) §5.2。Sod 的 `sod.toml` 因此不需要改动。

## 3. 后果

### 3.1 好处

- 数值参数与物理尺度解耦，算例之间可直接比较。
- 与 asimu 的算例参数、`cfl` 经验可直接互相验证。
- 与文献的无量纲基准逐点可比，收敛性测试不必再做后处理归一化。
- M4 的 f32 路径条件数更好（各分量量级接近 $O(1)$）。

### 3.2 代价

- **每个容器都必须明确自己存的是无量纲量**。`DATA_MODEL` §5 的 `Conserved` / `Primitive` /
  `Residual` 改为无量纲口径，容器 docstring 必须写明。
- 输出若需 SI，转换是显式一步；漏转会让用户拿到无量纲数却以为是 SI。
- 需要参考量的算例要给 `[freestream]`（mach/pressure/temperature）。它是**可选段**：
  给了就按 SI 读入并归一化，没给就视为「数值本身已是无量纲」（§2.4）。只有
  `model = "navier_stokes"` 时才是**必需**的 —— `S* = S/T_ref` 的 `T_ref` 只能取 `T_∞`。
  见 `CASE_FORMAT` §5.2。
- 参考量由物性推出，改动 `[freestream]` 会隐式改变所有无量纲参数的解释。
  因此 `case/` 必须在日志中打印完整参考量，供核对。

### 3.3 不在本次范围内

- 不可压缩分支（asimu 另有 `[incompressible.reference]` 显式参考量）—— pycfd 目前只有 Euler。
- 按局部流场自适应选参考量；参考量是算例级常量。
- 混合量纲（部分容器 SI、部分无量纲）。

## 4. 备选方案

| 方案 | 否决理由 |
|------|----------|
| 继续纯 SI（维持原决策） | 与 `sod.toml` 示例矛盾；数值参数随尺度漂移；f32 条件数差 |
| 显式给 `L_ref`/`rho_ref`/`V_ref`（本 ADR v1 的选择） | 与 asimu 不一致，经验无法互验；且多一份需用户维护的配置 |
| 只在后处理做归一化 | 内部条件数没解决，算例参数仍随尺度漂移；只解决「展示」不解决「求解」 |
| 由初场自动推断参考量 | 隐式规则难核对；改初值会悄悄改变数值参数的解释（asimu 用 `[freestream]` 显式隔离了这点） |

## 5. 与 asimu 的对应关系

| 项 | asimu | pycfd |
|----|-------|-------|
| $L_{\text{ref}}$ | `REFERENCE_LENGTH = 1.0` | 同 |
| $U_{\text{ref}}$ | `eos.sound_speed(T_∞)` | 同 |
| $p_{\text{ref}}$ | `density * velocity^2` | 同 |
| $t_{\text{ref}}$ | `length/velocity` | 同 |
| $\hat R$ | `velocity^2/temperature`（$=\gamma R$） | `R·T_ref/U_ref^2`（$=1/\gamma$），见 §2.2 |
| Sod | 跳过缩放 | 同 |
| 不可压缩 | `IncompressibleReferenceScales` | 暂不需要 |

## 6. 验证方式

- **自洽性**：$\hat\rho_\infty=1$、$\hat T_\infty=1$、$\hat p_\infty=1/\gamma$，
  且用 $\hat\rho=\hat p/(\hat R\hat T)$ 反算得同一结果（相对误差 `< 1e-14`，f64）。
- **往返无损**：SI → 无量纲 → SI 的相对误差 `< 1e-14`。
- **尺度无关性**：同一算例把 `[freestream]` 压力/温度按同一比例缩放两个数量级，
  无量纲解必须逐位相同。
- **Sod**：走「已是无量纲」分支，初值不被改写；激波/接触/膨胀波位置与标准解一致
  （判据见 `theory/` §4）。

## 7. 重审条件

需要耦合量纲差异极大的多物理场（如共轭传热）、引入要求绝对温度的非理想气体、
或 asimu 修正了 $\hat R$ 的取法时，重新评估本节。
