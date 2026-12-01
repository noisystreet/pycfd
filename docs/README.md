# pycfd 文档索引

> 本目录是设计与契约文档的唯一入口。代码在 `src/pycfd/`，测试在 `tests/`。
> 当前阶段：**M1（1D 可压 Euler 主链路已打通）**。逐模块状态以
> [ARCHITECTURE.md](ARCHITECTURE.md) §7 为唯一准绳，本文不重复维护该表。

---

## 按角色读

| 你是 | 先读 | 再读 |
|------|------|------|
| 第一次接触本项目 | [../README.md](../README.md) | [ARCHITECTURE.md](ARCHITECTURE.md) §1–3 |
| 要写数值内核 | [DATA_MODEL.md](DATA_MODEL.md) | [ARCHITECTURE.md](ARCHITECTURE.md) §4–6、[theory/](theory/README.md) |
| 要加算例或改配置 | [CASE_FORMAT.md](CASE_FORMAT.md) | [DATA_MODEL.md](DATA_MODEL.md) §2 |
| 要写测试 | [TESTING.md](TESTING.md) | [AGENTS.md](../AGENTS.md) §7 |
| AI Agent | [../AGENTS.md](../AGENTS.md) | 全部（硬约束优先） |

## 文档清单

| 文档 | 内容 | 状态 |
|------|------|------|
| [ARCHITECTURE.md](ARCHITECTURE.md) | 分层与依赖规则、三模块职责、5 条关键设计决策、端到端数据流、模块状态表、M0–M4 演进路线、扩展点、已知风险 | 已定稿（M1 修订） |
| [DATA_MODEL.md](DATA_MODEL.md) | 三条铁律、单位与量纲、`Runtime`、网格容器（`Faces`/`Cells`/`BoundaryPatch`）、求解器容器（`Conserved`/`Primitive`/`Residual`/`SolverState`）、残差装配符号与散射、dtype/device 策略（含实测）、Jacobian 约定、缓存与失效、变更流程 | 已定稿（M1 修订） |
| [CASE_FORMAT.md](CASE_FORMAT.md) | 算例 TOML v1：`compute`/`mesh`/`physics`/`initial`/`boundary`/`time`/`numerics`/`output`/`restart`，两份完整示例，12 条校验规则，版本演进 | 已定稿（M1 修订） |
| [TESTING.md](TESTING.md) | 测试优先级、目录与标记、收敛阶范式、守恒性、Jacobian 自校验、架构约束测试、后端矩阵、golden 约定、CI 矩阵、性能基线 | 已定稿（M1 修订） |
| [TODO.md](TODO.md) | 粘性链路的剩余接线（T1–T4）与逐项验收判据；完成一项删一项 | 进行中 |
| [theory/README.md](theory/README.md) | 符号表、方程形式与约定、理论条目索引（正文随各里程碑补写） | 骨架 |
| [adr/0001-pytorch-backend.md](adr/0001-pytorch-backend.md) | 为何用 PyTorch 作为唯一计算后端 | 已接受 |
| [adr/0002-three-module-split.md](adr/0002-three-module-split.md) | 为何三主干 + 两薄支撑 | 已接受 |
| [adr/0003-nondimensional-formulation.md](adr/0003-nondimensional-formulation.md) | 求解器内部使用无量纲量 | 已接受 |
| [adr/0004-implicit-residual-seam.md](adr/0004-implicit-residual-seam.md) | 为隐式时间推进预留残差算子接缝 | 提议 |
| [adr/0005](adr/0005-block-jacobian-and-layered-sweep.md) | 块 Jacobian 与分层扫描 | 部分采纳 |

## 仓库级文档

| 文件 | 内容 |
|------|------|
| [../README.md](../README.md) | 定位、设计选择、能力规划、快速开始 |
| [../AGENTS.md](../AGENTS.md) | 硬约束入口（依赖方向、张量契约、数值内核写法、提交规范） |
| [../CONTRIBUTING.md](../CONTRIBUTING.md) | 环境准备、命令、分支与 PR 流程 |
| [../SECURITY.md](../SECURITY.md) | 漏洞上报、依赖审计 |
| [../CHANGELOG.md](../CHANGELOG.md) | 变更日志 |
| [../CONTRIBUTING.md](../CONTRIBUTING.md) | 环境准备、命令、分支与提交规范 |

## 文档写作约定

1. **不写「已实现」**，除非能被 `just ci` 或实际运行证实。同样地，**已落地的能力不得
   写成「待实现」**——反向失真会让后续排期与接手者误判，且比夸大更难发现。
2. **性能结论附条件**：单元数、面数、设备、dtype、torch 版本、测量方式。
3. **数值结论附误差度量**：L2 / L∞ 与网格分辨率。
4. **无法验证的写「未验证」**，不用「应该可以」。
5. 中文叙述，代码/标识符/专有名词保留英文。
6. 契约类文档（`DATA_MODEL` / `CASE_FORMAT`）的修改需人工确认并同步 `CHANGELOG.md`。

## 待补文档

| 文档 | 何时写 |
|------|--------|
| `theory/*.md` 各条目 | 随 M1–M3 引入对应格式时逐篇补 |
| `adr/0003+` | 每次做出影响深远的架构选择时 |
