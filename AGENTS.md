# AGENTS.md

本文件是 AI Agent 与人类协作者进入本仓库的**唯一强制约束入口**。与直觉冲突时，以本文件为准；需要突破某条约束时，先改本文件并说明理由，再改代码。

配套阅读：[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)（为什么这样分层）、[docs/DATA_MODEL.md](docs/DATA_MODEL.md)（张量契约）。

---

## 1. 项目速览

- **是什么**：基于 PyTorch 的有限体积 CFD 求解器，`mesh` / `solver` / `postprocess` 三模块主干。
- **不是什么**：不是 GUI 应用、不是深度学习训练框架、不是通用 PDE 库。
- **当前阶段**：M1 / M2 的求解链路已打通；M3（隐式 LU-SGS）有可用实现，线性求解与 Jacobian
  仍在推进；M4 的 `cuda` + `float32` 已提前可用。**逐模块状态与未实现清单以
  [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) §7 为唯一准绳**，本文件不复制该表。
  任何「已实现」的表述都必须能被 `just ci` 或实际运行证实。

## 2. 硬约束（违反即视为缺陷）

### 2.1 依赖方向

```
cli → case → solver → mesh → core
                ↘ postprocess（只读上游容器，不得反向依赖）
core 被所有层依赖，且不依赖任何领域模块
```

- `mesh/` **不得** `import` `solver/`、`case/`、`postprocess/`、`cli`。
- `postprocess/` **不得** `import` `solver/` 中的求解函数；只允许消费 `solver/state.py` 的容器类型。
- `core/` **不得** `import` 任何领域模块。
- 该规则由 `tests/test_architecture.py` 扫描 import 图自动校验，**不要靠自觉**。

### 2.2 张量契约

- 场量一律 **SoA、`shape = (n_cells, n_vars)`、C 连续**。禁止在 `(n_cells, n_vars)` 与 `(n_vars, n_cells)` 之间混用。
- 模块边界**只传** [docs/DATA_MODEL.md](docs/DATA_MODEL.md) 中定义的冻结 dataclass 容器；禁止传裸 `dict` / `tuple` / `np.ndarray`。
- 守恒量分量顺序固定：`[rho, rho*u, rho*v, rho*w, E]`。任何改动需人工确认并升 `schema_version`。
- `dtype` 与 `device` **显式传递**，不读全局默认值，不在函数内部偷偷 `.to(...)`。

### 2.3 数值内核写法

- **禁止逐单元 Python 循环**：`for i in range(n_cells)` 出现在 `solver/` 与 `mesh/metrics.py` 即需在注释中给出理由，否则视为性能缺陷。改用面-单元索引数组 + `index_add_` 散射。
- **禁止在 `solver/` 内 `import numpy`**。numpy 只允许出现在 `postprocess/`、`case/` 与 IO 适配层；数值路径必须走 torch，否则 dtype/device 契约失效。
- **禁止每步 `.to(device)` / `.cpu()` / `.numpy()`**：拓扑与几何在初始化时一次性常驻目标设备，时间步内不允许主机-设备往返。
- 新增张量必须在 `docs/DATA_MODEL.md` 登记形状、dtype、单位与不变量后再实现。

### 2.4 精度

- 默认 `torch.float64`。`float32` 是**显式开启**的加速档，不是默认值。
- 涉及 `float32` 的代码路径必须在 `tests/` 中有对应的后端矩阵用例；不得只在注释里声称「f32 也支持」。

### 2.5 依赖

- 必需依赖只有 `torch` 与 `numpy`。新增任何运行时依赖需在 PR 中说明：替代方案、体积代价、是否可改为可选依赖。
- 可选能力走 `[project.optional-dependencies]`，并在代码中**函数内 import** + 缺失时抛 `MissingOptionalDependency`，给出安装提示。
- 通用工具优先 `ruff` / `basedpyright` / `pytest`，不要引入新的框架级依赖。

### 2.6 不引用 `agent_space/`

- `agent_space/` 被 `.gitignore` 忽略，**新克隆的工作区里没有它**。
- 因此 `src/` 的注释与 docstring、`docs/`、`CHANGELOG`、`tests/`、算例 TOML
  **一律不得**把 `agent_space/` 下的文件当作依据或引用对象 ——
  那是给读者一个打不开的路径。
- 需要长期留存的证据必须落进仓库：数值基线进 `tests/data/`（或 golden 数据），
  口径与推导进 `docs/`，可复跑的算例进 `tests/data/`。
- 一次性探针脚本可以留在 `agent_space/`，但正文要写**方法、参数、判据**，
  而不是「见 `agent_space/xxx.py`」。
- **既有引用不构成豁免**：本条落地时，`docs/adr/0005` 与 `solver/jacobian.py`、
  `solver/linalg/lusgs.py` 曾引用 `probe_jacrev.py` / `probe_ties_plate.py` /
  `probe_ties.py` 这些**已不存在**的脚本，已一并换成「结论 + 口径」。
- `CHANGELOG` 的历史条目按当时事实保留、不改写；本条约束的是**新写**的文字。
- 本条**暂无自动校验**（与 §2.1 不同，没有对应的测试），改文档时人工核对一遍。

## 3. 目录职责

| 路径 | 负责 | 不负责 |
|------|------|--------|
| `core/` | `Runtime`（dtype/device）、错误层级、计时 | 任何物理或网格逻辑 |
| `mesh/` | 拓扑（owner/neighbor）、几何度量（面积/法向/体积）、边界 patch 分类、网格读写、几何自检 | 边界条件的**数值实现**（属 solver） |
| `solver/` | 状态容器、EOS、通量、重构与限制器、残差装配、时间推进、线性求解、Jacobian | 文件格式、绘图、命令行解析 |
| `postprocess/` | VTU/VTS/PVD 写出、残差 CSV 与曲线、探针、守恒统计 | 任何影响解的计算 |
| `case/` | TOML 解析、schema 校验、构建 mesh + solver 配置 | 数值算法 |
| `cli.py` | 参数解析、串联、退出码 | 业务逻辑 |
| `.github/workflows/` | CI 门禁：只调用 `just` 配方，不内联命令 | 门禁逻辑本身（真源在 `justfile`） |

## 4. 修改前必须人工确认的变更

以下变更会破坏契约或历史可比性，**必须先得到明确同意**：

1. 修改 `docs/DATA_MODEL.md` 中任一张量的 shape、dtype、单位或分量顺序。
2. 修改 `docs/CASE_FORMAT.md` 的字段语义（新增可选字段除外）。
3. 变更依赖方向（§2.1）。
4. 新增必需运行时依赖。
5. 删除或放宽既有测试断言、调整 golden 数据。
6. 修改本文件。

## 5. 工作流

```bash
just fmt        # ruff format + ruff check --fix（会改写文件）
just lint       # ruff check + ruff format --check（只读）
just complexity # lizard：CCN / 函数长度 / 参数个数
just type       # basedpyright
just secrets    # detect-secrets 密钥扫描
just lint-docs  # Markdown 行宽
just test       # pytest -q（跳过 slow / gpu）
just type-changed  # 只查相对 origin/main 的改动文件（秒级；无改动时退回全量）
just check      # 以上 7 步（含 fmt）—— 提交前必跑。**type 在这里不阻塞**
just ci         # 同 check 但不跑 fmt —— CI 与其它只读场景用这个。**type 阻塞**
```

**`just ci` 不是可选项。** `check` 的第一步 `fmt` 会就地重写文件；在 CI 里跑 `check`
等于「改写后再判定通过」，格式门禁形同虚设。workflow 各 job 只调用 `just` 配方，
不要在 `.github/workflows/ci.yml` 里内联命令。

- 提交信息遵循 Conventional Commits（`feat|fix|refactor|perf|test|docs|chore|build|ci` + 可选 scope）。
- 每次提交应可独立通过 `just check`；不要提交「下一个提交会修好」的中间态。
- 新增公开函数/类必须有类型注解；新增数值函数必须有单元测试。
- 新增或修改行为时同步更新 `CHANGELOG.md` 的 `[Unreleased]`。

## 6. 文档同步义务

| 改动 | 必须同步 |
|------|----------|
| 新增/修改张量 | `docs/DATA_MODEL.md` |
| 新增算例字段 | `docs/CASE_FORMAT.md` |
| 新增分层或依赖规则 | `docs/ARCHITECTURE.md` + `tests/test_architecture.py` |
| 做出影响深远的架构选择 | 新增 `docs/adr/NNNN-*.md` |
| 引入新的数值格式 | `docs/theory/` 对应条目 |
| 新增/修改 just 配方或 CI 门禁 | `AGENTS.md` §5 + `docs/TESTING.md` §9–§10 + `.github/workflows/ci.yml` |

## 7. 排障与验证纪律

- 报告「已修复」前，必须给出可复现的验证：通过的测试名、或命令 + 输出。
- 无法验证时，明确写「未验证」及原因，不要用「应该可以」表述。
- 性能结论必须附测量方式与规模（单元数、步数、设备、dtype）；不接受「感觉变快了」。
- 数值结论必须附误差度量（L2 / L∞）与网格分辨率，否则不构成收敛性证据。
- 主干 CI 全绿（`.github/workflows/ci.yml` 的 5 个 job：`check` / `matrix` / `slow` / `gpu` /
  `audit`）是「主干可用」的前提。`audit` 阻塞：
  遇到 CVE 应升级依赖，或确认无影响后加 `--ignore-vuln` **并写明理由与复查日期**，
  不得改成 `continue-on-error` 了事。
