# 贡献指南

## 1. 环境准备

### 1.1 前置条件

| 项 | 要求 |
|----|------|
| Python | ≥ 3.12（开发机上为 3.13.5） |
| 包管理 | `uv`（不要用系统 `pip` 直接装到全局） |
| 任务入口 | `just` |
| 可选 | `pre-commit` |

### 1.2 复用既有 torch 环境（推荐）

`torch` 的 wheel 有数百 MB 到 GB 级，**不要为新项目重建 venv 重装**。若环境中已有可用的 torch，把本包装进去即可：

```bash
# 确认当前解释器里 torch 可用
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"

# 以开发模式装入当前解释器
uv pip install --python "$(python -c 'import sys; print(sys.executable)')" -e ".[dev,post]"
```

**常见坑 1：非交互式 shell 里没有 `python`**。某些环境的 `python` 只在**交互式 shell** 里可用（由 `~/.bashrc` 激活 venv）。非交互式执行脚本时会遇到 `python: command not found`。此时直接用解释器绝对路径，或用 `bash -ic '...'`，不要改 `~/.bashrc` 去绕。

**常见坑 2：代理会让 `uv pip install` 超时**。若环境设置了 `http(s)_proxy` 而 `no_proxy`
又未包含 pypi 镜像域名，安装请求会绕道代理访问国内镜像，表现为连接超时（几十秒后失败）。
解法是在命令前清空代理变量直连镜像：

```bash
http_proxy= https_proxy= HTTP_PROXY= HTTPS_PROXY= \
  uv pip install --python <venv-python> \
  --default-index https://pypi.tuna.tsinghua.edu.cn/simple <package>
```

同一原因下 **pre-commit 不要引用远端 hook 仓库**（clone 会超时）；本仓库的钩子全部是
`repo: local`（见 `.pre-commit-config.yaml` 文件头）。

### 1.3 从零安装

```bash
uv venv --python 3.12
uv pip install -e ".[dev,post]"
```

### 1.4 可选依赖

| extra | 内容 | 何时需要 |
|-------|------|----------|
| `post` | `pyvista`、`matplotlib`、`h5py` | 后处理、可视化、残差曲线；读 CGNS 边界条件（仅 HDF5） |
| `dev` | `pytest`、`ruff`、`basedpyright`、`lizard` | 开发与 CI |

核心只依赖 `torch` + `numpy`。新增运行时依赖需在 PR 中说明理由（见 `AGENTS.md` §2.5）。

## 2. 常用命令

```bash
just fmt        # ruff format + ruff check --fix
just lint       # ruff check（只读）
just complexity # lizard：CCN / 函数长度 / 参数个数
just type       # basedpyright
just secrets    # detect-secrets 密钥扫描
just lint-docs  # Markdown 行宽
just test       # pytest（跳过 slow/gpu）
just test-slow  # 只跑 slow 标记
just test-gpu   # 只跑 gpu 标记（需 CUDA）
just check      # 以上全部  ← 提交前必跑
just ci         # 同 check 但不跑 fmt（只读，CI 调用它）
```

`justfile` 是命令的唯一真源，CI 也调用它。**不要在 CI 里另写一套命令**，否则本地过、CI 不过。

### 2.1 提交钩子（pre-commit）

钩子已随仓库配置好，首次克隆后执行一次：

```bash
pre-commit install    # 一次装齐 pre-commit / commit-msg / pre-push 三类钩子
pre-commit run --all-files   # 手动全量跑一遍
```

分工：

| 阶段 | 钩子 | 说明 |
|------|------|------|
| `pre-commit` | ruff fmt / lint、lizard、detect-secrets、Markdown 行宽 | 快，每次提交都跑 |
| `commit-msg` | Conventional Commits 校验 | 拒绝不合规的提交信息并打印格式 |
| `pre-push` | basedpyright、pytest | 慢，push 前跑，不阻塞每次提交 |

所有钩子都是 `repo: local` 并委托 `just` 配方，**不依赖网络**（本机代理会使远端 hook 仓库拉取超时）。
确需跳过时用 `git commit --no-verify`，但应在 PR 中说明原因 —— CI 仍会跑同一套检查。

## 3. 开发流程

### 3.1 分支

- 从 `main` 切出，命名 `feat/<简述>`、`fix/<简述>`、`docs/<简述>`、`refactor/<简述>`。
- 一个分支只做一件事。混改会让审阅与回滚都变贵。

### 3.2 提交信息

Conventional Commits：

```
<type>(<scope>): <description>

[可选正文]
```

- `type`：`feat` `fix` `refactor` `perf` `test` `docs` `chore` `build` `ci`
- `scope`：模块名，如 `mesh` `solver` `case` `postprocess` `core` `cli`
- 描述用祈使句、不加句号；中文或英文均可，但同一 PR 内保持一致。

示例：

```
feat(solver): add HLLC flux for compressible Euler
fix(mesh): correct boundary face normal orientation check
docs(data-model): clarify neighbor == -1 sentinel
perf(assemble): avoid mask allocation for interior faces
```

### 3.3 提交粒度

- **每次提交都应能独立通过 `just check`**。不要提交「下一个提交会修好」的中间态。
- 数值改动与格式/重排改动分开提交，否则 diff 无法审阅。

## 4. 代码要求

| 要求 | 说明 |
|------|------|
| 类型注解 | 所有公开函数与类必须有完整注解；`basedpyright` 在 `core`/`mesh`/`solver/state.py` 上按 strict 校验 |
| 行宽 | 100 字符（`ruff` 配置） |
| 禁止逐单元循环 | `for i in range(n_cells)` 出现在 `solver/` 或 `mesh/metrics.py` 须在注释中给出理由 |
| 禁止 `solver/` 内 import numpy | 数值路径必须走 torch，否则 dtype/device 契约失效 |
| 禁止每步 `.to(device)` | 拓扑与几何在初始化时一次常驻 |
| 纯函数优先 | `flux/`、`limiters.py`、`assemble.py` 不持有状态 |
| 新增张量先登记 | 先在 `docs/DATA_MODEL.md` 写清 shape/dtype/单位/不变量，再写代码 |

细节见 [AGENTS.md](AGENTS.md) §2。

## 5. 测试要求

| 改动类型 | 最低要求 |
|----------|----------|
| 新增通量/限制器/度量 | 单元测试（单点值 + 极端值） |
| 新增离散格式 | 收敛阶测试（≥3 级网格，观测阶数达标） |
| 修改装配或残差符号 | 守恒性测试 + `test_face_orientation` 通过 |
| 新增隐式求解 | Jacobian 自校验（autograd vs 中心差分） |
| 修改 f32 路径 | 后端矩阵用例 + 本地在 GPU 上跑过一次并记录 |
| 修改依赖方向 | 同步更新 `tests/test_architecture.py` |

**不接受**把断言放宽作为「让测试过」的手段。若确实需要调整 golden 数据，须在提交说明写明「旧结果为何不再正确」。

策略详见 [docs/TESTING.md](docs/TESTING.md)。

## 6. 文档同步

| 改动 | 必须同步 |
|------|----------|
| 新增/修改张量 | `docs/DATA_MODEL.md` |
| 新增算例字段 | `docs/CASE_FORMAT.md` |
| 新增分层或依赖规则 | `docs/ARCHITECTURE.md` + `tests/test_architecture.py` |
| 架构级决策 | 新增 `docs/adr/NNNN-*.md` |
| 引入数值格式 | `docs/theory/` 对应条目 |
| 任何行为变更 | `CHANGELOG.md` 的 `[Unreleased]` |

## 7. Pull Request

PR 描述应包含：

1. **做了什么**（一句话）。
2. **为什么**（动机；若是修 bug，写出触发条件）。
3. **如何验证**（命令 + 结果摘要；数值改动附误差或收敛阶）。
4. **影响面**（是否触碰契约、golden 数据、性能基线）。

审阅者重点看：契约是否被绕过、测试是否真的能发现错误、是否有未声明的行为变更。

## 8. 不要做的事

- 不要为了「看起来整洁」批量重排无关文件——会让 diff 无法审阅。
- 不要在未讨论的情况下新增框架级依赖（`pydantic`、`attrs`、`loguru` 等）。
- 不要在 `solver/` 里加入只用于调试的 `.cpu()` / `.numpy()` 而不删除。
- 不要把明文密钥、token、内网地址写进仓库；`.env` 不入库。
- 不要用 `--no-verify` 跳过 pre-commit hook。

## 9. 许可证

本项目**尚未选定**开源许可证。在许可证文件落地前，贡献即表示同意以届时选定的许可证发布；对外分发请先联系维护者。
