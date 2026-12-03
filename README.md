# pycfd

基于 **PyTorch** 的有限体积 CFD 求解器：CPU 与 GPU 共用同一套代码，精度（f64 / f32）是运行期参数，而非编译期分支。

## 状态

**求解链路已经打通**：1D 可压 Euler 与 2D/3D 粘性 Navier–Stokes 都能从算例 TOML 一路跑到
出结果，显式与隐式推进都在。逐模块状态与「未实现」清单**以
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) §7 为唯一准绳**，此处只给概览：

- `core/` —— `Runtime(dtype, device)`、错误层级、计时
- `mesh/` —— 容器与几何度量、七条几何自检、CGNS 读取（HDF5 / ADF、结构化 / 非结构、
  BC patch）、结构化网格生成、非结构混合单元
- `solver/` —— HLLC / Roe 面通量；MUSCL（结构化逐轴差分，非结构 GG/LSQ + 三档限幅）；
  显式 RK4 / SSP-RK3；隐式后向 Euler + 块 LU-SGS；八种边界条件；粘性通量
  （Sutherland / 常数粘度、`wall_no_slip` 含等温壁）
- `case/` —— TOML 解析 + 校验 + 网格 / 初场构建
- `postprocess/` —— `.vts` / `.vtu` / `series.pvd`、残差 CSV
- `cli.py` —— `run` / `mesh check` / `mesh info`

**明确不做**（当前阶段，见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) §2.2）：GUI、云服务、
MPI 分布式并行、三维可压 NS 的生产级交付、混合精度自动调度。

## 定位

面向需要「看得懂、改得动、验证得了」的 CFD 工作的开发者与研究人员。四个不可让渡的设计选择：

| 选择 | 含义 | 为什么 |
|------|------|--------|
| **一套代码，多后端** | `Runtime(dtype, device)` 显式传递，`cpu`/`cuda` 与 `float64`/`float32` 自由组合 | 避免为每种精度 × 每种后端再写一遍同一物理；三维组合是维护成本的加速器 |
| **自动微分先行** | 离散算子的 Jacobian 由 `torch.func.jacrev` 生成，解析式仅作交叉验证 | 手推 Jacobian 的符号错误是隐式求解器最主要的失效来源，用机制而非纪律来防 |
| **契约优先** | 模块间只传冻结的张量容器，数组布局、单位、不变量集中定义 | Python 没有编译期的内存布局约束，张量契约就是这里的类型系统 |
| **可验证** | 收敛阶、守恒性、Jacobian 自校验构成主测试面 | 覆盖率不等于正确性；数值程序的价值在误差阶与不变量 |

## 快速开始

```bash
# 复用环境中已有的 torch，避免重复下载数 GB 的 wheel
uv pip install --python "$(python -c 'import sys; print(sys.executable)')" -e ".[dev,post]"

just check                 # fmt + lint + type + test
pycfd run tests/data/sod.toml            # 1D 激波管（测试夹具，CI 依赖）
pycfd run tests/data/couette_decay.toml  # 2D 粘性算例（测试夹具）
pycfd mesh check grid.cgns               # 网格几何自检
```

`torch` 与 `numpy` 是必需依赖；`pyvista` 与 `matplotlib` 属 `post` 额外依赖，只在后处理与可视化时需要。

## 项目结构

```
pycfd/
├── src/pycfd/
│   ├── core/          # Runtime(dtype/device)、错误层级、计时
│   ├── mesh/          # 拓扑、几何度量、边界 patch、网格读取、几何检查
│   ├── solver/        # 状态容器、EOS、通量、重构、装配、时间推进、线代、Jacobian
│   ├── postprocess/   # VTU/VTS/PVD 写出、残差曲线、探针、守恒统计
│   ├── case/          # 算例 TOML 解析与校验
│   └── cli.py         # 命令行入口
├── docs/              # 架构、数据模型、算例格式、测试策略、理论手册、ADR
├── tests/             # 单元 / 数值 / 架构 / 后端矩阵；tests/data/ 放夹具算例
├── .github/workflows/ # CI：check / matrix / slow / gpu / audit
├── testdata/          # golden 数据与网格 fixtures（待创建）
└── benches/           # 性能基线（待创建）
```

## 文档索引

| 文档 | 内容 |
|------|------|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | 分层、依赖规则、关键设计决策、演进路线 |
| [docs/DATA_MODEL.md](docs/DATA_MODEL.md) | 张量契约：形状、dtype、单位、不变量、dtype/device 策略 |
| [docs/CASE_FORMAT.md](docs/CASE_FORMAT.md) | 算例 TOML schema 与校验规则 |
| [docs/TESTING.md](docs/TESTING.md) | 测试分层、收敛阶与守恒测试写法、CI 矩阵 |
| [docs/theory/](docs/theory/README.md) | 数值理论手册与符号表 |
| [docs/adr/](docs/adr/) | 架构决策记录 |
| [AGENTS.md](AGENTS.md) | AI Agent 与协作者的硬约束 |
| [CONTRIBUTING.md](CONTRIBUTING.md) | 开发流程与环境 |

## 许可证

**尚未选定**（候选：Apache-2.0 或 MIT）。在许可证文件落地前，请勿对外分发本仓库。
