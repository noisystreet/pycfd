# pycfd 架构设计

> 版本：v0.1 设计基线 · 状态：M1/M2 求解链路已打通，M3（隐式 LU-SGS）可用，
> M4 的 `cuda` + `float32` 提前可用（逐模块见 §7）
> 相关：[DATA_MODEL.md](DATA_MODEL.md)（张量契约）· [CASE_FORMAT.md](CASE_FORMAT.md)（算例格式）· [TESTING.md](TESTING.md)（测试策略）· [adr/](adr/)

---

## 1. 一句话定位

**pycfd** 是基于 PyTorch 的有限体积 CFD 求解器：把「读算例 → 建网格 → 初始化物理场 → 离散装配 → 线性/非线性求解 → 时间推进 → 输出」这条固定工作流，拆成**单向依赖、边界清晰**的模块，使每一段都能独立测试与替换。

设计取舍只有一条总纲：**宁可少一个功能，不要多一份重复实现。**

## 2. 目标与非目标

### 2.1 目标

- **一套代码覆盖多种后端**：`cpu`/`cuda` × `float64`/`float32` 由运行期参数选择，不按后端复制源码。
- **可独立测试**：通量函数、限制器、几何度量是纯函数，能脱离完整求解流程单点验证。
- **可验证正确性**：收敛阶、守恒性、Jacobian 自校验构成主测试面。
- **可演进**：先 1D 标量扩散，再 1D 可压 Euler，再 2D 非结构，最后隐式推进；每阶段都能跑通 `just check`。
- **工程一致**：统一错误层级、日志、配置；本地命令与 CI 完全同源。

### 2.2 非目标（当前阶段明确不做）

- GUI、Web 前端、云服务。
- MPI 分布式并行（远期若做需单独 ADR）。
- 三维可压 Navier–Stokes 的**生产级**交付（M1–M4 不含）。
- 湍流模型、多相流、燃烧、共轭传热。
- 混合精度自动调度（精度由用户显式指定，不做自动降精度）。
- 深度学习的耦合训练（本项目是求解器，不是训练框架）。

## 3. 分层与依赖规则

### 3.1 依赖图

```
                        ┌──────────┐
                        │  cli.py  │  参数解析 · 串联 · 退出码
                        └────┬─────┘
                             ▼
                        ┌──────────┐
                        │  case/   │  TOML 解析 · schema 校验 · 组装配置
                        └────┬─────┘
                             ▼
                        ┌──────────┐
                        │ solver/  │  状态 · EOS · 通量 · 重构 · 装配
                        │          │  时间推进 · 线代 · Jacobian
                        └────┬─────┘
                             ▼
                        ┌──────────┐
                        │  mesh/   │  拓扑 · 几何度量 · 边界 patch · 读取 · 自检
                        └────┬─────┘
                             ▼
                        ┌──────────┐
                        │  core/   │  Runtime(dtype/device) · 错误 · 计时
                        └──────────┘

  solver/ ──────► postprocess/      （只读上游容器，单向）
```

### 3.2 硬规则

| 规则 | 理由 |
|------|------|
| `mesh/` 不得 import `solver/`、`case/`、`postprocess/`、`cli` | 几何与拓扑不应知道物理模型；否则换一套方程就要动网格代码 |
| `postprocess/` 不得 import `solver/` 的求解函数 | 输出层一旦能调用求解器，就会长出「输出时顺手修一下」的隐式逻辑，破坏可复现性 |
| `postprocess/` 只允许消费 `solver/state.py` 的容器类型 | 读数据与算数据是两件事，前者可以依赖后者的数据结构，反之不行 |
| `core/` 不得 import 任何领域模块 | 它是被所有层依赖的地基，一旦反向依赖就形成环 |
| 领域模块间只传 `DATA_MODEL.md` 定义的冻结容器 | 边界上的数据形状必须有名有姓，否则接口会退化成 `dict` |

### 3.3 规则如何被执行

**不靠自觉。** `tests/test_architecture.py` 扫描 `src/pycfd` 的 import 图（`ast` 解析 + `importlib` 解析相对导入），对上述规则逐条断言；违反即测试失败。

这条测试的价值高于普通单测：Python 没有模块可见性控制，**架构测试是唯一的结构性防线**。新增分层规则时，必须同时在此文件加断言（见 [AGENTS.md](../AGENTS.md) §6）。

## 4. 模块职责

### 4.1 三个主干

| 模块 | 负责 | 不负责 |
|------|------|--------|
| `mesh/` | 拓扑（`owner`/`neighbor`）、几何度量（面积/法向/体积/中心）、边界 patch 分类、网格读写、几何自检 | 边界条件的**数值实现** |
| `solver/` | 状态容器、EOS、通量、重构与限制器、残差装配、时间推进、线性求解、Jacobian | 文件格式、绘图、命令行解析 |
| `postprocess/` | VTU/VTS/PVD 写出、残差 CSV 与曲线、探针、守恒统计 | 任何影响解的计算 |

### 4.2 两个薄支撑（为何必须有）

只有三模块的话，`cli.py` 会直接承担 TOML 解析与参数校验，错误类型会在 `mesh/` 与 `solver/` 各自复制一份。因此保留两个**不承载物理**的薄层：

- **`core/`**：`Runtime`（dtype/device 的唯一来源）、错误层级、计时。它让「精度与设备」成为一个显式对象，而不是散落各处的全局默认值。
- **`case/`**：TOML → 校验 → 组装 `mesh` + `solver` 配置。它不含数值算法，只做「把用户意图翻译成构造参数」。算例格式变更时，改动集中在这一个目录。

见 [adr/0002-three-module-split.md](adr/0002-three-module-split.md)。

### 4.3 内部文件布局（目标态）

```
core/                            （★ = 已实现；未标 ★ 者为目标态，尚未创建）
  runtime.py      ★ Runtime(dtype, device)；唯一允许出现默认 dtype/device 的地方
  errors.py       ★ PyCfdError 基类；CaseError / MeshError / SolverError / IoError / ...
  scaling.py      ★ ReferenceScales：SI ↔ 无量纲换算（参考量由 [freestream] 推出）
  timing.py       ★ 段计时，供日志与性能基线使用

mesh/                            （★ = 已实现）
  topology.py     ★ Faces(owner, neighbor, area, normal, center)
  cells.py        ★ Cells(volume, center)
  metrics.py      ★ 面积 / 法向 / 体积 / 形心（纯函数，可单测）
  boundary.py     ★ BoundaryKind 枚举 + BoundaryPatch（只做分类与几何）
  check.py        ★ 几何自检：体积正性、法向归一、内部面在前、总体积守恒
  cgns_bc.py      ★ ZoneBC 读取（仅 h5py）；结构化顶点范围 → 局部面号 → 全局面号
  loaders.py      ★ 单元→面拓扑（build_faces）、均匀结构化网格生成（build_structured）、
                    CGNS 读取（HDF5 / ADF）；VTK 为可选依赖
  transform.py    ★ scale_mesh：建模单位 → m（长度/面积/体积按维度缩放，法向不变）
  structured.py   ★ StructuredMesh：Faces/Cells/patches + shape + index(i,j,k)
  unstructured.py ★ UnstructuredMesh：Faces/Cells/patches

solver/
  state.py        ★ Conserved / Primitive / Residual / SolverState（冻结容器）
  eos.py          ★ IdealGas
  flux/           ★ hllc.py · roe.py（FDS + Harten 熵修正）· van_leer.py（FVS）· _core.py；
                    hanel.py 未实现
  reconstruct.py  ★ MUSCL 重构（结构化逐轴受限斜率 / 非结构 Green–Gauss + 比例限幅）
  gradient.py     ★ 单元格梯度（Green–Gauss / 逆距离加权最小二乘，面-单元散射）
  limiters.py     ★ minmod / van Leer / van Albada（向量化纯函数）
  bc.py           ★ 边界 ghost：wall / wall_no_slip / symmetry / inlet / outlet /
                    farfield / supersonic_outlet / periodic
  assemble.py     ★ assemble_residual：面通量 → index_add_ 散射（内部重构 + 边界 ghost）
  operator.py     ★ 空间算子协议：显式与隐式共用的 dU/dt 入口
  viscosity.py    ★ Sutherland / 常数粘度的无量纲 mu_hat(T_hat)
  viscous.py      ★ 面粘性通量（应力 + 导热）与显式扩散步长限制
  jacobian.py     ★ 块 Jacobian（面级 5×5 块 + 块对角，一阶；ADR 0005）
  time/           ★ rk4.py · ssp_rk3.py · euler.py（隐式伪时间）· cfl.py ·
                    step_size.py · integrate.py；dual_time.py 未实现
  linalg/         ★ sparse.py · lusgs.py（块 LU-SGS，分层双扫）；gmres.py / precond.py 未实现
  torch_compile.py ★ 可选：给热路径挂 torch.compile（[numerics] compile = "all"）

postprocess/
  writers.py      ★ write_vts（结构化）/ write_vtu（非结构）；pyvista 为可选依赖
  pvd.py          ★ write_pvd：ParaView 时序索引 series.pvd（timestep 为物理秒）
  residual.py     ★ 残差 CSV 与残差曲线
  probe.py / conservation.py   未实现

case/
  schema.py       ★ 配置容器（Case 及各段 frozen dataclass）
  parse.py        ★ TOML 解析 + CASE_FORMAT §13 的校验，并把 SI 的 t_end 换算成 t*
  build.py        ★ 配置 → 张量（网格 / 初场 / 边界）；SI 输入按参考量归一化

cli.py            ★ argparse → load_case → build_* → integrate → write_*（只做串联与退出码）
```

**边界说明**：`mesh/boundary.py` 放 `BoundaryKind` 与 patch 几何；**BC 的数值实现**（ghost 构造、入口/出口外推、壁面反射）归 `solver/`，因为它是离散格式的一部分，与通量、重构同层。

## 5. 关键设计决策

| 决策 | 内容 | 详见 |
|------|------|------|
| **D1 用 PyTorch 作为唯一计算后端** | 不手写 CUDA kernel、不引入 numba 作为必需依赖；CPU/GPU 由 `device` 切换 | [adr/0001](adr/0001-pytorch-backend.md) |
| **D2 三主干 + 两薄支撑** | 而非 15 个细粒度模块 | [adr/0002](adr/0002-three-module-split.md) |
| **D3 精度是运行期参数** | 一套代码，`dtype` 显式传递；不为 f32/f64 各写一份实现 | [DATA_MODEL.md](DATA_MODEL.md) §7 |
| **D4 自动微分先行** | 离散算子 Jacobian 由 `torch.func.jacrev` 生成，解析式只手写少数热点并交叉验证 | [DATA_MODEL.md](DATA_MODEL.md) §8 |
| **D5 面-单元散射装配** | 残差不用逐单元循环，用整面数组 + `index_add_` | [DATA_MODEL.md](DATA_MODEL.md) §6 |

**D3 与 D4 是相对传统 CFD 代码库最反直觉的两条**，理由都在实测或工程成本上，不看数字难以接受，故单独成节说明。

## 6. 数据流（端到端）

```
① cli.py
   argparse → --case tests/data/sod.toml --device cpu --dtype float64
   ↓
② case.load_case(path) -> Case
   tomllib 解析 → 校验（未知键/枚举/区间）→ Case（各段 frozen dataclass + scales）
   有 [freestream] 时：t_end 由秒换算成 t*（[initial] / [boundary.*] 留给 ④ 换算）
   ↓
③ case.build_mesh(case, runtime)（按 case.mesh.kind 分支）
   结构化：nx/ny + 区间 → StructuredMesh
   文件：  loaders.load_cgns → UnstructuredMesh，再按 [mesh].scale 换算单位
   产出：  Faces + Cells + BoundaryPatch 列表（已常驻目标 device，dtype 统一）
   ↓
④ solver 初始化
   initial.apply(kind) → Conserved（(n_cells,5)，dtype=Runtime.dtype）
   eos.IdealGas(gamma, R) → 派生 Primitive
   ↓
⑤ 时间推进循环（solver/time）
   ┌─ 计算 dt（CFL + 谱半径）
   │  assemble_residual(...) -> Residual
   │    flux/hllc(ql, qr, normal, area) → (nf,5)
   │    res.index_add_(0, owner, flux); res.index_add_(0, neighbor, -flux); res /= V
   │  显式：euler/rk4_step；隐式（M3）：LU-SGS / GMRES
   │  正性修正：rho>0, p>0
   └─ 残差范数 → 收敛判据
   ↓
⑦ postprocess
   write_vtu / write_vts（按 interval）
   residual.csv、探针、守恒统计
   ↓
⑧ cli.py 返回退出码（0 收敛 / 非零 未收敛或错误）
```

**唯一允许主机-设备往返的位置**：初始化（①–④）与输出（⑦）。时间步内（⑤）禁止 `.to(device)` / `.cpu()` / `.numpy()`。

## 7. 模块状态表（当前状态）

> **最后核对**：`[freestream]` 输入归一化落地后的工作树。任何「已实现」的表述必须能被 `just check`
> 或实际运行证实；与代码不符时以代码为准，并回来修正本表。

| 模块 | 状态 | 说明 |
|------|------|------|
| 文档与契约 | 进行中 | 本目录 |
| `core/` | **已实现（M0）** | `Runtime`、错误层级、计时；无物理逻辑 |
| `mesh/` 容器与几何度量 | **已实现（M0）** | `Faces`/`Cells`/`BoundaryPatch`、面积/法向/体积、七条几何自检 |
| `mesh/` CGNS 读取 | **已实现（单 zone）** | HDF5/ADF、结构化/非结构、BC patch 读取；**多 zone 合并未支持** |
| `mesh/` 结构化网格生成 | **已实现（M1）** | `build_structured`：1D/2D/3D 均匀网格，内部展开成六面体 |
| `mesh/` 非结构网格 | **已实现（M2）** | `UnstructuredMesh`：混合单元、面几何、度量；69412 单元实跑验证 |
| `solver/` 残差装配 | **已实现（M1/M2）** | HLLC / Roe 面通量 → `index_add_` 散射；可选并入预计算的粘性面通量 |
| `solver/` 通量 | 部分实现（M1） | HLLC、Roe（FDS + Harten 熵修正）、Van Leer（1982 FVS）已实现；Hanel 未实现 |
| `solver/` 重构与限制器 | **已实现（M1/M2）** | 结构化逐轴差分；非结构 GG/LSQ 梯度 + 限幅（`muscl` 须配 SSP） |
| `solver/` 时间推进（显式） | **已实现（M1/M2）** | RK4 / SSP-RK3 + CFL（含扩散限制）、局部步长 |
| `solver/` 边界条件 | **已实现（M1/M2）** | 八种全实现（含 `periodic`、等温壁、`supersonic_outlet`） |
| `solver/` 时间推进（隐式） | **已实现（M3）** | `scheme="euler"`：后向 Euler 伪时间 + 块 LU-SGS；`dual-time` 未实现 |
| `solver/` 线性求解 | 部分（M3 起步） | `sparse.py` · `lusgs.py`（分层双扫 + 5×5 块求解）；`gmres`/`precond` 待做 |
| `solver/` Jacobian | 部分（M3 起步） | 面级 5×5 块 + 块对角（一阶）；与稠密 `jacrev` 对账 `rtol=1e-8` 通过 |
| `solver/` 粘性（NS） | **已实现（M2）** | Sutherland / 常数粘度、应力 + 导热通量、`wall_no_slip`、显式扩散步长 |
| `postprocess/` | 部分实现（M1） | `.vts` / `.vtu` / `series.pvd`、残差 CSV；探针 / 守恒统计未实现 |
| `case/` | **已实现（M1/M2）** | 解析 + 校验 + 网格/初场构建；SI 输入归一化（§5.2）；`[restart]` 未实现 |
| `cli.py` | 部分实现（M1） | `run` / `mesh check` / `mesh info` / `--version`；逐帧 `.vts` 未实现 |
| 加速 | 部分实现（M4 提前） | `cuda` + `float32` 可用并已用于 M2 算例；**无性能基线** |
| 工程配置 | **已创建** | `pyproject.toml` / `justfile` / `pre-commit` / CI（含 `slow` 非阻塞 job） |

> 本表随实现推进更新，是模块状态的**唯一准绳**（AGENTS §1）。
>
> `case/` 的 `[initial]` 支持 `uniform` / `piecewise` / `file`；给 `[freestream]` 时
> 初场 / 边界状态 / `outlet.p` / 壁温 / `t_end` 都按 SI 读入并归一化（CASE_FORMAT §5.2）。

## 8. 演进路线

| 阶段 | 内容 | 验收标准 |
|------|------|----------|
| **M0** | 工程骨架：`pyproject`/`justfile`/CI/pre-commit；`Runtime`；`Faces`/`Conserved` 容器；`test_architecture.py`；1D 标量扩散显式求解 | `just check` 全绿；散射装配单测通过；能输出残差图 |
| **M1** | 1D 可压 Euler：Roe/HLLC/Hanel–Van Leer + MUSCL + 壁面/远场/入口出口 + VTS 输出 | Sod 激波管跑通；对解析解/文献基准的 L2 误差收敛阶达标 |
| **M2** | 非结构 2D 混合单元：面几何、度量、串行装配、VTU/PVD、探针与守恒统计 | 与 1D 同口径；几何自检覆盖退化面与法向反向 |
| **M3** | 隐式：autograd Jacobian、LU-SGS 双扫、GMRES + 预条件、dual-time（BDF1/BDF2） | 收敛历史合理；jacrev vs 解析 Jacobian 自校验通过 |
| **M4** | 加速：GPU f32、`torch.compile`、性能基线与回归门槛 | 精度不破（f32 vs f64 的 L2 差在预期量级）+ 速度提升 ≥5× |

M0 严格不写数值算法——骨架的作用是让 M1 的迭代成本低，不是提前把求解器写一半。

## 9. 扩展点（怎么加新东西）

| 想加什么 | 改哪里 | 不要改哪里 |
|----------|--------|-----------|
| 新通量格式 | `solver/flux/` 新增一个纯函数，签名与 `hllc` 一致；在 `solver/flux/__init__.py` 注册枚举 | `assemble.py` 的散射逻辑 |
| 新限制器 | `solver/limiters.py` 加函数 + 注册 | `reconstruct.py` 的结构 |
| 新边界条件 | `solver/` 对应 BC 模块加 ghost 构造；`mesh/boundary.py` 只加枚举值 | `mesh/` 的几何代码 |
| 新时间格式 | `solver/time/` 加一个实现 `TimeIntegrator` 协议的对象 | `assemble.py` |
| 新线性求解器 | `solver/linalg/` 加实现，与 `gmres` 同签名 | `time/` 的调用点 |
| 新输出格式 | `postprocess/` 加 writer | `solver/` 任何文件 |
| 新算例字段 | `docs/CASE_FORMAT.md` → `case/schema.py` → `case/parse.py` | `solver/` 的数值代码 |

**共同约束**：新增张量必须先登记到 `docs/DATA_MODEL.md`（形状、dtype、单位、不变量），再写代码。

## 10. 已知风险与对应措施

| 风险 | 措施 |
|------|------|
| Python 循环拖垮性能 | 架构层禁止逐单元循环；装配必须走面数组 + `index_add_`；M4 建立性能回归门槛 |
| f32 在细网格上残差停滞 | f32 非默认；后端矩阵测试断言 f32/f64 差异在预期量级，不要求一致 |
| GPU fp64 性能陷阱 | 默认 cpu+f64；GPU 明确以 f32 使用，文档写明消费级显卡 fp64 比例限制 |
| 架构随时间腐化 | `test_architecture.py` 自动校验依赖方向；规则变更须同步测试 |
| 隐式 Jacobian 符号错误 | autograd 为第一实现，解析式作交叉验证（D4） |
| 数值回归被无感知破坏 | 收敛阶 + 守恒 + golden `.npz` 三层测试（见 TESTING.md） |
