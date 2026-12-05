# pycfd 测试策略

> 状态：M0（策略已定，测试待实现）。
> 相关：[ARCHITECTURE.md](ARCHITECTURE.md) · [DATA_MODEL.md](DATA_MODEL.md) · [AGENTS.md](../AGENTS.md) §7

---

## 1. 原则

**覆盖率不是目标。** CFD 程序的失效模式是「代码全跑到、结果全错的」：符号反了、法向朝里、dt 取错、限制器退化成无限制——每一条都能 100% 覆盖且悄无声息。

因此测试按**能发现哪类错误**排序，而不是按覆盖率排序：

| 优先级 | 类型 | 能发现什么 |
|--------|------|-----------|
| 1 | 收敛阶（error vs h） | 离散、边界处理、度量、装配符号**同时**出错 |
| 2 | 守恒性 | 通量对不上的内部面、边界泄漏、散射丢贡献 |
| 3 | Jacobian 自校验 | 隐式求解器的符号与线性化错误 |
| 4 | 架构约束 | 依赖方向腐化 |
| 5 | 后端矩阵 | f32/f64、cpu/cuda 行为分叉 |
| 6 | 单元测试 | 单点公式错误 |

**「测试通过」的定义**：断言的是物理量或误差阶，不是「没抛异常」。

## 2. 目录与标记

```
tests/
├── data/                        # 测试夹具（已存在）：sod.toml 等被测试直接读取的输入
├── conftest.py                  # （规划）Runtime fixture、临时目录、标记注册
├── test_architecture.py         # import 图约束（不依赖数值代码）
├── unit/                        # （规划）纯函数：通量、限制器、度量
│   ├── test_flux_hllc.py
│   ├── test_flux_roe.py
│   ├── test_limiters.py
│   ├── test_metrics.py
│   └── test_case_validate.py
├── numeric/                     # （规划）需要完整求解流程
│   ├── test_convergence_order.py
│   ├── test_conservation.py
│   ├── test_sod_profile.py
│   └── test_face_orientation.py
├── solver/                      # （规划）隐式与线代（M3）
│   ├── test_jacobian_autograd.py
│   ├── test_lusgs.py
│   └── test_gmres.py
└── backend/                     # （规划）后端矩阵
    ├── test_dtype_parity.py
    └── test_device_parity.py
```

**现状与上图不同**：测试目前是**平铺**的 —— `sod_exact.py` 加 42 个 `test_*.py` 直接在
`tests/` 下，`conftest.py` 与 `unit/` / `numeric/` / `solver/` / `backend/` 分层都尚未落地。

`tests/data/` 放**被测试直接读取的输入夹具**：现有 `sod.toml`（被 `test_sod_e2e.py` 与
`test_gradient.py` 使用）与 `couette_decay.toml`（被 `test_fixture_cases.py` 使用）。
仓库里**没有** `cases/` 目录 —— 算例输入一律放这里，随测试一起走。

注意 `[output].dir` 相对**算例文件所在目录**解析（CASE_FORMAT §4.2），所以夹具里写的是
`../../output/...`：产物落仓库根，不会往 `tests/` 里写。

**下文示例里的 case 文件名是规划占位**（`diffusion1d` / `closed_box` / `channel2d` 等当前
没有对应文件），它们只说明测试该怎么写，不代表这些夹具已经存在。

**pytest 标记**（在 `pyproject.toml` 注册）：

| 标记 | 含义 | CI |
|------|------|-----|
| `slow` | 单次 > 10 s（加密网格、长跑） | 独立 job，PR 不阻塞 |
| `gpu` | 需要 CUDA | 有 GPU 的 job；初期可 `continue-on-error` |
| `f32` | 只在 float32 下有意义的用例 | 后端矩阵覆盖 |
| `golden` | 依赖 `testdata/golden/*.npz` | 常规 job |

默认 `pytest` 跳过 `slow` 与 `gpu`（`addopts = "-m 'not slow and not gpu'"`），完整跑用 `pytest -m ""`。

## 3. 收敛阶测试（最高价值）

### 3.1 范式

造一个**解析解已知**的问题，在网格序列上求 L2 误差，断言观测阶数接近理论阶数。

```python
# tests/numeric/test_convergence_order.py
import math
import pytest
import torch
from pycfd.core import Runtime
from pycfd.case import load_case
from pycfd.solver import run

@pytest.mark.parametrize("n", [50, 100, 200, 400])
def test_scalar_diffusion_second_order(n, tmp_path):
    """一维标量扩散：解析解 sin(pi x) * exp(-pi^2 * nu * t)，理论阶 2。"""
    errors = {}

    for nx in [50, 100, 200, 400]:
        case = load_case("tests/data/diffusion1d.toml")
        case = case.with_mesh(nx=nx)
        result = run(case, runtime=Runtime(torch.float64, torch.device("cpu")))

        analytic = exact_solution(result.mesh.cells.center[:, 0], result.time)
        l2 = torch.sqrt(
            torch.mean((result.conserved.q[:, 0] - analytic) ** 2)
        ).item()
        errors[nx] = l2

    # 观测阶数：log2(e_h / e_{h/2})
    orders = [math.log2(errors[a] / errors[b]) for a, b in zip([50, 100, 200], [100, 200, 400])]

    for p in orders:
        assert p == pytest.approx(2.0, abs=0.2), f"观测阶数 {orders}，期望 2.0±0.2"
```

### 3.2 要求

- **网格数至少 3 个层级**，否则无法算观测阶。
- **容差 `abs=0.2`**：低于 0.1 会因网格噪声频繁假失败；高于 0.3 则测不出「用了一阶格式」这类错误。
- **禁止**对固定网格断言「误差 < 某值」——那只验证了一次实现巧合，网格一改就失效。
- 每个离散格式一套收敛阶用例：一阶迎风应给 1，MUSCL 应给 2。

## 4. 守恒性测试

**命题**：封闭域、无粘、全壁面边界时，总质量/动量/能量对时间不变。

```python
# tests/numeric/test_conservation.py
def test_closed_domain_conserves_mass():
    """封闭方形域，全壁面，推进 200 步，总质量相对漂移 < 1e-12（f64）。"""
    case = load_case("tests/data/closed_box.toml")     # 四壁 wall，初场非均匀
    result = run(case, runtime=Runtime(torch.float64, torch.device("cpu")))

    mass_0 = (result.conserved.q[:, 0] * result.conserved.volume).sum()
    # 重算一遍并在内部比较
    drift = abs(result.total_mass_history[0] - result.total_mass_history[-1]) / mass_0
    assert drift < 1e-12, f"质量相对漂移 {drift:.3e} 超限"
```

**要点**：

- 阈值为 **1e-12 相对量**（f64 下通量成对抵消应精确到舍入误差）。若只能过 1e-6，说明边界或散射有真实泄漏，不能靠放宽阈值掩盖。
- **必须同时测三个守恒量**。动量/能量对边界更敏感，常先暴露问题。
- 该测试对 `index_add_` 的 `neighbor == -1` 掩码错误极度敏感，是装配逻辑的守门员。

**实现**：`tests/test_conservation.py`。四壁 `wall` 版测质量与能量；
全 `periodic` 版测三量（动量在壁面版不守恒，见该文件模块文档）。

## 5. Jacobian 自校验（M3）

```python
# tests/solver/test_jacobian_autograd.py
def test_jacobian_matches_finite_difference():
    """autograd 块对角 Jacobian 与中心差分一致。"""
    rt = Runtime(torch.float64, torch.device("cpu"))
    state = make_small_state(rt, nc=16)
    J_auto = cell_jacobians(residual_fn, state.q, rt)          # (nc, 5, 5)

    eps = 1e-6
    for j in range(5):
        dq = torch.zeros_like(state.q); dq[:, j] = eps
        r_plus = residual_fn(state.q + dq)
        r_minus = residual_fn(state.q - dq)
        fd = (r_plus - r_minus) / (2 * eps)                    # (nc, 5)
        torch.testing.assert_close(J_auto[:, :, j], fd, rtol=1e-6, atol=1e-9)
```

**要点**：

- 差分容差在 f64 + `eps=1e-6` 下约 1e-6；不要追求 1e-12（截断误差与舍入误差的平衡点决定）。
- 若某个算子不可微（含 `abs`、`max`、条件分支），必须写清软化了什么（如 `sqrt(x^2 + eps)`），并在测试中断言软化不影响结果。
- f32 下同样的测试容差放宽到 1e-3，且标记 `@pytest.mark.f32`。

## 6. 架构约束测试

```python
# tests/test_architecture.py（核心思路）
import ast, pathlib

ROOT = pathlib.Path(__file__).parent.parent / "src" / "pycfd"

def imported_modules(py_file: pathlib.Path) -> set[str]:
    """解析绝对 import 里的 pycfd.* 路径。"""
    tree = ast.parse(py_file.read_text(encoding="utf-8"))
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("pycfd"):
            out.add(node.module)
        elif isinstance(node, ast.Import):
            out.update(a.name for a in node.names if a.name.startswith("pycfd"))
    return out

FORBIDDEN = {
    "mesh": {"pycfd.solver", "pycfd.case", "pycfd.postprocess", "pycfd.cli"},
    "core": {"pycfd.mesh", "pycfd.solver", "pycfd.case", "pycfd.postprocess", "pycfd.cli"},
    "postprocess": {"pycfd.solver.assemble", "pycfd.solver.time", "pycfd.solver.linalg"},
}

def test_no_reverse_dependency():
    violations = []
    for py_file in ROOT.rglob("*.py"):
        parts = py_file.relative_to(ROOT).parts
        if not parts: continue
        pkg = parts[0]
        banned = FORBIDDEN.get(pkg, set())
        for mod in imported_modules(py_file):
            if any(mod == b or mod.startswith(b + ".") for b in banned):
                violations.append(f"{py_file.relative_to(ROOT)}: {mod}")
    assert not violations, "逆向依赖：\n" + "\n".join(violations)

def test_solver_has_no_numpy():
    """数值路径必须走 torch，否则 dtype/device 契约失效。"""
    violations = [
        str(f.relative_to(ROOT))
        for f in (ROOT / "solver").rglob("*.py")
        if any(m == "numpy" or m.startswith("numpy.") for m in imported_modules(f))
    ]
    assert not violations, f"solver/ 内出现 numpy：{violations}"
```

**要点**：

- 相对 import（`from ..solver import x`）需先解析成绝对路径再比对；上面的最小实现只处理绝对 import，落地时必须补齐（用 `importlib.util.resolve_name`）。
- 新增分层规则 → 同时改 `FORBIDDEN` 与本文件的用例。**这是硬性同步义务**（AGENTS.md §6）。

## 7. 后端矩阵

| 用例 | 断言 |
|------|------|
| `float32` vs `float64`（同算例、同网格） | 场量的相对 L2 差 `< 1e-3`（不要求相等） |
| `cuda` vs `cpu`（同 dtype） | 相对 L2 差 `< 1e-10`（f64）或 `< 1e-5`（f32） |
| `cuda + f64` | 能跑通且与 cpu-f64 一致；**不评估**性能 |

**为什么 f32 不要求与 f64 相等**：f32 在细网格上残差会停滞，这是浮点精度而非实现错误。断言「在预期量级内」才能区分「精度限制」与「实现 bug」。

**GPU 测试的 CI 现实**：CI 若无 GPU 则整个目录被跳过。本地必须至少手工跑过一次，且结果记录在 `CHANGELOG.md`（AGENTS.md §2.4 要求不得只在注释里声称支持）。

## 8. golden 数据约定

| 项 | 规定 |
|----|------|
| 格式 | `.npz`（`numpy.savez_compressed`），**不用 JSON** |
| 内容 | `q` 形状 `(n_cells, 5)`、`x` 坐标、`meta`（`{"nx":..., "cfl":..., "flux":"hllc", "dtype":"float64"}`） |
| 位置 | `testdata/golden/<case>_<flux>_<order>.npz` |
| 生成 | 由 `scripts/regen_golden.py` 生成，**脚本与数据同 commit** |
| 比对 | `rtol=1e-10, atol=0`（f64）；使用 `torch.testing.assert_close` |
| 更新 | **必须人工确认**（AGENTS.md §4.5）。提交说明须写明「为何旧结果不再正确」 |

`meta` 是必需的：没有配置记录的 golden 数据在半年后无法判断是否仍可比。

## 9. CI 矩阵

| job | 内容 | 阻塞合并 |
|-----|------|----------|
| `check` | `just ci`（lint → complexity → type → secrets → lint-docs → test） | 是 |
| `matrix` | py3.12 / py3.13，CPU + f64：`just test` | 是 |
| `slow` | `just test-slow`（加密网格、长跑） | 否（PR 提示，主干阻塞） |
| `gpu` | `just test-gpu`；先探测 CUDA，无设备则跳过 | 否（初期），稳定后转阻塞 |
| `audit` | `pip-audit --skip-editable` | **是**（不设 `continue-on-error`） |

workflow 定义在 `.github/workflows/ci.yml`，各 job 只调用 `just` 配方，不内联命令。

`audit` 特意设为阻塞：依赖漏洞应在合并前暴露，而不是留一条「反正不拦」的绿灯。

## 10. 本地命令

```bash
just test            # pytest -q（跳过 slow/gpu）
just test-all        # pytest -m ""      全量
just test-slow       # 只跑 slow 标记
just test-gpu        # 只跑 gpu 标记（需 CUDA）
just type-changed    # 只查改动文件（相对 origin/main），秒级；无改动时退回全量
just check           # fmt + lint + complexity + secrets + lint-docs + test + type（不阻塞）
just ci              # 同 check 但**不跑 fmt**（只读，CI 调用这个）+ type **阻塞**
```

**提交前必跑 `just check`**。CI 与本地命令必须同源（`justfile` 是唯一真源，CI 调用 `just`），
避免「本地过 CI 不过」。

**唯一的不对称是 `type`**：全仓 basedpyright 要 60–100s，改一两个文件时性价比太低，所以
`check` 里它**不阻塞**（失败会打印，但不中断）；`ci` 里仍然阻塞。代价与补偿：

- 代价：本地一次 `just check` 可能在 type 有错时仍返回 0。真正的门禁在 CI（`.github/
  workflows/ci.yml` 的 `check` job 调 `just ci`）。
- 补偿：改完一两个文件先跑 `just type-changed`（实测 6 个文件 1.2s，全量约 90s）；
  动了容器形状、协议或公共签名这类**跨文件影响**时，提交前应再跑一次完整的 `just type`。

## 11. 性能测试（M4）

- 基线场景：`tests/data/channel2d.toml`，固定 `max_steps=500`，记录 wall time 与每步 ms。
- 记录维度：`device`、`dtype`、`n_cells`、`n_faces`、torch 版本。
- 回归门槛：主干相对基线 **> 1.3× 变慢** 即失败。
- **禁止**只报「变快了」；必须附上述维度，否则结论不成立（AGENTS.md §7）。
