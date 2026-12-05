# pycfd 质量门禁。本地命令与 CI 同源：提交前必跑 `just check`。
set shell := ["bash", "-uc"]

# 解释器优先级：$PYCFD_PYTHON → ./.venv → 本机既有 torch 环境（CONTRIBUTING.md §1.2）→ python3。
# 注意：非交互式 shell 里 `python` 不在 PATH，故这里不依赖 shell 激活脚本。
PYTHON := `bash -c 'for c in "${PYCFD_PYTHON:-}" .venv/bin/python /home/gzz/soft/venv/myenv/bin/python; do if [ -n "$c" ] && [ -x "$c" ]; then printf %s "$c"; exit 0; fi; done; printf %s python3'`

default:
    @just --list

# 格式化并自动修复可修复的 lint 问题
fmt:
    {{PYTHON}} -m ruff format src tests
    {{PYTHON}} -m ruff check --fix src tests

# 只读检查：格式 + lint
lint:
    {{PYTHON}} -m ruff check src tests
    {{PYTHON}} -m ruff format --check src tests

# 静态类型检查
# --pythonpath 必须显式传：basedpyright 自行探测解释器时会看不到 venv 里的 pytest 等包。
type:
    {{PYTHON}} -m basedpyright --pythonpath {{PYTHON}} src tests

# 单元 / 数值 / 架构测试
test:
    {{PYTHON}} -m pytest -q

# 全量测试（含 slow / gpu 标记），用于本地跑完整矩阵
test-all:
    {{PYTHON}} -m pytest -m ""

# 只跑 slow 标记（CI 的 slow job 调用它；无匹配用例时 pytest 退出码为 5）
test-slow:
    {{PYTHON}} -m pytest -q -m "slow"

# 只跑 gpu 标记（需 CUDA；CI 的 gpu job 会先探测设备再决定是否调用）
test-gpu:
    {{PYTHON}} -m pytest -q -m "gpu"

# 圈复杂度 / 函数长度 / 参数个数（lizard）
complexity:
    # 阈值与 AGENTS.md §2.3 的「禁止逐单元循环」互补：lizard 管函数粒度，架构测试管方向。
    # 走 `{{PYTHON}} -m` 而非裸 `lizard`：CI 里裸命令不一定在 PATH。
    {{PYTHON}} -m lizard -C 15 -L 100 -a 6 src tests

# 密钥扫描。基线文件不存在时先执行：just secrets-baseline
secrets:
    {{PYTHON}} -m detect_secrets.pre_commit_hook --baseline .secrets.baseline

# 首次使用或审计通过后重建密钥基线
secrets-baseline:
    {{PYTHON}} -m detect_secrets scan --baseline .secrets.baseline > .secrets.baseline.new
    @mv .secrets.baseline.new .secrets.baseline
    @echo "已重建 .secrets.baseline"

# Markdown 行宽（≤120 显示列，按东亚宽字符算 2 列）。历史超长行走基线豁免。
lint-docs:
    {{PYTHON}} tools/check_markdown_width.py .

# 重写文档行宽基线（仅在有意接受当前超长行时运行）
docs-baseline:
    {{PYTHON}} tools/check_markdown_width.py --write-baseline .

# 提交前必跑（含 fmt，会就地改写工作区文件）。
#
# 类型检查在这里**不阻塞**：全仓 basedpyright 要 60–100s，改一两个文件时性价比太低。
# 「不阻塞」不等于「不跑」—— 失败会打印出来，只是不中断后续步骤。真正的门禁在 CI：
# `ci` 配方里的 `type` 仍然阻塞。想只查本次改动，用 `just type-changed`（秒级）。
check: fmt lint complexity secrets lint-docs test
    -just type

# 只对本次改动（相对 origin/main）的 .py 做类型检查 —— 秒级反馈。
# 没有改动时**退回全量**：否则「什么都不查」等于没有门禁。
# 注意它只查改动文件，**看不到跨文件影响**（改了容器形状、别处类型漂移）；
# 提交前若不放心，跑一次完整的 `just type`。
type-changed:
    #!/usr/bin/env bash
    set -euo pipefail
    changed=$(git diff --name-only --diff-filter=d origin/main -- '*.py' || true)
    if [ -z "$changed" ]; then
        echo "无改动文件，退回全量类型检查"
        {{PYTHON}} -m basedpyright --pythonpath {{PYTHON}} src tests
    else
        echo "只查改动：$(echo "$changed" | tr '\n' ' ')"
        {{PYTHON}} -m basedpyright --pythonpath {{PYTHON}} $changed
    fi

# CI 专用：与 check 同源，但只做只读校验（不跑 fmt）；type **阻塞**
ci: lint complexity type secrets lint-docs test

