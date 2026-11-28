"""core：被所有层依赖的地基，不依赖任何领域模块。

包含 `Runtime`（dtype/device 的唯一来源）、错误层级、计时。
"""

from __future__ import annotations
