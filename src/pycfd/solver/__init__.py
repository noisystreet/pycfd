"""solver：状态容器、EOS、通量、重构、残差装配、时间推进、线代、Jacobian。

数值路径必须走 torch；不得 import numpy（见 AGENTS.md §2.3）。
"""

from __future__ import annotations
