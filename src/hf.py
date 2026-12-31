"""HuggingFace 模型缓存与镜像的统一设置。

必须在 import sentence_transformers / huggingface_hub 之前 import 本模块：
huggingface_hub 在 import 时就把 HF_HOME 读进常量，之后再改环境变量不生效。

缓存落在项目内 models/hf（已 gitignore），删项目即删干净，不污染用户全局缓存。
国内直连 huggingface.co 基本拉不动，走 hf-mirror.com。
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", str(ROOT / "models" / "hf"))
