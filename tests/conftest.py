"""pytest 入口：把仓库根目录放进 sys.path，便于直接 import backend。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
