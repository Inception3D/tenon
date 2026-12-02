"""Re-export fast_obj_io from inference.fast_obj_io (canonical location)."""
import sys
from pathlib import Path
_REPO = str(Path(__file__).resolve().parents[1])
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
from inference.fast_obj_io import *  # noqa: F401,F403
from inference.fast_obj_io import _load  # noqa: F401
