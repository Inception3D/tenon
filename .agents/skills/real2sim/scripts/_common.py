"""Shared utilities for the TENON image-to-sim (real2sim) skill CLI scripts.

Pure stdlib + numpy where possible so any Python interpreter can import this cleanly.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

SKILL_DIR = Path(__file__).resolve().parents[1]
REPO_GUESS = SKILL_DIR.parents[2]  # <tenon_repo>/.agents/skills/real2sim -> <tenon_repo>
DEFAULT_CONFIG = SKILL_DIR / "runtime_config.json"
EXAMPLE_CONFIG = SKILL_DIR / "runtime_config.example.json"


def _resolve_repo_path(val: str | None, repo_root: Path) -> str:
    if not val:
        return ""
    p = Path(val).expanduser()
    if p.is_absolute():
        return str(p)
    return str((repo_root / p).resolve())


_LOCAL_TOP_DIRS = frozenset({
    "checkpoints", "configs", "data", "data_toolkit", "datasets", "examples",
    "inference", "outputs", "reprod", "results", "scripts", "tmp", "trellis2", "assets",
})


def is_hf_repo_id(val: str, repo_root: Path | None = None) -> bool:
    """Return True only for plausible HuggingFace IDs ('org/repo' or 'org/repo/ckpts/...'), not local paths."""
    if not val or val.startswith(("/", ".", "~")):
        return False
    parts = [p for p in val.split("/") if p]
    if len(parts) < 2 or parts[0] in _LOCAL_TOP_DIRS:
        return False
    if repo_root is not None and (repo_root / parts[0]).exists():
        return False
    if Path(val).exists():
        return False
    if len(parts) == 2:
        return True
    return parts[2] in ("ckpts", "checkpoints", "models")


def resolve_path_or_hf(val: str, repo_root: Path) -> str:
    """Resolve relative paths against repo_root if they exist locally; otherwise preserve valid HF repo IDs."""
    if not val:
        return ""
    p = Path(val).expanduser()
    if p.is_absolute():
        return str(p)
    cand = (repo_root / p).resolve()
    if cand.exists() or cand.with_suffix(".json").exists() or cand.with_suffix(".safetensors").exists():
        return str(cand)
    if is_hf_repo_id(val, repo_root=repo_root):
        return val
    return str(cand)


def parse_config_arg(argv: list[str] | None = None) -> str | None:
    """Extract `--config PATH` or `--config=PATH` from argv before full argparse / re-exec."""
    args = sys.argv[1:] if argv is None else argv
    for i, a in enumerate(args):
        if a == "--config" and i + 1 < len(args):
            return args[i + 1]
        if a.startswith("--config="):
            return a.split("=", 1)[1]
    return None


def load_runtime_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load runtime_config.json (falling back cleanly to runtime_config.example.json with relative resolution)."""
    if config_path:
        path = Path(config_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Runtime config not found: {path}")
    else:
        env_p = os.environ.get("REAL2SIM_CONFIG")
        if env_p:
            path = Path(env_p).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"REAL2SIM_CONFIG not found: {path}")
        elif DEFAULT_CONFIG.is_file():
            path = DEFAULT_CONFIG
        elif EXAMPLE_CONFIG.is_file():
            path = EXAMPLE_CONFIG
        else:
            raise FileNotFoundError(
                f"Runtime config not found: {DEFAULT_CONFIG} (and missing {EXAMPLE_CONFIG})."
            )

    cfg = json.loads(path.read_text())

    raw_repo = cfg.get("tenon_repo") or "."
    repo_p = Path(raw_repo).expanduser()
    repo_root = repo_p.resolve() if repo_p.is_absolute() else (REPO_GUESS / repo_p).resolve()
    cfg["tenon_repo"] = str(repo_root)

    envs = cfg.setdefault("environments", {})
    tenon_py = envs.get("tenon_python") or sys.executable
    sim_py = envs.get("sim_python") or sys.executable
    envs["tenon_python"] = str(Path(tenon_py).expanduser())
    envs["sim_python"] = str(Path(sim_py).expanduser())
    envs.setdefault("blender_bin", "blender")

    ck = cfg.setdefault("checkpoints", {})
    for k in ("img_ss_ckpt", "img_part_run", "vae_run"):
        if ck.get(k):
            ck[k] = _resolve_repo_path(ck[k], repo_root)
    tex_val = ck.get("texture_pipeline") or "microsoft/TRELLIS.2-4B"
    ck["texture_pipeline"] = resolve_path_or_hf(str(tex_val), repo_root)

    return cfg


def pick_best_gpu() -> str | None:
    """Return GPU index string with the most free VRAM, honoring CUDA_VISIBLE_DEVICES if already set."""
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0].strip()
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        rows = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2:
                rows.append((int(parts[1]), parts[0]))
        if rows:
            rows.sort(reverse=True)
            return rows[0][1]
    except Exception:
        pass
    return None


def clean_runtime_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Subprocess environment for TENON / sim stages (respects user HF_HUB_OFFLINE if set)."""
    env = dict(os.environ)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("OMP_NUM_THREADS", "8")
    env.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    if extra:
        env.update(extra)
    return env


def z_up_to_y_up(pts):
    """TENON internal +Z-up -> exported glTF/OBJ +Y-up: (x, y, z) -> (x, z, -y)."""
    import numpy as np

    a = np.asarray(pts, dtype=np.float64)
    out = np.empty_like(a)
    out[..., 0] = a[..., 0]
    out[..., 1] = a[..., 2]
    out[..., 2] = -a[..., 1]
    return out


def y_up_to_z_up(pts):
    """Exported glTF/OBJ +Y-up -> internal +Z-up: (x, y, z) -> (x, -z, y)."""
    import numpy as np

    a = np.asarray(pts, dtype=np.float64)
    out = np.empty_like(a)
    out[..., 0] = a[..., 0]
    out[..., 1] = -a[..., 2]
    out[..., 2] = a[..., 1]
    return out


def rot_z(yaw_rad: float):
    import numpy as np

    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
