"""Shared utilities for the TENON image-to-sim (real2sim) skill CLI scripts.

Pure stdlib + numpy where possible so any Python interpreter can import this cleanly.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
ALLOWED_MODES = frozenset({"object-image", "aha3d-scene"})


def validate_safe_name(raw: Any, kind: str = "name") -> str:
    """Reject empty names, '.', '..', path separators, and XML-unsafe characters."""
    name = str(raw).strip()
    if name in ("", ".", "..") or not _SAFE_NAME_RE.match(name) or ".." in name:
        raise ValueError(f"Unsafe {kind}: {raw!r} (use letters, digits, '_', '-', '.')")
    return name


def validate_mode_contract(
    manifest: dict,
    scene_meta: dict | None,
    tr: dict,
    obj: dict,
    reg: dict | None = None,
) -> str:
    """Strictly validate mode consistency across manifest, scene_meta, transform, and optional registration."""
    m_mode = manifest.get("mode")
    t_mode = tr.get("mode")
    s_mode = scene_meta.get("mode") if scene_meta else None
    if m_mode not in ALLOWED_MODES:
        raise ValueError(f"Unsupported manifest mode {m_mode!r}; expected one of {sorted(ALLOWED_MODES)}")
    if t_mode != m_mode:
        raise ValueError(f"Contradictory modes for {obj.get('name')!r}: manifest={m_mode!r}, transform={t_mode!r}")
    if s_mode is not None and s_mode != m_mode:
        raise ValueError(f"Contradictory modes for {obj.get('name')!r}: manifest={m_mode!r}, scene_meta={s_mode!r}")

    proxy_p = obj.get("proxy_surface_npz") or tr.get("proxy_surface_npz")
    if m_mode == "object-image":
        if proxy_p:
            raise ValueError(f"object-image entry {obj.get('name')!r} must not specify proxy_surface_npz ({proxy_p!r})")
        if reg is not None and reg.get("registration_mode") != "image_only":
            raise ValueError(
                f"object-image entry {obj.get('name')!r} has incompatible registration_mode={reg.get('registration_mode')!r}"
            )
    else:
        if not proxy_p or not Path(proxy_p).is_file():
            raise FileNotFoundError(f"Missing proxy_surface_npz for aha3d-scene entry {obj.get('name')!r}: {proxy_p!r}")
        if reg is not None and reg.get("registration_mode") != "aha3d_proxy_icp":
            raise ValueError(
                f"aha3d-scene entry {obj.get('name')!r} has incompatible registration_mode={reg.get('registration_mode')!r}"
            )
    return m_mode


def check_placement_consistency(reg: dict, spec: dict, name: str, binfo: dict | None = None) -> tuple[float, list[float], float, float]:
    """Validate that registration.json, joint_spec.json, and optional build_info.json agree on placement & scale."""
    for req_k in ("scale_m_per_unit", "translation_room", "yaw_deg", "support_z"):
        if reg.get(req_k) is None:
            raise ValueError(f"{name}: registration.json missing required field {req_k!r}")
    s_reg = float(reg["scale_m_per_unit"])
    t_reg = [float(x) for x in reg["translation_room"]]
    yaw_reg = float(reg["yaw_deg"])
    sup_z = float(reg["support_z"])
    if len(t_reg) != 3 or not all(math.isfinite(x) for x in [s_reg, yaw_reg, sup_z, *t_reg]) or s_reg <= 0.0:
        raise ValueError(f"{name}: invalid numeric placement in registration.json")

    wp = spec.get("world_placement")
    if not isinstance(wp, dict) or wp.get("translation_room") is None or wp.get("yaw_deg") is None or spec.get("scale") is None:
        raise ValueError(f"{name}: joint_spec.json missing scale or world_placement (re-run Stage 3)")
    s_spec = float(spec["scale"])
    t_spec = [float(x) for x in wp["translation_room"]]
    yaw_spec = float(wp["yaw_deg"])
    if len(t_spec) != 3 or not all(math.isfinite(x) for x in [s_spec, yaw_spec, *t_spec]):
        raise ValueError(f"{name}: invalid numeric placement in joint_spec.json")

    if abs(s_spec - s_reg) > 1e-3:
        raise ValueError(f"{name}: scale mismatch between joint_spec.json ({s_spec}) and registration.json ({s_reg})")
    if max(abs(a - b) for a, b in zip(t_spec, t_reg)) > 1e-3:
        raise ValueError(f"{name}: translation_room mismatch between joint_spec.json ({t_spec}) and registration.json ({t_reg})")
    dyaw = abs(((yaw_spec - yaw_reg + 180.0) % 360.0) - 180.0)
    if dyaw > 0.15:
        raise ValueError(f"{name}: yaw_deg mismatch between joint_spec.json ({yaw_spec}) and registration.json ({yaw_reg})")

    if binfo is not None:
        tf = binfo.get("transform") or {}
        if tf.get("scale") is None or tf.get("t") is None or len(tf["t"]) != 3:
            raise ValueError(f"{name}: sim/build_info.json missing transform.scale or transform.t")
        s_bi = float(tf["scale"])
        if abs(s_bi - s_reg) > 1e-3:
            raise ValueError(f"{name}: stale compiled sim/build_info.json scale ({s_bi}) vs registration.json ({s_reg}); re-run Stage 4")

    return s_reg, t_reg, yaw_reg, sup_z


def maybe_reexec_python(
    target_python: str | Path,
    env_guard: str,
    extra_env: dict[str, str] | None = None,
) -> None:
    """Re-exec into target_python WITHOUT dereferencing venv symlinks (preserves pyvenv.cfg/site-packages!)."""
    if os.environ.get(env_guard) == "1":
        return
    if not target_python:
        os.environ[env_guard] = "1"
        return
    target_abs = os.path.abspath(os.path.expanduser(str(target_python)))
    cur_abs = os.path.abspath(sys.executable)
    if os.path.isfile(target_abs) and os.path.normpath(cur_abs) != os.path.normpath(target_abs):
        env_updates = {env_guard: "1"}
        if extra_env:
            env_updates.update(extra_env)
        env = clean_runtime_env(env_updates)
        os.execvpe(target_abs, [target_abs, *sys.argv], env)
    os.environ[env_guard] = "1"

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

    if cfg.get("aha3d_repo"):
        cfg["aha3d_repo"] = _resolve_repo_path(cfg["aha3d_repo"], repo_root)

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
