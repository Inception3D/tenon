"""Shared helpers for the part-count latency sweep (reprod/timing_sweep/).

Stdlib-only at import time; torch is imported lazily inside the GPU helpers.
"""

from __future__ import annotations

import json
import hashlib
import os
import platform
import signal
import socket
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_ROOT = REPO_ROOT / "reprod"
DATASETS_ROOT = EVAL_ROOT / "datasets"
IDS_FILE = EVAL_ROOT / "splits" / "generation_406_ids.txt"
RENDER_DIRECTORY = "renders_cond_singleview_rgb"
DEFAULT_OUTPUT_ROOT = EVAL_ROOT / "results_gen" / "timing_sweep"
SELECTION_NAME = "selected_images.json"

PYTHONS = {
    "ours": Path(sys.executable),
}

GIB = float(2**30)
DEFAULT_KS = (2, 4, 6, 8, 10, 12, 14, 16)  # 16 = PartCrafter's released maximum
DEFAULT_IMAGE_TIMEOUT = 1800.0

# Worker exit codes understood by the launcher.
EXIT_RELAUNCH = 75  # CUDA context unusable (device-side assert, ...): restart for the remaining images
# Per-image statuses that are final (never re-run on resume).  "error" is retried on resume.
TERMINAL = ("success", "oom", "timeout", "crash", "unsupported")
ACCEPTED_UNIT_STATUSES = ("complete", "complete_with_errors", "oom", "no_success", "unsupported")
_OOM_PATTERNS = ("out of memory", "outofmemoryerror", "cublas_status_alloc_failed",
                 "cudaerrormemoryallocation", "failed to allocate")
_FATAL_PATTERNS = ("device-side assert", "illegal memory access", "unspecified launch failure",
                   "cublas_status_execution_failed", "misaligned address", "illegal instruction",
                   "cuda error: an illegal")


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def atomic_json(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def measurement_code_hash(method: str) -> str:
    """Fingerprint the timing implementation so edited workers cannot resume older measurements."""
    sources = [Path(__file__), Path(__file__).with_name(f"time_{method}.py")]
    if method == "ours":
        sources += [Path(__file__).with_name("ours_readout.py")]
        sources += [REPO_ROOT / "reprod" / name for name in (
            "infer_partflow_testset.py", "remesh_geometry_like_example.py", "readout_voxel.py",
            "readout_variants.py", "clean_face_labels.py")]
        sources += [REPO_ROOT / "agglo_cluster_custom" / name for name in ("__init__.py", "ward.cpp")]
    sources += [REPO_ROOT / "reprod/generation_common.py"]
    digest = hashlib.sha256()
    for path in sources:
        digest.update(str(path.relative_to(REPO_ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def load_selection(path: Path) -> dict:
    selection = read_json(path)
    for key in ("warmup", "images"):
        if key not in selection:
            raise ValueError(f"{path}: selection has no {key!r}")
    if not selection["images"]:
        raise ValueError(f"{path}: empty image list")
    ids = [selection["warmup"]["id"]] + [item["id"] for item in selection["images"]]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate ids (the warm-up must not be a measured image)")
    return selection


def ordered_items(selection: dict) -> list[dict]:
    """Warm-up first, then the measured images in selection order."""
    return [dict(selection["warmup"], warmup=True)] + [
        dict(item, warmup=False) for item in selection["images"]
    ]


def host_info() -> dict:
    try:
        load = os.getloadavg()
    except OSError:
        load = None
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "loadavg_1_5_15": load,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER"),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "time": now(),
    }


def cuda_info() -> dict:
    import torch

    info = {"torch": torch.__version__, "torch_cuda": torch.version.cuda}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        uuid = getattr(props, "uuid", None)
        info.update(
            device_name=props.name,
            device_total_gb=props.total_memory / GIB,
            device_uuid=None if uuid is None else str(uuid),
            device_count=torch.cuda.device_count(),
        )
    return info


class MemoryProbe:
    """Per-image (or per-stage) peak GPU memory.

    * ``alloc``  -- torch.cuda.max_memory_allocated() since the last ``begin()`` (the caching
      allocator's view: tensors only, model weights included because they stay resident).
    * ``device`` -- optional background sampler of device-wide used memory
      (``torch.cuda.mem_get_info``: total - free), which also sees CUDA-context memory, the
      allocator cache, and allocations made outside torch's allocator (cumesh, spconv, ...).
      It is a sampled maximum, so very short spikes can be missed.  The GPU is verified idle by
      the launcher, so other processes do not contribute.
    """

    def __init__(self, poll_seconds: float | None = 0.05):
        self.poll_seconds = poll_seconds
        self._lock = threading.Lock()
        self._device_peak = 0
        self._stop = threading.Event()
        self._thread = None
        self.active_key = None
        self.baseline_alloc = 0
        self.results: dict[str, dict] = {}

    # --- device sampler -------------------------------------------------------------------
    def _used(self) -> int:
        import torch

        free, total = torch.cuda.mem_get_info(0)
        return int(total - free)

    def _loop(self) -> None:
        while not self._stop.wait(self.poll_seconds):
            try:
                used = self._used()
            except Exception:  # never let the sampler kill a measurement
                continue
            with self._lock:
                if used > self._device_peak:
                    self._device_peak = used

    def start(self) -> None:
        if self.poll_seconds and self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="mem-probe", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    # --- measurement windows --------------------------------------------------------------
    def reset(self) -> None:
        import torch

        torch.cuda.reset_peak_memory_stats()
        self.baseline_alloc = torch.cuda.memory_allocated()
        if self._thread is not None:
            used = self._used()
            with self._lock:
                self._device_peak = used

    def read(self) -> dict:
        import torch

        out = {
            "peak_alloc_gb": torch.cuda.max_memory_allocated() / GIB,
            "peak_reserved_gb": torch.cuda.max_memory_reserved() / GIB,
            "baseline_alloc_gb": self.baseline_alloc / GIB,
        }
        if self._thread is not None:
            with self._lock:
                out["peak_device_used_gb"] = max(self._device_peak, self._used()) / GIB
        return out

    def begin(self, key: str) -> None:
        self.start()
        self.active_key = key
        self.reset()

    def end(self) -> None:
        if self.active_key is None:
            return
        self.results[self.active_key] = self.read()
        self.active_key = None


class StageTimer:
    """torch.cuda.synchronize()-bracketed wall-clock stages (plus optional per-stage peaks)."""

    def __init__(self, probe: MemoryProbe | None = None, cuda: bool = True):
        self.seconds: dict[str, float] = {}
        self.memory: dict[str, dict] = {}
        self.probe = probe
        self.cuda = cuda

    def _sync(self) -> None:
        if self.cuda:
            import torch

            torch.cuda.synchronize()

    def run(self, name: str, fn, *args, **kwargs):
        if self.probe is not None:
            self.probe.reset()
        self._sync()
        started = time.perf_counter()
        result = fn(*args, **kwargs)
        self._sync()
        self.seconds[name] = self.seconds.get(name, 0.0) + time.perf_counter() - started
        if self.probe is not None:
            self.memory[name] = self.probe.read()
        return result


# ------------------------------------------------------------------------------------------
# failure handling: OOM / timeout / fatal CUDA errors, per image
# ------------------------------------------------------------------------------------------

class ImageTimeout(Exception):
    """Raised by the SIGALRM soft deadline inside the main thread."""


def classify_error(error) -> str:
    """'oom' | 'timeout' | 'crash' (CUDA context unusable -> relaunch) | 'error'."""
    text = (f"{type(error).__name__}: {error}" if isinstance(error, BaseException) else str(error)).lower()
    if isinstance(error, ImageTimeout) or "imagetimeout" in text:
        return "timeout"
    try:
        import torch

        if isinstance(error, torch.cuda.OutOfMemoryError):
            return "oom"
    except Exception:  # noqa: BLE001 -- torch absent or too old: fall back to the message
        pass
    if any(p in text for p in _OOM_PATTERNS):
        return "oom"
    if any(p in text for p in _FATAL_PATTERNS):
        return "crash"
    return "error"


def arm_deadline(seconds: float | None) -> None:
    """Soft per-image timeout: SIGALRM raises ImageTimeout at the next Python bytecode.  It cannot
    interrupt a long C/C++/CUDA call; the launcher's heartbeat watchdog (timeout + grace) kills
    the worker in that case."""
    if not seconds:
        return

    def handler(_signum, _frame):
        raise ImageTimeout(f"per-image timeout of {seconds:.0f} s exceeded")

    signal.signal(signal.SIGALRM, handler)
    signal.setitimer(signal.ITIMER_REAL, float(seconds))


def disarm_deadline() -> None:
    signal.setitimer(signal.ITIMER_REAL, 0)


def free_cuda() -> None:
    """gc + empty_cache, tolerant of a broken CUDA context."""
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def sidecar(output: Path, name: str) -> Path:
    output = Path(output)
    return output.with_name(f"{output.stem}.{name}.json")


def unit_status(measured: list[dict]) -> str:
    statuses = [r.get("status") for r in measured]
    if statuses and all(s == "success" for s in statuses):
        return "complete"
    if statuses and all(s == "unsupported" for s in statuses):
        return "unsupported"
    if not any(s == "success" for s in statuses):
        return "oom" if statuses and all(s == "oom" for s in statuses) else "no_success"
    return "complete_with_errors"


class UnitStore:
    """Per-unit results JSON, resumable per image.

    * Images whose status is in TERMINAL are kept from a compatible previous launch (same
      selection, method, K/ks, settings and timing implementation) and not re-run; 'error' images are retried.
    * <unit>.forced.json is written by the launcher when it had to kill/lose the worker on an
      image (hard timeout, process crash); those images are recorded with that status.
    * <unit>.heartbeat.json says which image the worker is on and since when (watchdog input).
    * The warm-up runs first in every launch (discarded).  If the warm-up itself was forced, the
      launch has no warm-up and its measured records are flagged cold_start.
    """

    def __init__(self, output: Path, method: str, selection: dict, *, K: int | None = None,
                 ks: list[int] | None = None, settings_key: str = "", meta: dict | None = None):
        self.output = Path(output)
        self.heartbeat_path = sidecar(self.output, "heartbeat")
        self.forced_path = sidecar(self.output, "forced")
        self.items = ordered_items(selection)
        self.ids = [item["id"] for item in self.items]
        self.warmup_id = self.ids[0]
        self.identity = {"method": method, "K": K, "ks": list(ks) if ks else None,
                         "measurement_code_sha256": measurement_code_hash(method),
                         "settings_key": settings_key, "selection_ids": self.ids}
        previous = None
        if self.output.is_file():
            try:
                previous = read_json(self.output)
            except (OSError, ValueError):
                previous = None
        compatible = previous is not None and all(previous.get(k) == v for k, v in self.identity.items())
        if compatible and meta and "settings" in meta:
            previous_settings = previous.get("settings", {})
            runtime_fields = {"slat_sampler_extra", "ss_checkpoint_resolved", "ss_models"}
            compatible = ({key: value for key, value in previous_settings.items() if key not in runtime_fields}
                          == meta["settings"])
        self.records = {item["id"]: self._base(item) for item in self.items}
        launches = []
        if compatible:
            launches = previous.get("launches", [])
            for record in previous.get("images", []):
                if record.get("status") in TERMINAL and record.get("id") in self.records:
                    self.records[record["id"]] = record
            forced = read_json(self.forced_path) if self.forced_path.is_file() else {}
            for image_id, entry in forced.items():
                record = self.records.get(image_id)
                if record is not None and record.get("status") not in TERMINAL:
                    record.update(status=entry["status"], error=entry.get("detail"), forced_by_launcher=True)
        elif self.forced_path.exists():
            self.forced_path.unlink()  # stale: from a run with other settings or images
        self.launch = len(launches) + 1
        self.cold = (self.records[self.warmup_id].get("forced_by_launcher", False))
        self.meta = {**(meta or {}), "launches": launches + [{"launch": self.launch, "pid": os.getpid(),
                                                              "started_at": now(), "host": host_info()}]}
        self.extra: dict[str, Any] = {}

    @staticmethod
    def _base(item: dict) -> dict:
        record = {k: item[k] for k in ("id", "dataset", "uid", "image_path", "gt_num_parts", "warmup")}
        record["status"] = "pending"
        return record

    def todo(self) -> list[dict]:
        out = []
        for item in self.items:
            record = self.records[item["id"]]
            if item["warmup"]:
                if not record.get("forced_by_launcher"):
                    self.records[item["id"]] = self._base(item)  # re-run every launch
                    out.append(item)
            elif record.get("status") not in TERMINAL:
                out.append(item)
        if not any(not item["warmup"] for item in out):
            return []  # every measured image is final: nothing to warm up for
        return out

    def start_record(self, image_id: str) -> dict:
        item = next(i for i in self.items if i["id"] == image_id)
        record = self._base(item)
        record.update(launch=self.launch, cold_start=self.cold and not item["warmup"])
        self.records[image_id] = record
        return record

    def fail(self, record: dict, error: BaseException, stage: str | None = None) -> str:
        kind = classify_error(error)
        record.update(status=kind, error=f"{type(error).__name__}: {error}"[:2000],
                      traceback=traceback.format_exc()[-6000:])
        if stage:
            record["error_stage"] = stage
        print(f"  [{kind}] {record['id']}{f' ({stage})' if stage else ''}: {record['error'][:300]}", flush=True)
        return kind

    def beat(self, image_id: str | None, phase: str = "", timeout: float | None = None) -> None:
        atomic_json(self.heartbeat_path, {"id": image_id, "phase": phase, "pid": os.getpid(),
                                          "started_unix": time.time(), "timeout_s": timeout})

    def measured(self) -> list[dict]:
        return [self.records[i] for i in self.ids[1:]]

    def write(self, status: str = "running", **top: Any) -> None:
        self.extra.update(top)
        atomic_json(self.output, {**self.identity, **self.meta, **self.extra, "status": status,
                                  "updated_at": now(), "warmup": self.records[self.warmup_id],
                                  "images": self.measured()})

    def finish(self) -> str:
        self.beat(None)
        status = unit_status(self.measured())
        self.write(status, finished_at=now(), host_end=host_info())
        return status
