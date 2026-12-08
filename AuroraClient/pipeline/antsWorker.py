"""Run ANTs registrations in a separate worker process (Aurora 1.9.4+).

ANTsPy keeps Python's global interpreter lock while its C++ registration runs, so a
registration done inside the engine freezes everything else in it for minutes: status
check-ins with the lab, live progress, other tabs, previews, sign-in. Running the same
call in a child Python process keeps the engine answering, and if the system runs out of
memory the kernel stops the worker (it is marked as the first to go), not Aurora.

    from pipeline import antsWorker
    result = antsWorker.registration(fixed=..., moving=..., type_of_transform="SyNOnly", ...)
    result["fwdtransforms"], result["invtransforms"]   # same file lists as ants.registration

Same ANTs build, same arguments, same output files: only the process differs. Images are
sent to the worker as arrays with their spacing/origin/direction (through a pipe, not a
file: /tmp can be RAM-backed), and the worker writes its transforms to its own folder
under the system temp folder, which callers delete as before. The warped images
(warpedmovout/warpedfixout) are not sent back; no caller here uses them (pass
return_images=True if one ever does).

Live progress (verbose=True calls): the worker's output comes back through a pipe, is
passed on to the console unchanged, and is read on the way to know which resolution level
and iteration ANTs is at and its latest metric value (see "Live progress" below). Pass
progress=callable to get that state about once a second:

    antsWorker.registration(..., verbose=True, progress=lambda state: ...)
    state = {"fraction": 0..1 of this registration, "level", "levels", "iteration",
             "iterations", "scale", "metric", "value", "text": "level 3 of 4 (1/2 scale), ..."}

One line per finished level (iterations run, converged early or not, time, metric) is also
printed through the engine, so the terminal viewer shows it.

AURORA_ANTS_IN_PROCESS=1 runs registrations in the engine as before (fallback, debugging).
Small 2D slice registrations (resampleAnisotropicVoxels) stay in-process: the 1-2 s it
takes to start a worker would cost more than the call.

Temp files (the system temp folder is RAM on many Linux machines, ~1.5 GB per warp):
  * every worker run folder is named aurora-ants-<engine pid>-*, so a folder whose engine
    is no longer running is known to be stale (sweep_stale_temp: project open and every
    registration). A running engine's folders are never swept, not even empty ones: a
    run folder stays empty until ANTs writes its transforms at the end;
  * remove_temp_outputs(paths) deletes a registration's outputs once the caller has
    copied what it needs;
  * a view wrapped in @temp_scoped removes, when it returns or fails, every run folder
    and every file registered with track_temp_output() during the request. This is the
    safety net for error paths. It replaced an older blanket sweep in elastic
    registration that deleted every *.mat / *.nii.gz in the temp folder, including files
    that belonged to other jobs or programs.
"""

from __future__ import annotations

import contextlib
import functools
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

import numpy as np

_AURORA_CLIENT_DIR = Path(__file__).resolve().parent.parent
_TMP_PREFIX = "aurora-ants-"
# This engine's run folders: aurora-ants-<pid>-<random>. Older engines used no pid.
_RUN_DIR_PREFIX = f"{_TMP_PREFIX}{os.getpid()}-"
_RUN_DIR_PID_RE = re.compile(r"^" + re.escape(_TMP_PREFIX) + r"(\d+)-")
# ANTs temp outputs: `<tempfile prefix><index><kind>`, e.g. tmpu47ug2dk1Warp.nii.gz,
# tmpu47ug2dk1InverseWarp.nii.gz, tmpnxzsi9dd0GenericAffine.mat.
_ANTS_TEMP_OUTPUT_RE = re.compile(r"^(?P<prefix>.+?)\d+(?:Warp|InverseWarp|GenericAffine)\.(?:nii\.gz|mat)$")
_IMAGE_TAG = "__aurora_ants_image__"


class AntsWorkerError(RuntimeError):
    """The worker failed (ANTs error, out of memory, crash). The message says which."""


class _RegistrationResult(dict):
    def __missing__(self, key):
        raise KeyError(
            f"{key!r} is not returned by antsWorker.registration; pass return_images=True "
            "to get the warped images back."
        )


# ---------------------------------------------------------------------------
# Images across the process boundary
# ---------------------------------------------------------------------------

def _pack(value):
    """ANTsImage -> plain tuple (array + geometry); lists/tuples/dicts recursively."""
    import ants

    if isinstance(value, ants.ANTsImage):
        has_components = bool(value.has_components)
        # view(): the image's own buffer, no extra copy in the engine while it is sent.
        array = value.numpy() if has_components or not hasattr(value, "view") else value.view()
        return (_IMAGE_TAG, array, tuple(value.origin), tuple(value.spacing),
                value.direction, has_components)
    if isinstance(value, (list, tuple)):
        return type(value)(_pack(item) for item in value)
    if isinstance(value, dict):
        return {key: _pack(item) for key, item in value.items()}
    return value


def _unpack(value):
    import ants

    if isinstance(value, tuple) and len(value) == 6 and value[0] == _IMAGE_TAG:
        _, array, origin, spacing, direction, has_components = value
        return ants.from_numpy(array, origin=list(origin), spacing=list(spacing),
                               direction=direction, has_components=has_components)
    if isinstance(value, (list, tuple)):
        return type(value)(_unpack(item) for item in value)
    if isinstance(value, dict):
        return {key: _unpack(item) for key, item in value.items()}
    return value


# ---------------------------------------------------------------------------
# Engine side
# ---------------------------------------------------------------------------

def _pid_alive(pid: int) -> bool:
    if pid == os.getpid():
        return True
    try:
        import psutil
        return psutil.pid_exists(pid)
    except ImportError:
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except OSError:
            return True  # exists but not ours (EPERM): keep its folder


def sweep_stale_temp() -> int:
    """
    Remove ANTs worker run folders nobody can still need: ones whose engine (pid in the
    name) is no longer running, e.g. after a kill or a crash in the middle of a
    registration. Folders of a running engine, this one included, are always left alone,
    EVEN WHEN EMPTY: a live run folder stays empty until ANTs writes its transforms at the
    very end of the registration, so removing empty folders deleted folders of runs still
    in progress (another request, a page load or a take-over from a second computer runs
    this sweep) and the worker then failed to write its Warp files after minutes of work.
    A running engine's folders are removed by the request that made them (temp_scope /
    registration). Old-style folders without a pid are removed when empty or a day old.
    Returns the number of folders removed.
    """
    removed = 0
    try:
        entries = list(Path(tempfile.gettempdir()).glob(_TMP_PREFIX + "*"))
    except OSError:
        return 0
    for entry in entries:
        if not entry.is_dir():
            continue
        match = _RUN_DIR_PID_RE.match(entry.name)
        if match:
            stale = not _pid_alive(int(match.group(1)))
        else:
            try:
                entry.rmdir()  # only succeeds when empty
                removed += 1
                continue
            except OSError:
                pass
            try:
                stale = time.time() - entry.stat().st_mtime > 24 * 3600
            except OSError:
                stale = False
        if stale:
            shutil.rmtree(entry, ignore_errors=True)
            removed += 1
            print(f"[ANTs worker] removed stale temp folder {entry}", flush=True)
    return removed


_sweep_old_temp_dirs = sweep_stale_temp  # earlier name


def remove_temp_outputs(paths) -> None:
    """
    Delete ANTs temp outputs (and their unreturned siblings, e.g. the InverseWarp of a
    template SyN) once they have been copied where they are needed.

    Only files directly inside the system temp folder, or inside an antsWorker run
    folder (`<temp>/aurora-ants-*/`, one per registration call), are touched.
    """
    temp_dir = os.path.realpath(tempfile.gettempdir())
    to_remove = set()
    worker_dirs = set()
    for path in paths or []:
        if not path or not isinstance(path, str):
            continue
        parent_dir = os.path.dirname(os.path.realpath(path))
        if (
            os.path.dirname(parent_dir) == temp_dir
            and os.path.basename(parent_dir).startswith(_TMP_PREFIX)
        ):
            # Every registration has its own folder; the whole folder belongs to this call.
            worker_dirs.add(parent_dir)
            continue
        if parent_dir != temp_dir:
            continue
        to_remove.add(path)
        match = _ANTS_TEMP_OUTPUT_RE.match(os.path.basename(path))
        if match:
            prefix = match.group("prefix")
            import glob
            for sibling in glob.glob(os.path.join(temp_dir, glob.escape(prefix) + "*")):
                sibling_match = _ANTS_TEMP_OUTPUT_RE.match(os.path.basename(sibling))
                if sibling_match and sibling_match.group("prefix") == prefix:
                    to_remove.add(sibling)
    for path in sorted(to_remove):
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
        except OSError as exc:
            print(f"  warning: could not remove ANTs temp output {path}: {exc}")
    for worker_dir in sorted(worker_dirs):
        try:
            shutil.rmtree(worker_dir)
        except FileNotFoundError:
            pass
        except OSError as exc:
            print(f"  warning: could not remove ANTs worker folder {worker_dir}: {exc}")


def remove_registration_outputs(result) -> None:
    """remove_temp_outputs for every transform file of a registration result."""
    if not result:
        return
    remove_temp_outputs(list(result.get("fwdtransforms") or []) + list(result.get("invtransforms") or []))


# Request-scoped safety net (see the module docstring).
_SCOPE = threading.local()


def track_temp_output(path) -> None:
    """Register a temp file (or run folder) to be removed when the current @temp_scoped view ends."""
    stack = getattr(_SCOPE, "stack", None)
    if stack and path:
        stack[-1].add(str(path))


@contextlib.contextmanager
def temp_scope():
    stack = getattr(_SCOPE, "stack", None)
    if stack is None:
        stack = _SCOPE.stack = []
    stack.append(set())
    try:
        yield
    finally:
        tracked = stack.pop()
        if stack:
            stack[-1] |= tracked  # nested scope: the outer one cleans up
        else:
            remove_temp_outputs(sorted(tracked))


def temp_scoped(view_method):
    """
    Decorator for views that run registrations: their ANTs temp files never outlive the
    request. A failed worker (AntsWorkerError) is answered with a JSON 500 whose "error"
    is the worker's readable reason (out of memory, temp folder deleted, ANTs error), so
    the tool and the job history show it instead of a bare "Request failed (500)".
    """
    @functools.wraps(view_method)
    def wrapper(*args, **kwargs):
        try:
            with temp_scope():
                return view_method(*args, **kwargs)
        except AntsWorkerError as exc:
            traceback.print_exc()
            from rest_framework import status
            from rest_framework.response import Response
            return Response({"error": str(exc)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
    return wrapper


def _describe_exit(returncode: int) -> str:
    if returncode in (-9, 137):
        return ("the system stopped it, most likely because the computer ran out of memory. "
                "Try fewer scans at once, smaller scans, or close other programs")
    if returncode < 0:
        return f"it was stopped by signal {-returncode}"
    return f"it exited with code {returncode}"


def _wait_and_measure(proc, on_tick=None) -> dict:
    """Wait for the worker (sleeping, so the engine stays free) and note its peak memory
    and the lowest free memory on the computer, for the terminal log. on_tick() is called
    about once a second meanwhile (live progress)."""
    try:
        import psutil
        child = psutil.Process(proc.pid)
    except Exception:  # noqa: BLE001 - no psutil or already gone: just wait
        while proc.poll() is None:
            if on_tick is not None:
                on_tick()
            time.sleep(1.0)
        return {}
    peak = {"worker_gb": 0.0, "min_available_gb": None}
    while proc.poll() is None:
        if on_tick is not None:
            on_tick()
        try:
            rss = child.memory_info().rss / 1024 ** 3
            available = psutil.virtual_memory().available / 1024 ** 3
        except Exception:  # noqa: BLE001 - process ended between checks
            rss, available = 0.0, None
        peak["worker_gb"] = max(peak["worker_gb"], rss)
        if available is not None and (peak["min_available_gb"] is None or available < peak["min_available_gb"]):
            peak["min_available_gb"] = available
        time.sleep(1.0)
    return peak


def _format_peak(peak: dict) -> str:
    if not peak or not peak.get("worker_gb"):
        return ""
    text = f", worker peak memory {peak['worker_gb']:.2f} GB"
    if peak.get("min_available_gb") is not None:
        text += f", lowest free memory {peak['min_available_gb']:.2f} GB"
    return text


def run_stats(result) -> dict:
    """{"peak_gb", "seconds"} of a registration run by the worker ({} when it ran
    in-process). peak_gb is the worker's own peak (ANTs), not the engine's."""
    stats = getattr(result, "stats", None)
    return dict(stats) if isinstance(stats, dict) else {}


_MACHINE = None


def machine_summary() -> dict:
    """The computer a registration ran on (for the report's compute paragraph). Cached."""
    global _MACHINE
    if _MACHINE is not None:
        return dict(_MACHINE)
    import platform
    info = {"os": f"{platform.system()} {platform.release()}".strip(), "cpu": "",
            "logical_cpus": os.cpu_count(), "physical_cpus": None, "ram_gb": None}
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line.lower().startswith("model name"):
                    info["cpu"] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    if not info["cpu"] and sys.platform == "darwin":
        try:
            info["cpu"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                         capture_output=True, text=True, timeout=5).stdout.strip()
        except Exception:  # noqa: BLE001
            pass
    if not info["cpu"]:
        info["cpu"] = platform.processor() or ""
    try:
        import psutil
        info["physical_cpus"] = psutil.cpu_count(logical=False)
        info["ram_gb"] = round(psutil.virtual_memory().total / 1024 ** 3, 1)
    except Exception:  # noqa: BLE001
        pass
    _MACHINE = info
    return dict(info)


# ---------------------------------------------------------------------------
# CPU ANTs memory plan (2026-12-01): any scan size, automatic minimal downscale
# ---------------------------------------------------------------------------
# Peak RAM of one ANTs worker (SyNOnly, the view's elastic registration) as b x N, N =
# registration-grid voxels, per SyN metric (single precision, the view's default). Measured
# 2026-12-01 with the worker's own RSS sampling (bench
# ~/Documents/fireants_fullres_bench_20261127/ram_swap/ants_ram_probe.py -> ants_ram.jsonl,
# RESULTS.md): [-1, 1]-normalized float32 skull pair resampled 0.6 / 0.8 / 1.0x per axis (13.4 /
# 31.7 / 62.0 M voxels), ANTs 2.x via ANTsPy, 32-thread Ryzen 9 9950X3D. Observed B/voxel:
#   CC     204-240 / 243-303 / 285      (repeats of one setting scatter by up to 25 %)
#   demons 302 / - / 280
#   mattes 311 / - / 356
# The figure planned is 1.1 x the largest observed B/voxel (no intercept: the per-voxel figure
# does not fall with size), so the scatter is covered; RAM_RESERVE_BYTES (4 GB) comes on top.
# Threads (ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS 4 vs 32): within the scatter, not modelled.
ANTS_RAM_MODEL = {
    # (metric, single precision): (a bytes, b bytes per voxel)
    ("CC", True): (0, 333),
    ("demons", True): (0, 332),
    ("mattes", True): (0, 392),
    ("meansquares", True): (0, 392),   # not measured: planned as the largest metric
}
# Double precision (custom option "singleprecision" off): CC at 13.4 M voxels 479 B/voxel vs
# 202-240 single, i.e. up to 2.35x.
ANTS_RAM_DOUBLE_FACTOR = 2.35
# Fixed + moving masks: CC 221 vs 202-240 B/voxel at 13.4 M voxels (within the scatter);
# +25 B/voxel planned.
ANTS_RAM_MASK_EXTRA = 25
# Elastic presets -> SyN metric, for the plan (made before the subject loop builds its preset
# table). The loop checks it against the table (ElasticRegistrationView); an unknown name is
# planned with the most memory-hungry metric.
ELASTIC_PRESET_METRICS = {
    **{f"guided-cc-{i}": "CC" for i in range(1, 6)},
    **{f"guided-mattes-{i}": "mattes" for i in range(1, 6)},
    **{f"guided-demons-{i}": "demons" for i in range(1, 6)},
    "high": "CC", "high-fast": "CC", "mid": "CC", "low-cc": "CC",
    "low-demons": "demons", "low-fast": "mattes",
}
MIN_CPU_PLANNED_VOXELS = 64 ** 3


def ants_ram_need(n_vox, metric, single=True, masked=False, registration_voxels=None):
    """
    Predicted peak RAM (bytes) of one CPU ANTs elastic registration on an n_vox grid: the ANTs
    worker (ANTS_RAM_MODEL) plus Aurora's own per-scan work at the full registration grid
    (gpuElastic.VIEW_RAM, measured for the view's load / warp / restore steps).
    Returns {"ram", "ram_worker", "ram_view"}.
    """
    from .gpuElastic import VIEW_RAM

    worst = max(ANTS_RAM_MODEL.values(), key=lambda ab: ab[1])
    a, b = ANTS_RAM_MODEL.get((metric, True), worst)
    if not single:
        b = b * ANTS_RAM_DOUBLE_FACTOR
    if masked:
        b = b + ANTS_RAM_MASK_EXTRA
    worker = a + b * float(n_vox)
    view = VIEW_RAM[0] + VIEW_RAM[1] * float(registration_voxels or n_vox)
    return {"ram": worker + view, "ram_worker": worker, "ram_view": view}


def plan_cpu_ants_grid(shape, metric, single=True, masked=False, scan_name=None):
    """
    CPU ANTs registration grid for a batch (owner's rule, 2026-12-01: CPU ANTs downscales
    automatically, and only as much as RAM requires): full resolution when the predicted RAM
    (ants_ram_need) fits the RAM available now minus gpuElastic.RAM_RESERVE_BYTES, else the
    largest grid that fits (minimal shrink, linear in voxels). Replaces the fixed 512^3 cap.
    Returns {"factor", "grid", "voxels", "need_gb", "budget_gb", "available_gb", "decision",
    "metric", "singleprecision", "masked"}; factor 1.0 = full resolution. Raises ValueError
    when not even a 64^3 grid fits (the view answers with the message).
    """
    from .gpuElastic import host_ram_budget, zoomed_shape

    gb = 1024 ** 3
    shape = tuple(int(n) for n in shape)
    n_vox = int(np.prod(shape))
    available, budget, _pinned = host_ram_budget()
    need = ants_ram_need(n_vox, metric, single, masked)
    record = {"registration_grid": list(shape), "metric": metric, "singleprecision": bool(single),
              "masked": bool(masked), "available_gb": None if available is None else round(available / gb, 1),
              "budget_gb": None if budget is None else round(budget / gb, 1),
              "need_full_gb": round(need["ram"] / gb, 1)}
    if budget is None or need["ram"] <= budget:
        record.update({"factor": 1.0, "grid": list(shape), "voxels": n_vox, "need_gb": round(need["ram"] / gb, 1),
                       "decision": "full resolution fits in RAM" if budget is not None
                       else "full resolution (free RAM could not be read)"})
        return record
    zero = ants_ram_need(0, metric, single, masked, registration_voxels=n_vox)
    one = ants_ram_need(1_000_000, metric, single, masked, registration_voxels=n_vox)
    slope = (one["ram"] - zero["ram"]) / 1e6
    n_fit = int((budget - zero["ram"]) / slope) if slope > 0 else n_vox
    if n_fit < MIN_CPU_PLANNED_VOXELS:
        raise ValueError(
            f"Not enough RAM for CPU ANTs: even a 64^3 grid needs more than the {budget / gb:.0f} GB "
            f"available (Aurora's own processing of the {shape[0]}x{shape[1]}x{shape[2]} scans needs about "
            f"{zero['ram'] / gb:.0f} GB). Close other programs.")
    factor = float(np.cbrt(n_fit / float(n_vox)))
    while factor < 1.0 and int(np.prod(zoomed_shape(shape, factor))) > n_fit:
        factor *= 0.999
    grid = list(zoomed_shape(shape, factor))
    planned = int(np.prod(grid))
    record.update({"factor": round(factor, 6), "grid": grid, "voxels": planned,
                   "need_gb": round(ants_ram_need(planned, metric, single, masked, n_vox)["ram"] / gb, 1),
                   "decision": "downscaled automatically to fit the available RAM (minimal shrink)"})
    return record


def summarize_runs(runs, fixed_image=None) -> dict:
    """Per-scan compute record for one registration made of one or more worker runs
    (e.g. double pass): peak memory is the highest pass, time the sum. {} when nothing
    was measured (AURORA_ANTS_IN_PROCESS=1)."""
    runs = [run for run in (runs or []) if isinstance(run, dict) and run]
    peaks = [run["peak_gb"] for run in runs if run.get("peak_gb")]
    seconds = [run["seconds"] for run in runs if run.get("seconds")]
    if not peaks and not seconds:
        return {}
    record = {
        "ants_peak_ram_gb": round(max(peaks), 3) if peaks else None,
        "ants_seconds": round(sum(seconds), 1) if seconds else None,
        "passes": len(runs),
        # What the numbers cover, for anyone reading the JSON later.
        "measured": "ANTs worker process: wall-clock time and peak resident memory "
                    "(excludes Aurora's own image loading and saving)",
        "ants_threads": os.environ.get("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS") or None,
        "machine": machine_summary(),
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    try:
        if fixed_image is not None:
            record["grid_shape"] = [int(n) for n in fixed_image.shape]
            record["grid_spacing"] = [float(n) for n in fixed_image.spacing]
    except Exception:  # noqa: BLE001
        pass
    return record


def worker_memory_bytes() -> int:
    """Memory of running ANTs workers (children of this process), for the memory monitor."""
    try:
        import psutil
        return sum(child.memory_info().rss for child in psutil.Process().children(recursive=True))
    except Exception:  # noqa: BLE001
        return 0


# ---------------------------------------------------------------------------
# Live progress from ANTs' verbose output (registrations run with verbose=True)
# ---------------------------------------------------------------------------
#
# With -v, antsRegistration prints a header at the start of every resolution level and
# one line per iteration (XX/1 = SyN, no prefix/2 = affine):
#
#   XXDIAGNOSTIC,Iteration,metricValue,convergenceValue,ITERATION_TIME_INDEX,SINCE_LAST
#    1DIAGNOSTIC,     9, -9.754020571709e-01, -4.707619664259e-04, 4.3768e-02, 4.2770e-03,
#
# The schedule (iterations and shrink factor of every level) is read from the
# "antsRegistration ..." command line that ANTsPy prints first. Levels with 0 iterations
# print no header, so the n-th header is the n-th level that has iterations.
#
# Fraction done: a level's iteration count is a MAXIMUM. ANTs ends a level as soon as the
# metric stops improving (e.g. --convergence [200x70x50x0,1e-7,8]: slope of the last 8
# values below 1e-7), often well before it, and the estimate then jumps to the next level.
# Levels are weighted by cost, iterations / shrink^dimension (a 3D level at half scale has
# 1/8 of the voxels), so the full-scale levels, where nearly all the time goes, count most.
#
# Metric values (ANTs minimises; computed inside the mask on the smoothed, downsampled
# images of the current level, so values of different levels are not comparable):
#   CC      minus the mean squared local (neighbourhood) correlation r^2 -> "similarity 97.4%"
#   GC      minus the squared global correlation r^2                    -> "similarity 99.1%"
#   Mattes  minus the mutual information (nats)                         -> "mutual information 0.55"
#   MeanSquares, Demons  mean squared intensity difference              -> "RMS difference 0.012"
# (r^2 checked with ants.image_similarity: an image against its negative gives -1.)

_DIAGNOSTIC_HEADER = "DIAGNOSTIC,Iteration"
_DIAGNOSTIC_LINE_RE = re.compile(r"DIAGNOSTIC,\s*(\d+),\s*([^,\s]+)\s*,")


def schedule_work(iterations, shrink_factors=None, dimension: int = 3) -> float:
    """Relative cost of a registration level schedule: sum of iterations / shrink^dimension.
    Without shrink factors, ANTsPy's SyN default for len(iterations) levels is used
    (..., 8, 4, 2, 1). Used to weight levels, and passes against each other."""
    iterations = [max(0, int(n)) for n in (iterations or [])]
    if shrink_factors is None:
        shrink_factors = [2 ** (len(iterations) - 1 - level) for level in range(len(iterations))]
    return float(sum(n / float(max(1, s)) ** dimension for n, s in zip(iterations, shrink_factors)))


def describe_metric(metric: str, value) -> str:
    """Readable text for an ANTs metric value (see the table above); '' when unknown."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return ""
    if value != value or value in (float("inf"), float("-inf")):
        return ""
    name = (metric or "").lower()
    if name in ("cc", "gc"):
        return f"similarity {max(0.0, -value) * 100:.1f}%"
    if name in ("mattes", "mi"):
        return f"mutual information {-value:.3f}"
    if name in ("meansquares", "demons"):
        return f"RMS difference {max(0.0, value) ** 0.5:.3g}"
    return f"metric {value:.4g}"


def _scale_text(shrink: int) -> str:
    return "full scale" if shrink <= 1 else f"1/{shrink} scale"


class _VerboseProgress:
    """Follows one worker's verbose output (line by line, from the output thread) and
    keeps where the registration is. snapshot() is read from the waiting thread."""

    def __init__(self):
        self._lock = threading.Lock()
        self.levels = []          # [{transform, metric, iterations, shrink, weight}]
        self.dimension = 3
        self.level = -1           # index into self.levels of the running level
        self.iteration = 0
        self.value = None
        self.level_started = None

    def feed(self, line: str) -> None:
        if line.startswith("antsRegistration "):
            self._read_schedule(line.split())
            return
        if "DIAGNOSTIC" not in line:
            return
        if _DIAGNOSTIC_HEADER in line:
            with self._lock:
                self._end_level()
                self.level += 1
                self.iteration, self.value = 0, None
                self.level_started = time.time()
            return
        match = _DIAGNOSTIC_LINE_RE.search(line)
        if match:
            with self._lock:
                self.iteration = int(match.group(1))
                try:
                    self.value = float(match.group(2))
                except ValueError:
                    pass

    def _read_schedule(self, tokens) -> None:
        stages, metric = [], None
        for position, token in enumerate(tokens[:-1]):
            value = tokens[position + 1]
            if token == "--dimensionality" and value.isdigit():
                self.dimension = int(value)
            elif token == "--metric":
                metric = value.split("[", 1)[0]
            elif token == "--transform":
                stages.append({"transform": value.split("[", 1)[0], "metric": metric,
                               "iterations": [], "shrink": []})
            elif token == "--convergence" and stages:
                stages[-1]["iterations"] = [int(n) for n in re.findall(r"\d+", value.strip("[").split(",")[0])]
            elif token == "--shrink-factors" and stages:
                stages[-1]["shrink"] = [int(n) for n in re.findall(r"\d+", value)]
        levels = []
        for stage in stages:
            for position, count in enumerate(stage["iterations"]):
                shrink = stage["shrink"][position] if position < len(stage["shrink"]) else 1
                if count > 0:
                    levels.append({"transform": stage["transform"], "metric": stage["metric"],
                                   "iterations": count, "shrink": shrink,
                                   "weight": schedule_work([count], [shrink], self.dimension)})
        with self._lock:
            self.levels, self.level = levels, -1

    def _end_level(self) -> None:
        """Terminal line for the level that just ended (lock held). Only these summaries
        reach the engine terminal viewer; the full ANTs output goes to the console."""
        if not (0 <= self.level < len(self.levels)) or not self.iteration:
            return
        level = self.levels[self.level]
        stopped = ("converged early" if self.iteration < level["iterations"]
                   else "all iterations")
        seconds = time.time() - self.level_started if self.level_started else 0.0
        metric = describe_metric(level["metric"], self.value)
        print(f"[ANTs worker] {level['transform']} level {self.level + 1}/{len(self.levels)} "
              f"({_scale_text(level['shrink'])}): {self.iteration} of {level['iterations']} "
              f"iterations ({stopped}) in {seconds:.0f}s"
              f"{', ' + level['metric'] + ' ' + metric if metric else ''}", flush=True)

    def finish(self) -> None:
        with self._lock:
            self._end_level()
            self.level = len(self.levels)

    def snapshot(self):
        """{"fraction", "level", "levels", "iteration", "iterations", "scale", "metric",
        "value", "text"} of the running level, or None before the first level starts."""
        with self._lock:
            if not self.levels or not (0 <= self.level < len(self.levels)):
                return None
            level = self.levels[self.level]
            total = sum(item["weight"] for item in self.levels) or 1.0
            done = sum(item["weight"] for item in self.levels[:self.level])
            done += level["weight"] * min(1.0, self.iteration / level["iterations"])
            metric = describe_metric(level["metric"], self.value)
            text = (f"level {self.level + 1} of {len(self.levels)} ({_scale_text(level['shrink'])}), "
                    f"iteration {self.iteration} of at most {level['iterations']}")
            return {
                "fraction": max(0.0, min(1.0, done / total)),
                "level": self.level + 1, "levels": len(self.levels),
                "iteration": self.iteration, "iterations": level["iterations"],
                "scale": level["shrink"], "metric": level["metric"], "value": self.value,
                "text": text + (f", {metric}" if metric else ""),
            }


def _pump_output(stream, follower: _VerboseProgress) -> None:
    """Output thread: pass every worker line on to the console unchanged (as when the worker
    wrote there itself) and let `follower` read it. Must never stop early: a pipe nobody
    reads fills up and blocks the worker."""
    console = getattr(sys.__stdout__, "buffer", None)
    for raw in iter(stream.readline, b""):
        try:
            if console is not None:
                console.write(raw)
                console.flush()
        except Exception:  # noqa: BLE001 - no console (Windows service): keep reading
            console = None
        try:
            follower.feed(raw.decode("utf-8", errors="replace").rstrip("\r\n"))
        except Exception:  # noqa: BLE001 - progress is cosmetic
            pass
    try:
        stream.close()
    except OSError:
        pass


def registration(return_images: bool = False, progress=None, **kwargs) -> dict:
    """ants.registration(**kwargs), run in a worker process. See the module docstring.
    progress: optional callable(state), called about once a second with the live state of
    a verbose=True registration (not called in-process)."""
    if os.environ.get("AURORA_ANTS_IN_PROCESS") == "1":
        import ants
        result = ants.registration(**kwargs)
        for path in list(result.get("fwdtransforms") or []) + list(result.get("invtransforms") or []):
            track_temp_output(path)
        return result

    sweep_stale_temp()
    work_dir = tempfile.mkdtemp(prefix=_RUN_DIR_PREFIX)
    track_temp_output(os.path.join(work_dir, "result.pickle"))  # removes the run folder at scope end
    result_path = os.path.join(work_dir, "result.pickle")
    env = dict(os.environ, TMPDIR=work_dir, TEMP=work_dir, TMP=work_dir)
    # Verbose runs: read the worker's output on its way to the console (live progress).
    # Unbuffered, so ANTsPy's command line (the level schedule) arrives before ANTs' lines.
    follow = bool(kwargs.get("verbose"))
    if follow:
        env["PYTHONUNBUFFERED"] = "1"
    follower = _VerboseProgress()
    started = time.time()
    try:
        proc = subprocess.Popen(
            [sys.executable, "-m", "pipeline.antsWorker", result_path],
            cwd=str(_AURORA_CLIENT_DIR),
            env=env,
            stdin=subprocess.PIPE,
            # Not verbose: ANTs' output goes straight to the engine's console, as before.
            stdout=subprocess.PIPE if follow else None,
        )
        reader = None
        if follow:
            # Started before the images are sent: the worker may print while it receives them.
            reader = threading.Thread(target=_pump_output, args=(proc.stdout, follower),
                                      name="ants-worker-output", daemon=True)
            reader.start()
        last_state = None

        def report_progress():
            nonlocal last_state
            if progress is None:
                return
            state = follower.snapshot()
            if state is None or state == last_state:
                return
            last_state = state
            try:
                progress(state)
            except Exception as exc:  # noqa: BLE001 - progress is cosmetic
                print(f"[ANTs worker] progress callback failed: {exc}", flush=True)

        try:
            pickle.dump({"kwargs": _pack(kwargs), "return_images": return_images},
                        proc.stdin, protocol=pickle.HIGHEST_PROTOCOL)
            proc.stdin.close()
        except BrokenPipeError:
            pass  # the worker died at start; its exit code says why
        peak = _wait_and_measure(proc, report_progress if follow else None)
        if reader is not None:
            reader.join(timeout=10)  # the last lines (end of the final level)
            follower.finish()
        returncode = proc.returncode
        outcome = None
        try:
            with open(result_path, "rb") as handle:
                outcome = pickle.load(handle)
        except (OSError, EOFError, pickle.UnpicklingError):
            outcome = None
        if returncode != 0 or outcome is None:
            detail = (outcome or {}).get("error") if isinstance(outcome, dict) else None
            if not detail and not os.path.isdir(work_dir):
                # The worker cannot write its transforms or result into a missing folder.
                detail = (f"its temporary folder {work_dir} was deleted while it was running "
                          f"(by another program or a system temp cleanup), so the result "
                          f"could not be saved. Please run the registration again")
            raise AntsWorkerError(
                f"ANTs registration failed: {detail or _describe_exit(returncode)}."
            )
        if outcome.get("error"):
            print(outcome.get("traceback", ""), file=sys.stderr, flush=True)
            raise AntsWorkerError(f"ANTs registration failed: {outcome['error']}")
        result = _RegistrationResult(_unpack(outcome["result"]))
        result.stats = {"peak_gb": round(peak.get("worker_gb") or 0.0, 3) or None,
                        "seconds": round(time.time() - started, 1)}
        print(f"[ANTs worker] registration finished in {time.time() - started:.1f}s"
              f"{_format_peak(peak)}", flush=True)
        return result
    except BaseException:
        # Failed or interrupted: nothing of this run is needed (/tmp may be RAM-backed).
        shutil.rmtree(work_dir, ignore_errors=True)
        raise
    finally:
        try:
            os.remove(result_path)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Worker side: python -m pipeline.antsWorker <result path>, arguments on stdin
# ---------------------------------------------------------------------------

def _worker_setup() -> None:
    if sys.platform.startswith("linux"):
        # Out of memory: stop this worker before the engine (or anything else).
        try:
            with open("/proc/self/oom_score_adj", "w") as handle:
                handle.write("900")
        except OSError:
            pass
        # End with the engine: no orphan registration eating memory after Aurora quits.
        try:
            import ctypes
            import signal
            ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
        except Exception:  # noqa: BLE001 - best effort
            pass
    try:
        # Windows and macOS have no PDEATHSIG: the shared guard ends this worker when the
        # engine is gone (pipeline/workerGuard.py).
        from pipeline import workerGuard
        workerGuard.guard_worker()
    except Exception:  # noqa: BLE001 - best effort
        pass


def _worker_main(result_path: str) -> int:
    _worker_setup()
    outcome: dict
    try:
        request = pickle.load(sys.stdin.buffer)
        import ants

        kwargs = _unpack(request.pop("kwargs"))  # frees the received arrays as it goes
        result = ants.registration(**kwargs)
        del kwargs
        keep = {"fwdtransforms", "invtransforms"}
        if request.get("return_images"):
            keep |= {"warpedmovout", "warpedfixout"}
        outcome = {"result": _pack({key: value for key, value in result.items() if key in keep})}
    except Exception as exc:  # noqa: BLE001 - reported to the engine
        outcome = {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
    try:
        with open(result_path, "wb") as handle:
            pickle.dump(outcome, handle, protocol=pickle.HIGHEST_PROTOCOL)
    except OSError as exc:
        # Run folder gone (see sweep_stale_temp): the engine explains it from the exit code.
        print(f"[ANTs worker] could not write the result: {exc}", file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(_worker_main(sys.argv[1]))
