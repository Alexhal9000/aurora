"""Resource governor: one place that decides how much Aurora runs at once (2.0.3+).

Why this exists
---------------
The "Optimized" tools (extraction, background offset, percentile normalization, align
thresholds, CLAHE/N4 restore, registered cleanup, ...) run several scans side by side.
Until 2.0.2 each tool decided how many with its own copy of one rule: "70 % of the free
RAM divided by a formula for one scan's peak", read once, before the first scan. That
failed in the field (2026-12-07, an extraction ended the whole engine twice in a row)
for reasons no single tool could fix:

* the per-scan formulas were never compared with what a scan really uses;
* free memory was read once, and never again while the batch ran;
* 70 % of the free RAM leaves no real reserve when the formula is low;
* the scans are threads of the engine, so running out of memory ends the engine, and
  nothing recorded why, so the next attempt made the same plan and died the same way.

The rule now lives here, and every tool that runs scans side by side goes through it.
It is built as layers; each one covers the failure of the one before it.

1. PLAN (plan_workers). One rule for every tool:
       workers = how many scans fit in  total RAM - reserve - what everything else
                 uses now - what other running batches were promised
   The reserve is max(RESERVE_MIN_BYTES, RESERVE_FRACTION of the RAM) and is never
   planned into. One scan's need is the tool's formula times CALIBRATION_MARGIN. The
   formulas are measured (bench of 2026-12-08: every tool, 3 sizes, 4 data types, the
   real file formats), so they are right on any computer; what changes between
   computers and moments is the free memory, which is read live. A tool that once used
   more than its formula on this computer (larger scans run alone, formula >= 1 GB) is
   planned with that ratio from then on: the correction only ever goes up. Memory a
   batch needs once, whatever the number of scans (a shared reference volume), is
   ``shared_bytes``.
2. CONTROL (Batch, the monitor thread). While a batch runs, memory is sampled every
   SAMPLE_SECONDS. A scan only starts when the plan's rule still holds with the memory
   as it is at that moment (Batch.guard); otherwise it waits for a running scan to
   finish. When free memory falls below half the reserve while
   several scans run, the batch steps down: one scan fewer at a time, and one fewer
   again if memory is still short once that took effect, down to plain sequence.
3. CONTAIN. A scan that fails with an out-of-memory error while others were running is
   rolled back by its transaction (pipeline/crashSafety.py) and run again alone
   (Batch.retry_alone). Worker processes end with the engine (pipeline/workerGuard.py).
4. RECOVER. A small "flight record" (FLIGHT_FILE in the Aurora settings folder) is
   kept current while anything runs: what was running, how many at once, how much
   memory was free. An engine that starts and finds the record of an engine that died
   mid-work turns it into a crash record (CRASH_FILE): the page shows it in plain words
   (GET /engine-recovery/), reports include it, and the tool that was running is capped
   to fewer scans at once until it has run cleanly again. The launchers restart an
   engine that died (see deployment/, run_aurora.sh).
5. VERIFY. AURORA_SIMULATE_RAM_GB=N makes every plan behave as on a computer with N GB
   (same other usage as now), and a Linux memory limit on the engine (cgroup; e.g.
   ``AURORA_RAM_LIMIT=16G ./run_aurora.sh``) is honoured as the real total, so memory
   pressure can be reproduced on a large development machine. Every batch prints
   "predicted vs measured" so each real run checks the formulas.

Nothing here changes what a tool computes: only how many scans run at the same time.

For a new tool that processes scans side by side
------------------------------------------------
    workers, tier = resourceGovernor.plan_workers('my_tool', n, peak_bytes, cap, 'AURORA_MY_WORKERS')
    with resourceGovernor.batch_for('my_tool', workers, tier, n) as governed:
        run = governed.guard(run_one, peak_of=bytes_of_one_item)   # serial path too
        ... executor.map(run, items) / [run(item) for item in items]
If run_one catches its own exceptions, re-raise the ones the governor will retry:
        except Exception as exc:
            if governed.retry_alone(exc):
                raise
and skip per-scan "finished" bookkeeping while ``governed.retrying()`` is true.
A scan that is not one function call, or optional work beside a scan, books the same
promises with ``governed.start / try_start / finish / resize`` (see Batch).
``peak_of(item)`` is the formula for that one scan (optional; without it every scan
counts as the largest one, which plans safely but measures mixed sizes too low).
Pass ``tier`` (the same dict object) to the progress messages: the governor updates
its level and reason in place when the batch steps down.

Stdlib + psutil only (no Django, no NumPy): imported by parallelVolumeOps, the worker
planners and asgi.py.
"""

from __future__ import annotations

import atexit
import errno
import functools
import gc
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

GB = float(1024 ** 3)

# Memory that is never planned into (the desktop, the browser showing Aurora, the
# engine's own small allocations, estimation error).
RESERVE_MIN_BYTES = int(2 * GB)
RESERVE_FRACTION = 0.10
# Free memory below this share of the reserve, with several scans running: the batch
# steps down by one scan at a time (Batch._step_down).
PRESSURE_FRACTION = 0.5
# Planned need = formula x CALIBRATION_MARGIN x max(1, largest recent measured ratio).
CALIBRATION_MARGIN = 1.15
CALIBRATION_KEEP = 8
# Calibration files written before the measured formulas are not trusted (their ratios
# were taken against the old formulas, some with the loader's children counted twice).
CALIBRATION_VERSION = 2
# Growth below this is noise (allocator caches, small arrays), not a measurement.
MIN_MEASURED_GROWTH_BYTES = int(0.25 * GB)
# A formula smaller than this is not compared with measurements: small scans are
# dominated by fixed costs (thread buffers, a one-time render) that the formulas carry
# separately, so their ratio says nothing about large scans.
MIN_FORMULA_BYTES = int(1 * GB)
# A crash cap is lifted one step after this many clean batches of the tool.
CLEAN_BATCHES_PER_STEP = 2

SAMPLE_SECONDS = 0.5      # monitor period while a batch runs
IDLE_SECONDS = 5.0        # monitor period otherwise
FLIGHT_SECONDS = 2.0      # flight record written at least this often while work runs
ADMIT_MAX_WAIT_SECONDS = 1800.0   # a scan never waits longer than this for memory

CALIBRATION_FILE = "resource_calibration.json"
FLIGHT_FILE = "engine_flight.json"
CRASH_FILE = "engine_last_crash.json"
SIMULATE_ENV = "AURORA_SIMULATE_RAM_GB"

LEVEL_GENEROUS = "generous"
LEVEL_STANDARD = "standard"
LEVEL_LIMITED = "limited"

# One lock for everything below (plans are rare, samples are 2 per second).
_cond = threading.Condition(threading.RLock())
_active: List["Batch"] = []        # batches inside their `with`
_baseline_rss: Optional[int] = None   # engine tree memory when _active became non-empty
_baseline_self: Optional[int] = None  # the engine process alone, same moment (peak reading)
_calibration_cache: Optional[dict] = None
_monitor_started = False
_flight_last_write = 0.0
_flight_lowest_available: Optional[int] = None
_clean_exit_reason: Optional[str] = None
_boot_id: Optional[str] = None
_tls = threading.local()

# Tests replace these (see pipeline/tests/test_resource_governor.py).
_memory_reader: Optional[Callable[[], Optional[dict]]] = None
_rss_reader: Optional[Callable[[], Optional[int]]] = None
_config_dir_override: Optional[Path] = None


# ---------------------------------------------------------------------------
# Memory as this engine may use it
# ---------------------------------------------------------------------------

def _cgroup_memory() -> Optional[dict]:
    """{limit, used} of the tightest Linux cgroup (v2) memory limit on this process, or
    None. ``used`` excludes file cache the kernel can drop (inactive_file)."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        with open("/proc/self/cgroup") as handle:
            relative = ""
            for line in handle:
                parts = line.strip().split(":", 2)
                if len(parts) == 3 and parts[0] == "0":
                    relative = parts[2]
        base = Path("/sys/fs/cgroup")
        current = (base / relative.lstrip("/")).resolve()
        best = None
        while str(current).startswith(str(base)):
            try:
                raw = (current / "memory.max").read_text().strip()
                if raw != "max":
                    limit = int(raw)
                    used = int((current / "memory.current").read_text().strip())
                    for stat_line in (current / "memory.stat").read_text().splitlines():
                        if stat_line.startswith("inactive_file "):
                            used = max(0, used - int(stat_line.split()[1]))
                            break
                    if best is None or limit < best["limit"]:
                        best = {"limit": limit, "used": used}
            except (OSError, ValueError):
                pass
            if current == base:
                break
            current = current.parent
        return best
    except (OSError, ValueError):
        return None


def memory_now() -> Optional[dict]:
    """``{'total', 'available'}`` in bytes as this engine may use them, or None when
    unknown (no psutil).

    The machine's numbers, lowered by a Linux cgroup memory limit on the engine (a
    container, or the dev launcher's AURORA_RAM_LIMIT) and by AURORA_SIMULATE_RAM_GB
    (a smaller computer with the same other usage as now; plans only, nothing enforces
    it).
    """
    if _memory_reader is not None:
        return _memory_reader()
    try:
        import psutil

        vm = psutil.virtual_memory()
        total, available = int(vm.total), int(vm.available)
    except Exception:  # noqa: BLE001
        return None
    limits = _cgroup_memory()
    if limits and limits["limit"] < total:
        available = min(available, max(0, limits["limit"] - limits["used"]))
        total = limits["limit"]
    simulated = os.environ.get(SIMULATE_ENV, "").strip()
    if simulated:
        try:
            sim_total = int(float(simulated) * GB)
            if 0 < sim_total < total:
                available = max(0, min(available, sim_total - (total - available)))
                total = sim_total
        except ValueError:
            pass
    return {"total": total, "available": available}


def reserve_bytes(total: int) -> int:
    """Memory never planned into on a computer with `total` bytes of RAM."""
    return int(max(RESERVE_MIN_BYTES, RESERVE_FRACTION * total))


def engine_rss() -> Optional[int]:
    """Memory of the engine and every process it started, in bytes: the engine's RSS plus
    what each child holds of its own. On Linux a forked child shares most of the engine's
    pages, so its RSS would count the engine again (a TIFF loader pool of 32 workers read
    as 30-80 GB): children count by USS there. Spawned children (Windows, macOS) share
    nothing, so their RSS is theirs."""
    if _rss_reader is not None:
        return _rss_reader()
    try:
        import psutil

        process = psutil.Process(os.getpid())
        rss = int(process.memory_info().rss)
        linux = sys.platform.startswith("linux")
        for child in process.children(recursive=True):
            try:
                rss += int(child.memory_full_info().uss if linux else child.memory_info().rss)
            except Exception:  # noqa: BLE001 - ended meanwhile, or not readable
                continue
        return rss
    except Exception:  # noqa: BLE001
        return None


def _self_rss() -> Optional[int]:
    try:
        import psutil

        return int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception:  # noqa: BLE001
        return None


def _peak_self_rss() -> Optional[int]:
    """Linux: the engine's highest RSS since _reset_peak (VmHWM), so a spike between two
    samples is still seen. None elsewhere (the samples are all there is)."""
    if _rss_reader is not None or not sys.platform.startswith("linux"):
        return None
    try:
        with open("/proc/self/status") as handle:
            for line in handle:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _reset_peak() -> None:
    """Start a new VmHWM period (Linux; the process may write its own clear_refs)."""
    if _rss_reader is not None or not sys.platform.startswith("linux"):
        return
    try:
        with open("/proc/self/clear_refs", "w") as handle:
            handle.write("5")
    except OSError:
        pass


def _committed_bytes(exclude: Optional["Batch"] = None) -> int:
    """What every active batch was promised: its running scans' full need and its shared
    part, whether or not they have allocated it yet."""
    return int(sum((b.formula_running + b.shared_bytes) * b.factor for b in _active if b is not exclude))


def _headroom(memory: dict, rss: Optional[int]) -> int:
    """Bytes a scan that starts now may use: the plan's rule (module doc, layer 1), and
    never more than what is actually free above the reserve."""
    reserve = reserve_bytes(memory["total"])
    used = memory["total"] - memory["available"]
    growth = 0
    if _active and _baseline_rss is not None and rss is not None:
        growth = max(0, rss - _baseline_rss)
    used_outside = max(0, used - growth)
    by_plan = memory["total"] - reserve - used_outside - _committed_bytes()
    by_now = memory["available"] - reserve
    return int(min(by_plan, by_now))


def memory_budget_bytes() -> Optional[int]:
    """Bytes new work may use right now (0 or more), or None when memory is unknown.
    For planners that size something other than "scans at once" (threads, caches,
    worker pools): the same memory, reserve and promises as plan_workers."""
    memory = memory_now()
    if memory is None:
        return None
    with _cond:
        return max(0, _headroom(memory, engine_rss() if _active else None))


def host_memory() -> Optional[dict]:
    """``{'total', 'available'}`` for planners that keep a rule of their own (GPU tools'
    RAM budgets, the ALPACA and Grid View worker pools): memory_now, with what running
    batches were promised but have not allocated yet taken off ``available``. One
    definition of "free memory" for the whole engine. None when unknown."""
    memory = memory_now()
    if memory is None:
        return None
    with _cond:
        if _active:
            usable = _headroom(memory, engine_rss()) + reserve_bytes(memory["total"])
            memory["available"] = max(0, min(memory["available"], usable))
    return memory


# ---------------------------------------------------------------------------
# Calibration: what tools really used on this computer
# ---------------------------------------------------------------------------

def _config_dir() -> Path:
    if _config_dir_override is not None:
        return _config_dir_override
    try:
        from AuroraClient import engineConfig

        return engineConfig.config_dir()
    except Exception:  # noqa: BLE001 - outside the engine (tests, scripts)
        env_dir = os.environ.get("AURORA_CONFIG_DIR", "").strip()
        return Path(env_dir) if env_dir else Path.home() / ".aurora"


def _write_json(path: Path, data: dict) -> None:
    """Small settings-folder JSON, replaced in one step. Best effort: a full disk or a
    read-only folder never stops a tool."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=1)
        os.replace(tmp, path)
    except OSError:
        pass


def _read_json(path: Path) -> Optional[dict]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _load_calibration() -> dict:
    """{'total_bytes', 'tools': {tool: {'ratios': [...], 'cap': int|None, 'clean': int,
    'memory_failures': int}}}. Forgotten when the computer's RAM changed (another
    machine sharing the settings folder, or a RAM upgrade)."""
    global _calibration_cache
    if _calibration_cache is not None:
        return _calibration_cache
    data = _read_json(_config_dir() / CALIBRATION_FILE) or {}
    memory = memory_now()
    total = memory["total"] if memory else 0
    stored_total = data.get("total_bytes") or 0
    if not isinstance(data.get("tools"), dict) or data.get("version") != CALIBRATION_VERSION or (
            total and stored_total and abs(stored_total - total) > 0.1 * total):
        data = {"tools": {}}
    data["version"] = CALIBRATION_VERSION
    data["total_bytes"] = total or stored_total
    _calibration_cache = data
    return data


def _tool_record(tool: str) -> dict:
    record = _load_calibration()["tools"].setdefault(str(tool), {})
    record.setdefault("ratios", [])
    record.setdefault("cap", None)
    record.setdefault("clean", 0)
    record.setdefault("memory_failures", 0)
    return record


def _save_calibration() -> None:
    if _calibration_cache is not None:
        _write_json(_config_dir() / CALIBRATION_FILE, _calibration_cache)


def is_calibrated(tool: str) -> bool:
    """True once this computer measured `tool` above its formula (its plans use that)."""
    with _cond:
        return any(r > 1.0 for r in _tool_record(tool)["ratios"])


def need_factor(tool: str) -> float:
    """What a tool's per-scan formula is multiplied by: CALIBRATION_MARGIN, raised by the
    largest ratio this computer measured above the formula (never lowered by one below)."""
    with _cond:
        ratios = _tool_record(tool)["ratios"]
        return CALIBRATION_MARGIN * max([1.0] + [float(r) for r in ratios])


def worker_cap(tool: str) -> Optional[int]:
    """Most scans at once for `tool` after a memory failure, or None (no cap)."""
    with _cond:
        cap = _tool_record(tool)["cap"]
        return int(cap) if cap else None


def _record_batch(batch: "Batch") -> None:
    """Fold a finished batch into the tool's record (called with _cond held)."""
    record = _tool_record(batch.tool)
    if batch.observed_ratio:
        record["ratios"] = (record["ratios"] + [round(batch.observed_ratio, 3)])[-CALIBRATION_KEEP:]
    if batch.memory_errors or batch.narrowed:
        record["memory_failures"] += 1
        record["clean"] = 0
        if batch.peak_running > 1:
            cap = max(1, batch.peak_running - 1)
            record["cap"] = cap if not record["cap"] else min(int(record["cap"]), cap)
    elif record["cap"]:
        record["clean"] += 1
        if record["clean"] >= CLEAN_BATCHES_PER_STEP:
            record["clean"] = 0
            record["cap"] = int(record["cap"]) + 1
            if record["cap"] >= 16:
                record["cap"] = None
    record["updated"] = time.time()
    _save_calibration()


# ---------------------------------------------------------------------------
# Layer 1: the plan
# ---------------------------------------------------------------------------

def plan_workers(tool, n_items, peak_bytes_per_item, max_workers, env_var=None, task="scan",
                 shared_bytes=0):
    """How many scans `tool` processes at once on this computer now, and its tier.

    See _plan for the arguments and the rule. The tier also carries ``tool``,
    ``peak_bytes`` (the formula value it was planned with) and ``shared_bytes``, which
    ``batch_for`` reads, so a planner only has to return ``(workers, tier)`` as before.
    """
    shared_bytes = max(0.0, float(shared_bytes or 0))
    workers, tier = _plan(tool, n_items, peak_bytes_per_item, max_workers, env_var, task, shared_bytes)
    tier["tool"] = str(tool)
    tier["peak_bytes"] = max(0.0, float(peak_bytes_per_item or 0))
    tier["shared_bytes"] = shared_bytes
    return workers, tier


def _plan(tool, n_items, peak_bytes_per_item, max_workers, env_var=None, task="scan", shared_bytes=0.0):
    """How many scans `tool` processes at once on this computer now, and its tier.

    tool: stable key of the tool ('extract', 'background_offset', ...), the name its
        measurements are kept under. n_items: scans to process. peak_bytes_per_item:
        the tool's formula for the largest scan's working memory (0 or less = unknown).
        max_workers: the tool's own cap. env_var: variable that forces N (1 = one at a
        time). task: word for the reason text ("scan to clean"). shared_bytes: memory the
        batch needs once, whatever the number of scans (0 when none).
    Returns ``(workers, tier)``; tier ``{level, reason}`` feeds the "Optimized" capsule:
    generous = memory allows every scan the cores and the cap allow, standard = memory
    lowers it but still more than one at a time, limited = one at a time. Only speed
    differs between levels. Pass the same tier dict to ``batch`` / ``batch_for``: it is
    updated in place if the batch narrows while it runs.
    """
    n_items = max(0, int(n_items))
    forced = os.environ.get(env_var, "").strip() if env_var else ""
    if forced:
        try:
            workers = max(1, min(int(forced), max(1, n_items)))
        except ValueError:
            workers = 1
        level = LEVEL_GENEROUS if workers > 1 or n_items <= 1 else LEVEL_LIMITED
        return workers, {"level": level, "reason": f"{workers} scan(s) at a time (forced by {env_var})"}
    cores = os.cpu_count() or 1
    wanted = max(1, min(int(max_workers), cores, max(1, n_items)))
    if wanted == 1:
        level, why = (LEVEL_LIMITED, "1 CPU core") if cores == 1 else (LEVEL_GENEROUS, f"1 {task}")
        return 1, {"level": level, "reason": f"1 scan at a time ({why})"}
    memory = memory_now()
    if memory is None or not peak_bytes_per_item or peak_bytes_per_item <= 0:
        return 1, {"level": LEVEL_LIMITED, "reason": "one scan at a time (free RAM or scan size unknown)"}
    with _cond:
        factor = need_factor(tool)
        cap = worker_cap(tool)
        headroom = _headroom(memory, engine_rss() if _active else None)
    need = float(peak_bytes_per_item) * factor
    for_scans = headroom - shared_bytes * factor
    fit = int(max(0, for_scans) // need)
    workers = max(1, min(wanted, fit))
    shared_text = f" + {shared_bytes * factor / GB:.1f} GB once" if shared_bytes else ""
    memory_text = (f"~{need / GB:.1f} GB per scan{shared_text}, {max(0, headroom) / GB:.1f} GB usable "
                   f"of {memory['available'] / GB:.1f} GB free")
    if fit < 1:
        return 1, {"level": LEVEL_LIMITED,
                   "reason": f"1 scan at a time (memory is short for even one; {memory_text})"}
    if cap and workers > cap:
        workers = max(1, cap)
        level = LEVEL_STANDARD if workers > 1 else LEVEL_LIMITED
        return workers, {"level": level,
                         "reason": f"{workers} scan(s) at a time (kept low after an earlier memory "
                                   f"problem with this tool; {memory_text})"}
    if workers >= wanted:
        level, why = LEVEL_GENEROUS, f"{cores} cores, at most {int(max_workers)} at once"
    elif workers > 1:
        level, why = LEVEL_STANDARD, f"RAM-limited below {wanted}"
    else:
        level, why = LEVEL_LIMITED, "RAM allows only one"
    return workers, {"level": level, "reason": f"{workers} scan(s) at a time ({why}; {memory_text})"}


# ---------------------------------------------------------------------------
# Layers 2 and 3: a running batch
# ---------------------------------------------------------------------------

def is_memory_error(exc) -> bool:
    """True when `exc` (or what caused it) says the computer's RAM ran out: MemoryError
    (NumPy's "Unable to allocate" is one), ENOMEM, or a native library's bad_alloc.
    GPU out-of-memory errors are not counted: narrowing the batch does not help them."""
    seen = 0
    while exc is not None and seen < 8:
        if isinstance(exc, MemoryError):
            return True
        if isinstance(exc, OSError) and getattr(exc, "errno", None) == errno.ENOMEM:
            return True
        text = str(exc).lower()
        if not any(word in text for word in ("cuda", "mps backend", "gpu")) and (
                "bad_alloc" in text or "bad allocation" in text
                or "unable to allocate" in text or "cannot allocate memory" in text):
            return True
        exc = exc.__cause__ or exc.__context__
        seen += 1
    return False


class Batch:
    """One tool run that processes several scans, some of them side by side.

    Use through ``resourceGovernor.batch(...)`` as a context manager (module doc). It
    registers the run with the governor (other plans see its promises, the flight
    record names it), gates each scan's start on the memory as it is then, measures the
    run, and reruns alone a scan that ran out of memory beside others.
    """

    def __init__(self, tool, workers, tier, peak_bytes_per_item, n_items, shared_bytes=0):
        self.tool = str(tool)
        self.shared_bytes = max(0.0, float(shared_bytes or 0))
        self.workers = max(1, int(workers))
        self.limit = self.workers     # most scans at once right now (steps down under pressure)
        self.tier = tier if isinstance(tier, dict) else {}
        self.peak_bytes = max(0.0, float(peak_bytes_per_item or 0))
        self.n_items = max(0, int(n_items))
        self.running = 0
        self.finished = 0
        self.peak_running = 0
        self.formula_running = 0.0    # sum of the running scans' formula bytes
        self.formula_peak = 0.0       # largest that sum has been in this run
        self._overlaps = 0            # times a scan started beside a running one
        self.observed_ratio = 0.0     # largest measured / formula seen in this run
        self.peak_growth = 0          # largest engine RSS growth seen in this run
        self.memory_errors = 0
        self.started_at = time.time()
        self._factor = 1.0
        self._alone_waiting = 0       # scans waiting to be rerun alone
        self._alone_running = False

    # -- registration ------------------------------------------------------

    def __enter__(self):
        global _baseline_rss, _baseline_self
        with _cond:
            self._factor = need_factor(self.tool)
            if not _active:
                _reset_peak()
                _baseline_rss = engine_rss()
                _baseline_self = _self_rss()
            _active.append(self)
        _ensure_monitor()
        _write_flight(force=True)
        return self

    def __exit__(self, exc_type, exc, tb):
        global _baseline_rss, _baseline_self
        _sample()   # a last look, so short batches are measured too
        with _cond:
            if self in _active:
                _active.remove(self)
            if not _active:
                _baseline_rss = None
                _baseline_self = None
            _record_batch(self)
            _cond.notify_all()
        self._print_summary()
        _write_flight(force=True)
        return False

    # -- what one scan is promised -----------------------------------------

    @property
    def factor(self) -> float:
        """What this run multiplies a scan's formula by: the tool's calibration factor,
        raised at once when this run measures more."""
        return max(self._factor, self.observed_ratio * CALIBRATION_MARGIN)

    @property
    def need_bytes(self) -> float:
        """The largest scan's working memory as planned now."""
        return self.peak_bytes * self.factor

    def _set_tier(self, level, reason):
        if level:
            self.tier["level"] = level
        if reason:
            self.tier["reason"] = reason

    @property
    def narrowed(self) -> bool:
        """True once this run stepped below its plan (pressure or a memory error)."""
        return self.limit < self.workers

    def _step_down(self, why: str):
        """One scan fewer at a time for the rest of this run (called with _cond held).
        Not while an earlier step is still taking effect (more scans running than the
        limit allows): each step waits for a scan to finish, so the run goes down one
        stage at a time and only reaches plain sequence when memory stays short."""
        if self.limit <= 1 or self.running > self.limit:
            return
        self.limit = max(1, min(self.limit, max(self.running, 2)) - 1)
        now = f"{self.limit} scan{'s' if self.limit > 1 else ''} at a time"
        print(f"[resources] {self.tool}: {why}; now {now}.", flush=True)
        self._set_tier(LEVEL_LIMITED if self.limit == 1 else LEVEL_STANDARD, f"{now} ({why})")

    # -- admission ----------------------------------------------------------

    def _may_start(self, item_bytes) -> bool:
        if self._alone_running or self._alone_waiting:
            return False
        if self.running == 0:
            return True                      # a batch always may run one scan
        if self.running >= self.limit:
            return False
        memory = memory_now()
        if memory is None or item_bytes <= 0:
            return True
        return _headroom(memory, engine_rss()) >= item_bytes * self.factor

    def _admit(self, item_bytes, alone=False):
        deadline = time.time() + ADMIT_MAX_WAIT_SECONDS
        with _cond:
            if alone:
                self._alone_waiting += 1
            try:
                while True:
                    if alone:
                        ready = self.running == 0 and not self._alone_running
                    else:
                        ready = self._may_start(item_bytes)
                    if ready or time.time() >= deadline:
                        break
                    _cond.wait(SAMPLE_SECONDS)
            finally:
                if alone:
                    self._alone_waiting -= 1
            if alone:
                self._alone_running = True
            return self._count_start(item_bytes)

    def _count_start(self, item_bytes):
        """Book one more running scan (called with _cond held); returns its overlap mark."""
        self.running += 1
        # The mark differs from the counter as soon as this scan has run beside
        # another one: now (it started beside one) or later (one starts beside it).
        mark = self._overlaps
        if self.running > 1:
            self._overlaps += 1
        self.peak_running = max(self.peak_running, self.running)
        self.formula_running += item_bytes
        self.formula_peak = max(self.formula_peak, self.formula_running)
        return mark

    def _release(self, item_bytes, alone=False, completed=True):
        _sample()
        with _cond:
            self.running = max(0, self.running - 1)
            self.formula_running = max(0.0, self.formula_running - item_bytes)
            if alone:
                self._alone_running = False
            if completed:
                self.finished += 1
            _cond.notify_all()

    # -- work that is not one function call ----------------------------------
    # guard() wraps a function. A tool whose scan is a long stretch of a loop, or that
    # does optional work beside its scan (ALPACA prepares the next subject while the
    # current one aligns: pipeline/alpacaAhead.py), books the same promises with these.
    # Every start is paired with one finish (try/finally in the caller). No rerun alone
    # here: the caller decides what a memory error means for it.

    def start(self, item_bytes) -> None:
        """Admission of one scan, as guard() does it: waits until the rule allows it (a
        batch may always run one scan)."""
        self._admit(max(0.0, float(item_bytes or 0)))

    def try_start(self, item_bytes) -> bool:
        """Admission of optional side work: True (and booked) only if it fits beside what
        runs, with memory as it is right now. Never waits, and never starts blind: an
        unknown size or unreadable memory is a no. Unlike a scan, side work gets no
        "one may always run": it is only worth doing when memory really allows it."""
        item_bytes = max(0.0, float(item_bytes or 0))
        if item_bytes <= 0:
            return False
        with _cond:
            if self._alone_running or self._alone_waiting or self.running >= self.limit:
                return False
            memory = memory_now()
            if memory is None:
                return False
            if _headroom(memory, engine_rss()) < item_bytes * self.factor:
                return False
            self._count_start(item_bytes)
            return True

    def finish(self, item_bytes, completed=True) -> None:
        """End of what start() or try_start() booked (`item_bytes` as it is booked now,
        that is after any resize)."""
        self._release(max(0.0, float(item_bytes or 0)), completed=completed)

    def resize(self, old_bytes, new_bytes, force=False) -> bool:
        """A running scan's promise becomes `new_bytes` (it learnt its real size: a mesh's
        triangle count, a rotation's padding). Shrinking always succeeds. Growing succeeds
        when the extra fits with memory as it is now; ``force`` books it regardless (the
        scan has to go on anyway, and the promise should say what it will use). Returns
        whether the promise is now `new_bytes`."""
        old_bytes = max(0.0, float(old_bytes or 0))
        new_bytes = max(0.0, float(new_bytes or 0))
        with _cond:
            extra = new_bytes - old_bytes
            if extra > 0 and not force:
                memory = memory_now()
                if memory is None or _headroom(memory, engine_rss()) < extra * self.factor:
                    return False
            self.formula_running = max(0.0, self.formula_running + extra)
            self.formula_peak = max(self.formula_peak, self.formula_running)
            _cond.notify_all()
            return True

    # -- memory errors ------------------------------------------------------

    def retry_alone(self, exc) -> bool:
        """True when the governor will run the current scan again, alone: `exc` is an
        out-of-memory error, this is the scan's first attempt and other scans were
        running beside it. A tool that catches its own exceptions calls this in its
        ``except`` and re-raises when it is true (its transaction has rolled the scan
        back by then). False for every other error and for a scan that already ran
        alone: those are reported by the tool as before."""
        if getattr(_tls, "batch", None) is not self or getattr(_tls, "attempt", 0) != 1:
            return False
        if getattr(_tls, "retry", False):
            return True
        with _cond:
            shared = self._overlaps != getattr(_tls, "overlaps", self._overlaps)
        if not shared or not is_memory_error(exc):
            return False
        with _cond:
            self.memory_errors += 1
            self._step_down("a scan ran out of memory beside others and is run again alone")
        _tls.retry = True
        return True

    def retrying(self) -> bool:
        """True between retry_alone() saying yes and the second attempt starting: the
        tool skips its per-scan "finished" bookkeeping for the failed first attempt."""
        return getattr(_tls, "batch", None) is self and bool(getattr(_tls, "retry", False))

    # -- the wrapper --------------------------------------------------------

    def guard(self, fn, peak_of=None):
        """`fn` with this batch's admission, measurement and rerun-alone around it. Use
        the result wherever `fn` ran before (executor.map, submit, or a plain loop).
        peak_of(first argument) -> that scan's formula bytes (optional, see module doc)."""

        def item_bytes_of(args):
            if peak_of is not None and args:
                try:
                    value = float(peak_of(args[0]) or 0)
                    if value > 0:
                        return value
                except Exception:  # noqa: BLE001 - unknown size: count it as the largest
                    pass
            return self.peak_bytes

        @functools.wraps(fn)
        def guarded(*args, **kwargs):
            item_bytes = item_bytes_of(args)
            # retry_alone compares this mark with the batch's counter: they differ once
            # the scan has run beside another one (its memory error may be theirs).
            _tls.overlaps = self._admit(item_bytes)
            _tls.batch, _tls.attempt, _tls.retry = self, 1, False
            completed = False
            try:
                result = fn(*args, **kwargs)
                completed = True
                return result
            except BaseException as exc:  # noqa: BLE001 - re-raised unless rerun below
                if not self.retry_alone(exc):
                    completed = True      # a failed scan is still a finished one
                    raise
            finally:
                self._release(item_bytes, completed=completed)
                if completed:
                    _tls.batch = None
            # Out of memory beside other scans: wait until they are done, then once more.
            gc.collect()
            self._admit(item_bytes, alone=True)
            _tls.attempt, _tls.retry = 2, False
            try:
                return fn(*args, **kwargs)
            finally:
                self._release(item_bytes, alone=True)
                _tls.batch = None

        return guarded

    # -- reporting ----------------------------------------------------------

    def snapshot(self) -> dict:
        return {
            "tool": self.tool, "workers": self.workers, "running": self.running,
            "finished": self.finished, "total": self.n_items,
            "peak_running": self.peak_running,
            "formula_gb_per_scan": round(self.peak_bytes / GB, 2),
            "planned_gb_per_scan": round(self.need_bytes / GB, 2),
            "measured_growth_gb": round(self.peak_growth / GB, 2),
            "level": self.tier.get("level"), "limit": self.limit, "narrowed": self.narrowed,
        }

    def _print_summary(self):
        if self.peak_bytes <= 0:
            return
        measured = (f"measured {self.observed_ratio:.2f}x the formula"
                    if self.observed_ratio else "too small to measure")
        print(f"[resources] {self.tool}: {self.finished} scan(s), up to {self.peak_running} at once; "
              f"formula {self.peak_bytes / GB:.2f} GB per scan"
              + (f" + {self.shared_bytes / GB:.2f} GB once" if self.shared_bytes else "")
              + f", planned {self.peak_bytes * self._factor / GB:.2f} GB, "
              f"{measured}; engine memory grew by up to {self.peak_growth / GB:.2f} GB"
              + (f"; stepped down to {self.limit} at a time" if self.narrowed else ""), flush=True)


def batch(tool, workers, tier, peak_bytes_per_item, n_items) -> Batch:
    """A governed batch for `tool` (see Batch and the module doc)."""
    return Batch(tool, workers, tier, peak_bytes_per_item, n_items)


def batch_for(tool, workers, tier, n_items) -> Batch:
    """A governed batch from what a planner returned: ``tier`` is plan_workers' dict (its
    ``peak_bytes``), `tool` the key to use when the tier names none."""
    tier = tier if isinstance(tier, dict) else {}
    return Batch(tier.get("tool") or tool, workers, tier, tier.get("peak_bytes") or 0, n_items,
                 tier.get("shared_bytes") or 0)


# ---------------------------------------------------------------------------
# The monitor: samples memory, steps batches down, keeps the flight record
# ---------------------------------------------------------------------------

def _sample() -> None:
    """One look at memory: update what running batches measured, step them down under
    pressure, wake scans waiting for memory."""
    global _flight_lowest_available
    memory = memory_now()
    if memory is None:
        return
    with _cond:
        if _flight_lowest_available is None or memory["available"] < _flight_lowest_available:
            _flight_lowest_available = memory["available"]
        if not _active:
            return
        rss = engine_rss()
        growth = max(0, rss - _baseline_rss) if (rss is not None and _baseline_rss is not None) else 0
        peak_self = _peak_self_rss()
        if peak_self is not None and _baseline_self is not None:
            growth = max(growth, peak_self - _baseline_self)   # a spike between samples
        if len(_active) == 1:
            only = _active[0]
            only.peak_growth = max(only.peak_growth, growth)
            # Measured / formula: the engine's growth over the largest formula total that
            # has run at once so far, plus the batch's shared part (a scan alone measures
            # exactly; side by side it is the average, which is what "N at once" costs).
            planned = only.formula_peak + only.shared_bytes
            if only.formula_peak >= MIN_FORMULA_BYTES and growth >= MIN_MEASURED_GROWTH_BYTES:
                only.observed_ratio = max(only.observed_ratio, growth / planned)
        pressure = memory["available"] < PRESSURE_FRACTION * reserve_bytes(memory["total"])
        if pressure:
            for running_batch in _active:
                if running_batch.running > 1:
                    running_batch._step_down(
                        f"free memory fell to {memory['available'] / GB:.1f} GB")
        _cond.notify_all()


def _running_jobs() -> list:
    """Labels of the jobs the engine is running (engineJobs), for the flight record."""
    try:
        from pipeline import engineJobs

        # No folders or scan names: the record is shown to whoever opens Aurora next.
        return [{"label": job.get("label"), "tool": job.get("tool"), "by": job.get("name")}
                for job in engineJobs.running()]
    except Exception:  # noqa: BLE001 - outside the engine
        return []


# Whether the last flight record written said "work is running".
_flight_state = {"working": False}


def _flight_path() -> Path:
    return _config_dir() / FLIGHT_FILE


def _write_flight(force=False) -> None:
    """Keep the flight record current (module doc, layer 4). Written at least every
    FLIGHT_SECONDS while work runs, every sample when memory is nearly gone (the last
    words before an out-of-memory kill), and once when the engine goes idle."""
    global _flight_last_write
    if _boot_id is None:
        return   # not an engine (tests, scripts): no record
    memory = memory_now()
    now = time.time()
    with _cond:
        batches = [b.snapshot() for b in _active]
    jobs = _running_jobs()
    working = bool(batches or jobs)
    tight = bool(memory and memory["available"] < 2 * reserve_bytes(memory["total"]))
    if not force:
        if working and now - _flight_last_write < (SAMPLE_SECONDS if tight else FLIGHT_SECONDS):
            return
        if not working and not _flight_state["working"]:
            return   # idle and already recorded as idle
    _flight_last_write = now
    _flight_state["working"] = working
    record = {
        "boot_id": _boot_id, "pid": os.getpid(), "updated_at": now,
        "clean_exit": _clean_exit_reason,
        "working": working, "jobs": jobs, "batches": batches,
        "memory": ({"total": memory["total"], "available": memory["available"],
                    "lowest_available": _flight_lowest_available,
                    "engine_rss": engine_rss()} if memory else None),
    }
    _write_json(_flight_path(), record)


def _monitor_loop() -> None:
    while True:
        try:
            with _cond:
                busy = bool(_active) or bool(_flight_state["working"])
            _sample()
            _write_flight()
            time.sleep(SAMPLE_SECONDS if busy else IDLE_SECONDS)
        except Exception:  # noqa: BLE001 - the monitor must never die
            time.sleep(IDLE_SECONDS)


def _ensure_monitor() -> None:
    global _monitor_started
    with _cond:
        if _monitor_started:
            return
        _monitor_started = True
    threading.Thread(target=_monitor_loop, name="aurora-resource-monitor", daemon=True).start()


# ---------------------------------------------------------------------------
# Layer 4: what the last engine left, and what this one tells the next
# ---------------------------------------------------------------------------

def mark_clean_exit(reason: str) -> None:
    """The engine is about to end on purpose (cancel, switch to the shared service,
    normal shutdown): the next engine must not report it as a crash."""
    global _clean_exit_reason
    _clean_exit_reason = str(reason)
    _write_flight(force=True)


# A flight record older than this is history, not something to tell the person about.
CRASH_NOTICE_MAX_AGE_SECONDS = 14 * 24 * 3600.0


def _pid_alive(pid, seen_at) -> bool:
    """True when the engine that wrote a flight record at `seen_at` is still running
    (the pid exists and its process is older than the record; a reused pid is younger)."""
    try:
        import psutil

        if not isinstance(pid, int) or pid == os.getpid():
            return False
        return psutil.Process(pid).create_time() <= float(seen_at or 0) + 1.0
    except Exception:  # noqa: BLE001 - no such process
        return False


def _crash_from_flight(flight: dict) -> Optional[dict]:
    """The crash record for a flight record left by an engine that died mid-work, or
    None when that engine ended on purpose, was idle, or is still running."""
    if not flight or flight.get("clean_exit") or not flight.get("working"):
        return None
    if _pid_alive(flight.get("pid"), flight.get("updated_at")):
        return None   # another engine on this computer (service next to a desktop Aurora)
    if time.time() - float(flight.get("updated_at") or 0) > CRASH_NOTICE_MAX_AGE_SECONDS:
        return None
    memory = flight.get("memory") or {}
    total = int(memory.get("total") or 0)
    available = memory.get("available")
    low = bool(total and available is not None and available < 1.5 * reserve_bytes(total))
    jobs = [job for job in (flight.get("jobs") or []) if isinstance(job, dict)]
    batches = [b for b in (flight.get("batches") or []) if isinstance(b, dict)]
    labels = [str(job.get("label")) for job in jobs if job.get("label")]
    what = labels[0].rstrip(". …") if labels else (batches[0].get("tool") if batches else "a task")
    headline = f"Aurora stopped unexpectedly while running: {what}"
    if low:
        detail = (f"The computer was almost out of memory ({available / GB:.1f} GB free of "
                  f"{total / GB:.1f} GB), so the system most likely stopped Aurora.")
    elif total and available is not None:
        detail = (f"Memory was not short ({available / GB:.1f} GB free of {total / GB:.1f} GB). If you "
                  "did not close Aurora yourself, please send a report so the cause can be found.")
    else:
        detail = ("If you did not close Aurora yourself, please send a report so the cause can be "
                  "found.")
    side_by_side = max([int(b.get("running") or 0) for b in batches] or [0])
    if low and side_by_side > 1:
        next_step = "Nothing is half done. The next run of this tool processes fewer scans at once."
    elif low:
        next_step = ("Nothing is half done. This scan needs more memory than was free: close other "
                     "programs, or process it on a computer with more memory.")
    else:
        next_step = "Nothing is half done: the scan in progress went back to how it was."
    return {
        "at": flight.get("updated_at"), "verdict": "out_of_memory" if low else "unknown",
        "headline": headline, "detail": detail, "next": next_step,
        "jobs": jobs, "batches": batches, "memory": memory,
        "boot_id": flight.get("boot_id"), "acknowledged": False,
    }


def _apply_crash_penalty(crash: dict) -> None:
    """Out of memory with several scans side by side: that tool starts lower next time."""
    if crash.get("verdict") != "out_of_memory":
        return
    with _cond:
        for snapshot in crash.get("batches") or []:
            tool, running = snapshot.get("tool"), int(snapshot.get("running") or 0)
            if not tool:
                continue
            record = _tool_record(tool)
            record["memory_failures"] += 1
            record["clean"] = 0
            if running > 1:
                cap = max(1, running // 2)
                record["cap"] = cap if not record["cap"] else min(int(record["cap"]), cap)
            formula = float(snapshot.get("formula_gb_per_scan") or 0)
            growth = float(snapshot.get("measured_growth_gb") or 0)
            if formula > 0 and running > 0 and growth * GB >= MIN_MEASURED_GROWTH_BYTES:
                # At least this much was in use when the engine died.
                record["ratios"] = (record["ratios"] + [round(growth / (running * formula), 3)])[-CALIBRATION_KEEP:]
        _save_calibration()


def engine_started(boot_id: str) -> dict:
    """Engine start (asgi.py): read what the last engine left, end its leftover worker
    processes, start the monitor. Returns ``{'crash': record or None, 'orphans': [...]}``
    (also printed), never raises."""
    global _boot_id
    summary = {"crash": None, "orphans": []}
    try:
        from pipeline import workerGuard

        workerGuard.mark_engine()
        summary["orphans"] = workerGuard.sweep_orphans()
        if summary["orphans"]:
            freed = sum(item.get("rss_bytes", 0) for item in summary["orphans"]) / GB
            print(f"[resources] Ended {len(summary['orphans'])} worker process(es) left by an Aurora "
                  f"that had stopped ({freed:.1f} GB of memory back).", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[resources] could not look for leftover worker processes: {exc}", flush=True)
    try:
        crash = _crash_from_flight(_read_json(_flight_path()) or {})
        if crash:
            _apply_crash_penalty(crash)
            _write_json(_config_dir() / CRASH_FILE, crash)
            summary["crash"] = crash
            print(f"[resources] {crash['headline']}. {crash['detail']} {crash['next']}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[resources] could not read the last engine's record: {exc}", flush=True)
    _boot_id = str(boot_id)
    atexit.register(lambda: mark_clean_exit(_clean_exit_reason or "stopped"))
    _note_terminal_close()
    _ensure_monitor()
    _write_flight(force=True)
    return summary


def _note_terminal_close() -> None:
    """Closing the terminal window (SIGHUP) ends the engine without running atexit:
    record it as a deliberate stop first, then let the signal do what it did before."""
    try:
        import signal

        if not hasattr(signal, "SIGHUP") or threading.current_thread() is not threading.main_thread():
            return
        previous = signal.getsignal(signal.SIGHUP)
        if previous not in (signal.SIG_DFL, None):
            return   # someone else handles it (a service manager): leave it alone

        def on_hangup(signum, frame):
            mark_clean_exit("terminal closed")
            signal.signal(signal.SIGHUP, signal.SIG_DFL)
            os.kill(os.getpid(), signal.SIGHUP)

        signal.signal(signal.SIGHUP, on_hangup)
    except Exception:  # noqa: BLE001 - only the wording of a later notice depends on it
        pass


def last_crash(include_acknowledged=False) -> Optional[dict]:
    """The record of the last engine that died mid-work (CRASH_FILE), or None. By default
    only while nobody has dismissed it in the page."""
    crash = _read_json(_config_dir() / CRASH_FILE)
    if not crash or (crash.get("acknowledged") and not include_acknowledged):
        return None
    return crash


def acknowledge_crash() -> None:
    """The person has read the crash notice: do not show it again."""
    crash = _read_json(_config_dir() / CRASH_FILE)
    if crash and not crash.get("acknowledged"):
        crash["acknowledged"] = True
        _write_json(_config_dir() / CRASH_FILE, crash)


def status() -> dict:
    """Everything the governor knows, for reports and the terminal viewer."""
    memory = memory_now()
    with _cond:
        return {
            "memory": memory,
            "reserve_bytes": reserve_bytes(memory["total"]) if memory else None,
            "simulated_ram_gb": os.environ.get(SIMULATE_ENV) or None,
            "batches": [b.snapshot() for b in _active],
            "calibration": json.loads(json.dumps(_load_calibration())),
            "last_crash": last_crash(include_acknowledged=True),
        }


def report_lines() -> list:
    """The governor's state as a few plain lines for a problem report (engineTerminal
    report_log, "This computer"): the reserve, the last unexpected stop, and what each
    tool measured on this computer."""
    lines = []
    try:
        state = status()
        memory = state["memory"]
        if memory:
            lines.append(f"memory reserve {state['reserve_bytes'] / GB:.1f} GB"
                         + (f"; simulating a {state['simulated_ram_gb']} GB computer"
                            if state["simulated_ram_gb"] else ""))
        crash = state["last_crash"]
        if crash:
            when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(float(crash.get("at") or 0)))
            lines.append(f"last unexpected stop {when}: {crash.get('headline')}. {crash.get('detail')}")
            for snapshot in crash.get("batches") or []:
                lines.append(f"  was running {snapshot.get('tool')}: {snapshot.get('running')} at once of "
                             f"{snapshot.get('workers')} planned, {snapshot.get('finished')}/{snapshot.get('total')} done, "
                             f"formula {snapshot.get('formula_gb_per_scan')} GB per scan, "
                             f"engine grew {snapshot.get('measured_growth_gb')} GB")
        for tool, record in sorted((state["calibration"].get("tools") or {}).items()):
            ratios = record.get("ratios") or []
            if not ratios and not record.get("cap") and not record.get("memory_failures"):
                continue
            lines.append(f"resources {tool}: measured/formula {', '.join(f'{r:.2f}' for r in ratios) or 'none'}"
                         + (f"; capped at {record['cap']} at once" if record.get("cap") else "")
                         + (f"; {record['memory_failures']} memory problem(s)" if record.get("memory_failures") else ""))
    except Exception:  # noqa: BLE001 - a report is still sent without these lines
        pass
    return lines
