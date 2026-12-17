"""Computer Monitor sampler: a small, low-priority process next to the engine (Aurora 2.0.3+).

Why a separate process
----------------------
The Computer Monitor panel shows four rings (RAM, VRAM, CPU, GPU), each split into
Aurora's own share and other programs. Reading those numbers means walking the engine's
process tree, reading per-process memory and starting ``nvidia-smi`` or ``ioreg``. None
of that may slow the engine or the tools it runs, so it happens here, in a process that:

* imports only the standard library, psutil and pipeline.resourceGovernor / workerGuard
  (no Django, NumPy or torch: a few MB of memory, starts in well under a second);
* runs at the lowest normal priority (nice 19 on Linux/macOS, IDLE class on Windows), so
  any other work, in Aurora or not, gets the CPU first;
* never touches the GPU itself: GPU numbers come from the vendor's command-line tools
  (``nvidia-smi``), the Linux amdgpu sysfs files or macOS ``ioreg``, never from a CUDA or
  MPS context (which would itself take VRAM and could disturb running jobs);
* reads GPU numbers on their own thread, so a slow ``nvidia-smi`` never delays the RAM
  and CPU readings;
* ends itself when the engine closes its stdin (monitor stopped), when the engine is
  gone (workerGuard.guard_worker) or when nobody reads its output any more.

Output: one line per second on stdout, ``CM <json>`` (the prefix lets the engine ignore
anything else a library might print). Explanations go to stderr (the engine's console),
once at start and once per change of what can be measured, never per sample.

What "Aurora" means here
------------------------
The engine process plus every process it started (ANTs worker, spawn pools, VTK helper,
...), excluding this monitor and the probes it starts, so watching does not inflate the
numbers. Memory follows the same rule as resourceGovernor.engine_rss(): the engine's RSS
plus each child's own memory (USS on Linux, where forked children share the engine's
pages; RSS elsewhere, where spawned children share nothing). "Other programs" is what the
computer uses minus Aurora's share, never negative.

What cannot be measured is reported as unknown (null) with a short reason, never guessed:
* GPU and VRAM need an NVIDIA GPU with nvidia-smi, an AMD GPU on Linux (amdgpu sysfs) or
  a Mac (ioreg). Anything else: "not available".
* Aurora's share of the GPU needs per-process numbers: NVIDIA ``nvidia-smi pmon``. Not
  every driver offers them (Windows WDDM reports no per-process VRAM, some drivers no
  pmon at all), and amdgpu sysfs and ioreg have none: the ring then shows the total only.
* On Apple silicon the GPU shares RAM ("unified memory"): there is no separate VRAM, so
  the VRAM ring shows the memory the GPU holds out of RAM.

Usage (the engine does this, see pipeline/computerMonitor.py):
    python -m pipeline.computerMonitorWorker <engine_pid>
"""

from __future__ import annotations

import glob
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Dict, List, Optional

GB = float(1024 ** 3)
MB = float(1024 ** 2)

SAMPLE_SECONDS = 1.0          # RAM + CPU (one line per sample)
GPU_SECONDS = 1.0             # pause between GPU reads (pmon itself takes ~1 s)
PROBE_TIMEOUT_SECONDS = 4.0   # an nvidia-smi / ioreg call that hangs is abandoned
CORE_IN_USE_PERCENT = 50.0    # a core counts as "in use" above this load
LINE_PREFIX = "CM "
DETAIL_SECONDS = 2.0          # other programs' list, only while a detail view is open
DETAIL_HOLD_SECONDS = 15.0    # a detail request (engine heartbeat) lasts this long

_LINUX = sys.platform.startswith("linux")
_WINDOWS = os.name == "nt"
_MACOS = sys.platform == "darwin"

# Probes started by this process (nvidia-smi, ioreg): never counted as Aurora.
_probe_pids = set()
_probe_lock = threading.Lock()


def _log(message: str) -> None:
    print(f"[Computer monitor] {message}", file=sys.stderr, flush=True)


def _gb(value) -> Optional[float]:
    return None if value is None else round(float(value) / GB, 3)


def _lower_priority() -> None:
    """Lowest normal priority: every other process gets the CPU first."""
    try:
        if _WINDOWS:
            import psutil

            psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
        else:
            os.nice(19)
    except Exception:  # noqa: BLE001 - runs at normal priority then; still light
        pass


def _run_probe(args: List[str]) -> Optional[str]:
    """Run a measuring tool at low priority; its stdout, or None on any failure."""
    kwargs = {}
    if _WINDOWS:
        kwargs["creationflags"] = 0x08000000 | 0x00000040   # CREATE_NO_WINDOW | IDLE
    try:
        proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                stdin=subprocess.DEVNULL, text=True, **kwargs)
    except OSError:
        return None
    with _probe_lock:
        _probe_pids.add(proc.pid)
    try:
        out, _ = proc.communicate(timeout=PROBE_TIMEOUT_SECONDS)
        return out if proc.returncode == 0 else None
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        return None
    finally:
        with _probe_lock:
            _probe_pids.discard(proc.pid)


def _program_name(name: str) -> str:
    name = name or "?"
    return name[:-4] if name.lower().endswith(".exe") else name


def _cpu_model() -> str:
    """The processor's marketing name, read once (no admin rights, no extra packages)."""
    try:
        if _LINUX:
            with open("/proc/cpuinfo") as handle:
                for line in handle:
                    key, _, value = line.partition(":")
                    if key.strip() in ("model name", "Model", "Hardware") and value.strip():
                        return " ".join(value.split())
        elif _MACOS:
            out = _run_probe(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"])
            if out and out.strip():
                return out.strip()
        elif _WINDOWS:
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return " ".join(str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).split())
    except Exception:  # noqa: BLE001
        pass
    import platform

    return platform.processor() or platform.machine() or "CPU"


def _hardware(psutil, logical: int, physical: Optional[int]) -> dict:
    import platform

    max_mhz = None
    try:
        freq = psutil.cpu_freq()
        max_mhz = round(freq.max) if freq and freq.max else None
    except Exception:  # noqa: BLE001
        pass
    system = platform.system()
    release = platform.release()
    if _MACOS:
        release = platform.mac_ver()[0] or release
        system = "macOS"
    return {"cpu_model": _cpu_model(), "logical": logical, "physical": physical,
            "cpu_max_mhz": max_mhz, "os": f"{system} {release}".strip()}


class OtherPrograms:
    """Largest other programs by memory and by CPU, grouped by program name (a browser's
    many processes count as one line). Only while a detail view is open, every
    DETAIL_SECONDS. Memory is each process's RSS, so programs that share pages between
    their processes read somewhat high (Task Manager / Activity Monitor style)."""

    def __init__(self, psutil):
        self.psutil = psutil

    def sample(self, exclude: set, logical: int, limit: int = 15) -> dict:
        psutil = self.psutil
        groups: Dict[str, dict] = {}
        # process_iter keeps its Process objects between calls, so cpu_percent(None)
        # measures the time since the previous detail sample.
        for process in psutil.process_iter(["name"]):
            pid = process.pid
            if pid in exclude or pid == 0:
                continue
            try:
                name = _program_name(process.info.get("name") or "")
                if name.lower() in ("system idle process", "idle", ""):
                    continue
                load = float(process.cpu_percent(None))
                try:
                    memory = int(process.memory_info().rss)
                except psutil.AccessDenied:
                    memory = 0
            except psutil.Error:
                continue
            group = groups.setdefault(name, {"name": name, "count": 0, "mem": 0.0, "cpu": 0.0})
            group["count"] += 1
            group["mem"] += memory
            group["cpu"] += load / max(1, logical)
        rows = list(groups.values())
        by_mem = sorted(rows, key=lambda g: -g["mem"])[:limit]
        by_cpu = [g for g in sorted(rows, key=lambda g: -g["cpu"]) if g["cpu"] >= 0.1][:limit]

        def pack(group):
            return {"name": group["name"], "count": group["count"],
                    "mem": _gb(group["mem"]), "cpu": round(group["cpu"], 1)}

        return {"by_mem": [pack(g) for g in by_mem], "by_cpu": [pack(g) for g in by_cpu]}


# ---------------------------------------------------------------------------
# Aurora's process tree (RAM + CPU)
# ---------------------------------------------------------------------------

class AuroraTree:
    """The engine and its children, minus this monitor; psutil.Process objects are kept
    between samples so cpu_percent() measures the time since the previous sample."""

    def __init__(self, engine_pid: int):
        import psutil

        self.psutil = psutil
        self.engine = psutil.Process(engine_pid)
        self.me = os.getpid()
        self.known: Dict[int, "psutil.Process"] = {}
        self.roles: Dict[int, str] = {}
        self.last: list = []
        try:
            self.engine_cmdline = self.engine.cmdline()
        except psutil.Error:
            self.engine_cmdline = []

    def processes(self):
        psutil = self.psutil
        current = {self.engine.pid: self.engine}
        try:
            children = self.engine.children(recursive=True)
        except psutil.Error:
            children = []
        with _probe_lock:
            skip = {self.me} | _probe_pids
        for child in children:
            if child.pid in skip:
                continue
            try:
                if child.ppid() == self.me:   # a probe that started a moment ago
                    continue
            except psutil.Error:
                continue
            kept = self.known.get(child.pid)
            # Same pid, same process (a reused pid gets a fresh object and baseline).
            if kept is not None and kept.create_time() == child.create_time():
                current[child.pid] = kept
            else:
                current[child.pid] = child
        self.known = current
        return list(current.values())

    def pids(self) -> set:
        return set(self.known)

    def role(self, process) -> str:
        """Short name of what an Aurora process is (read once per process)."""
        cached = self.roles.get(process.pid)
        if cached is not None:
            return cached
        role = "Engine"
        if process.pid != self.engine.pid:
            try:
                cmdline = process.cmdline()
                joined = " ".join(cmdline)
                if "-m" in cmdline and cmdline.index("-m") + 1 < len(cmdline):
                    role = cmdline[cmdline.index("-m") + 1].replace("pipeline.", "")
                elif "multiprocessing" in joined:
                    role = "Worker pool"
                elif cmdline and cmdline == self.engine_cmdline:
                    role = "Worker (forked)"
                else:
                    role = _program_name(process.name())
            except self.psutil.Error:
                role = "Worker"
        self.roles[process.pid] = role
        return role

    def sample(self, logical_cores: int):
        """(memory bytes, CPU percent of the whole computer) of Aurora. Keeps the
        per-process numbers of this sample in self.last for the detail view."""
        psutil = self.psutil
        memory = 0
        cpu = 0.0
        last = []
        for process in self.processes():
            try:
                if process.pid == self.engine.pid:
                    own = int(process.memory_info().rss)
                elif _LINUX:
                    own = int(process.memory_full_info().uss)
                else:
                    own = int(process.memory_info().rss)
                load = float(process.cpu_percent(None))   # % of one core, since last call
            except psutil.Error:
                continue
            memory += own
            cpu += load
            last.append((process.pid, own, load / max(1, logical_cores)))
        self.last = last
        self.roles = {pid: role for pid, role in self.roles.items() if pid in self.known}
        return memory, cpu / max(1, logical_cores)

    def breakdown(self) -> List[dict]:
        """Aurora's processes grouped by role: [{name, count, mem, cpu}], largest first."""
        groups: Dict[str, dict] = {}
        for pid, own, load in self.last:
            process = self.known.get(pid)
            if process is None:
                continue
            name = self.role(process)
            group = groups.setdefault(name, {"name": name, "count": 0, "mem": 0.0, "cpu": 0.0})
            group["count"] += 1
            group["mem"] += own
            group["cpu"] += load
        rows = sorted(groups.values(), key=lambda g: (g["name"] != "Engine", -g["mem"]))
        for row in rows:
            row["mem"] = _gb(row["mem"])
            row["cpu"] = round(row["cpu"], 1)
        return rows


# ---------------------------------------------------------------------------
# GPU readers
# ---------------------------------------------------------------------------

def _num(text: str) -> Optional[float]:
    text = (text or "").strip()
    if not text or text in ("-", "N/A", "[N/A]") or text.startswith("[") or text.lower().startswith("not"):
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _find_nvidia_smi() -> Optional[str]:
    found = shutil.which("nvidia-smi")
    if found or not _WINDOWS:
        return found
    for candidate in (
        os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvidia-smi.exe"),
        os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"),
                     "NVIDIA Corporation", "NVSMI", "nvidia-smi.exe"),
    ):
        if os.path.isfile(candidate):
            return candidate
    return None


class NvidiaReader:
    """nvidia-smi: totals from --query-gpu, Aurora's share from ``pmon -c 1 -s um``
    (per-process SM % and framebuffer MB). All GPUs are added up (VRAM) or averaged
    (utilisation), so the rings describe the computer as a whole."""

    source = "nvidia-smi"

    def __init__(self, binary: str):
        self.binary = binary
        self.pmon_ok = True
        self.pmon_reason = None
        self.full_fields = True

    # Extra fields for the detail view. All are long-standing nvidia-smi fields, but a
    # driver that rejects any one of them fails the whole query: then the basic query is
    # used from then on (logged once).
    _FIELDS_FULL = ("name,memory.total,memory.used,utilization.gpu,driver_version,temperature.gpu,"
                    "power.draw,power.limit,clocks.sm,clocks.max.sm,fan.speed")
    _FIELDS_BASIC = "name,memory.total,memory.used,utilization.gpu"

    def totals(self) -> Optional[List[dict]]:
        out = None
        if self.full_fields:
            out = _run_probe([self.binary, f"--query-gpu={self._FIELDS_FULL}", "--format=csv,noheader,nounits"])
        if not out:
            out = _run_probe([self.binary, f"--query-gpu={self._FIELDS_BASIC}", "--format=csv,noheader,nounits"])
            if out and self.full_fields:
                # The basic query works where the full one did not: a rejected field.
                self.full_fields = False
                _log("GPU: this driver rejects the detail fields (temperature, power, clocks); totals only.")
        if not out:
            return None
        gpus = []
        for line in out.strip().splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) < 4:
                continue
            gpu = {"name": parts[0], "total_mb": _num(parts[1]), "used_mb": _num(parts[2]),
                   "util": _num(parts[3])}
            if len(parts) >= 11:
                gpu.update({"driver": parts[4] or None, "temp_c": _num(parts[5]),
                            "power_w": _num(parts[6]), "power_limit_w": _num(parts[7]),
                            "clock_mhz": _num(parts[8]), "clock_max_mhz": _num(parts[9]),
                            "fan_pct": _num(parts[10])})
            gpus.append(gpu)
        return gpus or None

    def per_process(self) -> Optional[List[dict]]:
        """[{pid, sm, fb_mb}] of every process on any GPU (sm/fb None when not reported),
        or None when this driver has no per-process numbers."""
        if not self.pmon_ok:
            return None
        out = _run_probe([self.binary, "pmon", "-c", "1", "-s", "um"])
        if out is None:
            self.pmon_ok = False
            self.pmon_reason = "nvidia-smi pmon is not supported by this driver"
            return None
        columns = None
        rows = []
        for line in out.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                names = stripped.lstrip("#").split()
                if columns is None and "pid" in names:
                    columns = names
                continue
            if columns is None:
                continue
            values = stripped.split()
            if len(values) < len(columns) - 1:   # 'command' may be missing
                continue
            row = dict(zip(columns, values))
            pid = _num(row.get("pid"))
            if pid is None:
                continue   # "-" rows: a GPU with no process
            rows.append({"pid": int(pid), "command": row.get("command"), "sm": _num(row.get("sm")),
                         "fb_mb": _num(row.get("fb")) if "fb" in row else None})
        if columns is None:
            self.pmon_ok = False
            self.pmon_reason = "nvidia-smi pmon gave no readable output"
            return None
        return rows

    def read(self, aurora_pids: set) -> Optional[dict]:
        gpus = self.totals()
        if not gpus:
            return None
        processes = self.per_process()
        total_mb = sum(gpu["total_mb"] or 0 for gpu in gpus)
        used_mb = sum(gpu["used_mb"] or 0 for gpu in gpus)
        utils = [gpu["util"] for gpu in gpus if gpu["util"] is not None]
        util = sum(utils) / len(utils) if utils else None

        vram_aurora = gpu_aurora = None
        vram_reason = gpu_reason = self.pmon_reason
        if processes is not None:
            ours = [row for row in processes if row["pid"] in aurora_pids]
            # VRAM: known only if every process listed reports its memory (Windows WDDM
            # reports none: then nobody's share is known, not "zero").
            if all(row["fb_mb"] is not None for row in processes):
                vram_aurora = sum(row["fb_mb"] for row in ours) * MB
            else:
                vram_reason = "this driver does not report VRAM per program"
            # Utilisation: pmon prints "-" for a process with no recent GPU work (0 %).
            gpu_aurora = sum(row["sm"] or 0.0 for row in ours) / max(1, len(gpus))
            if util is not None:
                gpu_aurora = min(gpu_aurora, util)
        return {
            "name": gpus[0]["name"] + (f" (+{len(gpus) - 1})" if len(gpus) > 1 else ""),
            "count": len(gpus),
            "vram_total": total_mb * MB if total_mb else None,
            "vram_used": used_mb * MB if total_mb else None,
            "vram_aurora": vram_aurora,
            "vram_reason": vram_reason,
            "util": util,
            "util_aurora": gpu_aurora,
            "util_reason": gpu_reason,
            "unified": False,
            "driver": gpus[0].get("driver"),
            "devices": [{
                "name": gpu["name"],
                "vram_total": _gb((gpu["total_mb"] or 0) * MB), "vram_used": _gb((gpu["used_mb"] or 0) * MB),
                "util": gpu["util"], "temp_c": gpu.get("temp_c"), "power_w": gpu.get("power_w"),
                "power_limit_w": gpu.get("power_limit_w"), "clock_mhz": gpu.get("clock_mhz"),
                "clock_max_mhz": gpu.get("clock_max_mhz"), "fan_pct": gpu.get("fan_pct"),
            } for gpu in gpus],
            "processes": processes,
        }


class AmdSysfsReader:
    """Linux amdgpu: busy % and VRAM from sysfs (plain file reads). No per-process data."""

    source = "amdgpu sysfs"

    def __init__(self, devices: List[str]):
        self.devices = devices

    @staticmethod
    def find() -> List[str]:
        devices = []
        for device in sorted(glob.glob("/sys/class/drm/card[0-9]*/device")):
            try:
                with open(os.path.join(device, "vendor")) as handle:
                    if handle.read().strip().lower() != "0x1002":
                        continue
            except OSError:
                continue
            if os.path.exists(os.path.join(device, "mem_info_vram_total")):
                devices.append(device)
        return devices

    @staticmethod
    def _read_int(path: str) -> Optional[int]:
        try:
            with open(path) as handle:
                return int(handle.read().strip())
        except (OSError, ValueError):
            return None

    def read(self, aurora_pids: set) -> Optional[dict]:
        totals = [self._read_int(os.path.join(d, "mem_info_vram_total")) for d in self.devices]
        useds = [self._read_int(os.path.join(d, "mem_info_vram_used")) for d in self.devices]
        busy = [self._read_int(os.path.join(d, "gpu_busy_percent")) for d in self.devices]
        if not any(totals):
            return None
        temps = []
        for device in self.devices:
            found = glob.glob(os.path.join(device, "hwmon", "hwmon*", "temp1_input"))
            value = self._read_int(found[0]) if found else None
            temps.append(None if value is None else value / 1000.0)
        devices = [{"name": "AMD GPU", "vram_total": _gb(t), "vram_used": _gb(u), "util": b, "temp_c": c}
                   for t, u, b, c in zip(totals, useds, busy, temps)]
        busy = [b for b in busy if b is not None]
        reason = "this GPU does not report usage per program"
        return {
            "name": "AMD GPU" + (f" (x{len(self.devices)})" if len(self.devices) > 1 else ""),
            "count": len(self.devices),
            "vram_total": float(sum(t or 0 for t in totals)),
            "vram_used": float(sum(u or 0 for u in useds)),
            "vram_aurora": None, "vram_reason": reason,
            "util": (sum(busy) / len(busy)) if busy else None,
            "util_aurora": None, "util_reason": reason,
            "unified": False, "devices": devices,
        }


class AppleIoregReader:
    """macOS: the GPU's PerformanceStatistics from ``ioreg`` (no admin rights needed):
    "Device Utilization %" and "In use system memory" (unified memory, out of RAM)."""

    source = "ioreg"
    _UTIL = re.compile(r'"Device Utilization %"\s*=\s*(\d+)')
    _MEM = re.compile(r'"In use system memory"\s*=\s*(\d+)')
    _NAME = re.compile(r'"model"\s*=\s*"([^"]+)"')
    _CORES = re.compile(r'"gpu-core-count"\s*=\s*(\d+)')

    def __init__(self, ram_total: float):
        self.ram_total = ram_total

    def read(self, aurora_pids: set) -> Optional[dict]:
        out = _run_probe(["/usr/sbin/ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"])
        if not out:
            return None
        utils = [float(v) for v in self._UTIL.findall(out)]
        mems = [float(v) for v in self._MEM.findall(out)]
        if not utils and not mems:
            return None
        name = self._NAME.search(out)
        cores = self._CORES.search(out)
        reason = "macOS does not report GPU usage per program"
        return {
            "name": name.group(1) if name else "Apple GPU",
            "count": max(1, len(utils)),
            "vram_total": self.ram_total if mems else None,
            "vram_used": sum(mems) if mems else None,
            "vram_aurora": None, "vram_reason": reason,
            "util": (sum(utils) / len(utils)) if utils else None,
            "util_aurora": None, "util_reason": reason,
            "unified": True,
            "devices": [{"name": name.group(1) if name else "Apple GPU",
                         "cores": int(cores.group(1)) if cores else None,
                         "vram_used": _gb(sum(mems)) if mems else None,
                         "util": (sum(utils) / len(utils)) if utils else None}],
        }


def _choose_gpu_reader(ram_total: float):
    binary = _find_nvidia_smi()
    if binary:
        return NvidiaReader(binary)
    if _LINUX:
        devices = AmdSysfsReader.find()
        if devices:
            return AmdSysfsReader(devices)
    if _MACOS and os.path.exists("/usr/sbin/ioreg"):
        return AppleIoregReader(ram_total)
    return None


class GpuThread(threading.Thread):
    """Reads the GPU at its own pace; the main loop takes the latest reading."""

    def __init__(self, reader, tree: AuroraTree):
        super().__init__(name="computer-monitor-gpu", daemon=True)
        self.reader = reader
        self.tree = tree
        self.latest: Optional[dict] = None
        self.reason: Optional[str] = None if reader else "no supported GPU found"
        self._last_reasons = None

    def run(self):
        failures = 0
        while self.reader is not None:
            try:
                reading = self.reader.read(self.tree.pids())
            except Exception as exc:  # noqa: BLE001 - a GPU read never ends the monitor
                _log(f"GPU read failed: {exc!r}")
                reading = None
            if reading is None:
                failures += 1
                if failures == 3:
                    self.reason = f"{self.reader.source} gives no readings"
                    self.latest = None
                    _log(f"GPU: {self.reason}; retrying every 10 s.")
                time.sleep(10.0 if failures >= 3 else GPU_SECONDS)
                continue
            if failures >= 3:
                _log("GPU: readings are back.")
            failures = 0
            self.reason = None
            reasons = (reading.get("vram_reason"), reading.get("util_reason"))
            if reasons != self._last_reasons:
                self._last_reasons = reasons
                if reading.get("util_aurora") is not None:
                    _log(f"GPU: {reading['name']} via {self.reader.source}; Aurora's share measured per process"
                         + ("." if reasons[0] is None else f" (GPU load only: {reasons[0]})."))
                else:
                    _log(f"GPU: {reading['name']} via {self.reader.source}; Aurora's share not available "
                         f"({reasons[1] or reasons[0]}), totals only.")
            self.latest = reading
            time.sleep(GPU_SECONDS)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def _split(used, aurora):
    """(aurora, others) with others = used - aurora >= 0, or (None, None) if unknown."""
    if used is None or aurora is None:
        return None, None
    aurora = max(0.0, min(float(aurora), float(used)))
    return aurora, max(0.0, float(used) - aurora)


_detail_until = 0.0


def _watch_stdin() -> None:
    """Commands from the engine, one per line: ``detail`` = a detail view is open (sent
    again every few seconds while it stays open). The engine closes our stdin to stop the
    monitor (or dies: same EOF)."""
    global _detail_until
    try:
        for line in sys.stdin:
            if line.strip() == "detail":
                _detail_until = time.monotonic() + DETAIL_HOLD_SECONDS
    except Exception:  # noqa: BLE001
        pass
    os._exit(0)


def main(argv: List[str]) -> int:
    from pipeline.workerGuard import guard_worker

    guard_worker()
    _lower_priority()
    import psutil
    from pipeline import resourceGovernor

    engine_pid = int(argv[1]) if len(argv) > 1 else os.getppid()
    tree = AuroraTree(engine_pid)
    threading.Thread(target=_watch_stdin, name="computer-monitor-stdin", daemon=True).start()

    logical = psutil.cpu_count(logical=True) or 1
    physical = psutil.cpu_count(logical=False) or None
    memory = resourceGovernor.memory_now() or {"total": psutil.virtual_memory().total,
                                               "available": psutil.virtual_memory().available}
    reader = _choose_gpu_reader(float(memory["total"]))
    gpu = GpuThread(reader, tree)
    gpu.start()

    hardware = _hardware(psutil, logical, physical)
    others = OtherPrograms(psutil)
    other_rows = None
    other_at = 0.0

    psutil.cpu_percent(percpu=True)   # baseline: the first real reading covers one second
    tree.sample(logical)
    _log(f"sampling every {SAMPLE_SECONDS:.0f} s at low priority (pid {os.getpid()}): "
         f"RAM {memory['total'] / GB:.1f} GB, CPU {logical} threads"
         + (f" / {physical} cores" if physical else "")
         + (f", GPU via {reader.source}" if reader else ", no supported GPU found")
         + f". Aurora = engine pid {engine_pid} and its child processes.")

    out = sys.stdout
    while True:
        time.sleep(SAMPLE_SECONDS)
        try:
            memory = resourceGovernor.memory_now()
            if not memory:
                vm = psutil.virtual_memory()
                memory = {"total": vm.total, "available": vm.available}
            total = float(memory["total"])
            used = max(0.0, total - float(memory["available"]))
            aurora_mem, aurora_cpu = tree.sample(logical)
            ram_aurora, ram_others = _split(used, aurora_mem)
            try:
                swap = psutil.swap_memory()
                swap_total, swap_used = float(swap.total), float(swap.used)
            except Exception:  # noqa: BLE001
                swap_total = swap_used = 0.0

            per_core = psutil.cpu_percent(percpu=True)
            cpu_total = sum(per_core) / len(per_core) if per_core else 0.0
            cpu_aurora, cpu_others = _split(cpu_total, aurora_cpu)

            g = gpu.latest
            snapshot = {
                "t": time.time(),
                "ram": {
                    "total": _gb(total), "used": _gb(used),
                    "aurora": _gb(ram_aurora), "others": _gb(ram_others),
                    "reserve": _gb(resourceGovernor.reserve_bytes(int(total))),
                    "swap_total": _gb(swap_total), "swap_used": _gb(swap_used),
                },
                "cpu": {
                    "percent": round(cpu_total, 1),
                    "aurora": round(cpu_aurora, 1), "others": round(cpu_others, 1),
                    "logical": logical, "physical": physical,
                    "in_use": sum(1 for load in per_core if load > CORE_IN_USE_PERCENT),
                },
            }
            if g and g.get("vram_total"):
                va, vo = _split(g["vram_used"], g["vram_aurora"])
                snapshot["vram"] = {
                    "available": True, "total": _gb(g["vram_total"]), "used": _gb(g["vram_used"]),
                    "aurora": _gb(va), "others": _gb(vo), "unified": g["unified"],
                    "reason": None if va is not None else g["vram_reason"], "name": g["name"],
                }
            else:
                snapshot["vram"] = {"available": False,
                                    "reason": gpu.reason or "this GPU does not report its memory"}
            if g and g.get("util") is not None:
                ga, go = _split(g["util"], g["util_aurora"])
                snapshot["gpu"] = {
                    "available": True, "percent": round(g["util"], 1),
                    "aurora": None if ga is None else round(ga, 1),
                    "others": None if go is None else round(go, 1),
                    "reason": None if ga is not None else g["util_reason"],
                    "name": g["name"], "count": g["count"], "source": reader.source,
                }
            else:
                snapshot["gpu"] = {"available": False,
                                   "reason": gpu.reason or "this GPU does not report its load"}
            hw = dict(hardware)
            if g:
                hw.update({"gpu_name": g["name"], "gpu_count": g["count"], "gpu_driver": g.get("driver"),
                           "gpu_source": reader.source, "gpu_unified": g["unified"]})
            snapshot["hw"] = hw
            now = time.monotonic()
            if now < _detail_until:
                if other_rows is None or now - other_at >= DETAIL_SECONDS:
                    exclude = tree.pids() | {os.getpid()}
                    with _probe_lock:
                        exclude |= _probe_pids
                    other_rows = others.sample(exclude, logical)
                    other_at = now
                detail = {"aurora": tree.breakdown(), "others": other_rows, "cores": [round(c) for c in per_core]}
                try:
                    freq = psutil.cpu_freq()
                    detail["cpu_mhz"] = round(freq.current) if freq and freq.current else None
                except Exception:  # noqa: BLE001
                    detail["cpu_mhz"] = None
                if hasattr(os, "getloadavg"):
                    detail["load_avg"] = [round(v, 2) for v in os.getloadavg()]
                if g:
                    detail["gpus"] = g.get("devices") or []
                    rows = g.get("processes")
                    if rows is not None:
                        aurora_pids = tree.pids()
                        listed = []
                        for row in rows:
                            try:
                                name = _program_name(psutil.Process(row["pid"]).name())
                            except psutil.Error:
                                name = row.get("command") or str(row["pid"])
                            ours = row["pid"] in aurora_pids
                            listed.append({"name": (tree.role(tree.known[row["pid"]]) if ours else name),
                                           "aurora": ours, "sm": row["sm"],
                                           "vram": None if row["fb_mb"] is None else _gb(row["fb_mb"] * MB)})
                        listed.sort(key=lambda r: (not r["aurora"], -(r["vram"] or 0), -(r["sm"] or 0)))
                        detail["gpu_processes"] = listed
                snapshot["detail"] = detail
            else:
                other_rows = None
            out.write(LINE_PREFIX + json.dumps(snapshot, separators=(",", ":")) + "\n")
            out.flush()
        except (BrokenPipeError, ValueError, OSError):
            return 0   # the engine stopped reading
        except psutil.NoSuchProcess:
            return 0   # the engine is gone
        except Exception as exc:  # noqa: BLE001 - one bad sample never ends the monitor
            _log(f"sample failed: {exc!r}")


if __name__ == "__main__":
    sys.exit(main(sys.argv))
