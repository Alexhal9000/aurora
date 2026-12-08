"""Worker processes that cannot outlive the engine (Aurora 2.0.3+).

Why this exists
---------------
Aurora starts helper processes for heavy or isolated work: the Grid View preview pool
(gridPreviewWorker), the ALPACA RANSAC pool (alpacaRansacWorker), the mesh slice pool
(meshBasedTools), the denoise pools (denoiseTools), the macOS VTK render helper
(vtkRenderProcess) and the ANTs worker (antsWorker). When the engine ends normally it
stops them. When the engine is killed (out of memory, a native crash, the terminal
closed, a power-user ``kill``) nothing does: a ``spawn`` pool worker keeps both ends of
its task queue open, so it never notices that its parent is gone and waits for work
forever, holding its memory (measured 2026-12-08 on Python 3.13: the workers of a
killed parent are still alive, re-parented to pid 1). Every engine crash then leaves the
next run less free memory, for every tool, until the person logs out. That is one of
the ways a computer stayed "stuck" after closing and reopening Aurora.

What it does
------------
* guard_worker(): called first thing in every worker process (as the pool
  ``initializer`` or at the top of a worker's main). The worker ends itself as soon as
  the engine that started it is gone:
    - Linux and macOS: a thread checks every WATCH_SECONDS whether the worker's parent
      pid changed (a process whose parent ended is re-parented at once).
    - Windows: a thread waits on the parent's process handle (no pid reuse race).
    - Linux also: the worker asks to be the out-of-memory killer's first choice
      (oom_score_adj), so that memory pressure ends a worker (its batch reports the
      error) rather than the engine.
  PR_SET_PDEATHSIG is deliberately not used here: it fires when the *thread* that
  started the worker ends, not the engine process, and Aurora's persistent pools are
  started from request threads that may end long before the pool does. (antsWorker
  keeps its own PDEATHSIG: the thread that starts it waits for it.)
* mark_engine(): the engine calls it once at start. It puts the engine's pid into the
  environment (ENGINE_PID_ENV), which every child inherits, so leftovers of a dead
  engine can be recognised later.
* sweep_orphans(): the engine calls it at start. It ends Aurora worker processes
  whose engine no longer exists (left by an engine that died before this module
  existed, or by any path guard_worker does not cover). Workers of another engine
  that is still running (the shared service next to a desktop or dev Aurora) are never
  touched, and neither are fine-tuning runs, which are meant to survive a restart
  (aiFineTuning keeps their pid files).

Stdlib only (psutil is optional and imported lazily), so a spawn worker can import this
before anything heavy and the launchers' Python can use it too.
"""

from __future__ import annotations

import os
import sys
import threading
import time

# The engine's pid, inherited by every process it starts (and by their children).
ENGINE_PID_ENV = "AURORA_ENGINE_PID"
# Seconds between "is my parent still there?" checks (the fallback on every platform).
WATCH_SECONDS = 2.0
# Linux: 0 = default, 1000 = always killed first. Workers sit well above the engine
# (0) and just below the ANTs worker's own 900.
WORKER_OOM_SCORE_ADJ = 800
# Exit code of a worker that ended itself because its engine was gone.
ORPHAN_EXIT_CODE = 70
# Never swept: these are meant to keep running across an engine restart.
_SWEEP_EXEMPT_MARKERS = ("aiFineTuning", "aifinetuning")

_guard_lock = threading.Lock()
_guard_started = False


def mark_engine() -> None:
    """Engine start: let every child process know which engine it belongs to."""
    os.environ[ENGINE_PID_ENV] = str(os.getpid())


def _exit_orphan() -> None:
    # os._exit: no clean-up code may block on a queue whose other end is gone.
    os._exit(ORPHAN_EXIT_CODE)


def _posix_pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True   # exists, but not ours to signal
    return True


def _watch_parent_posix(parent_pid: int, engine_pid: int = 0) -> None:
    while True:
        # A process whose parent ended is re-parented (to pid 1 or a subreaper), so its
        # parent pid changes; no pid reuse can make it equal the old one again. The
        # engine's pid (ENGINE_PID_ENV) is checked too: a worker that was still starting
        # when the engine died (measured: the second worker of a pool) already sees the
        # new parent as its "original" one.
        if os.getppid() != parent_pid or (engine_pid and not _posix_pid_exists(engine_pid)):
            _exit_orphan()
        time.sleep(WATCH_SECONDS)


def _watch_parent_windows(parent_pid: int, engine_pid: int = 0) -> None:
    try:
        import ctypes

        SYNCHRONIZE = 0x00100000
        INFINITE = 0xFFFFFFFF
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        kernel32.OpenProcess.restype = ctypes.c_void_p
        handle = kernel32.OpenProcess(SYNCHRONIZE, False, int(parent_pid))
        if handle:
            # Returns when the parent process ends, however it ends.
            kernel32.WaitForSingleObject(ctypes.c_void_p(handle), INFINITE)
            _exit_orphan()
    except Exception:  # noqa: BLE001 - fall through to polling
        pass
    # Could not open the parent (already gone, or not allowed): poll its existence.
    while True:
        time.sleep(WATCH_SECONDS)
        try:
            import psutil

            if not psutil.pid_exists(int(parent_pid)):
                _exit_orphan()
        except ImportError:
            return


def _linux_prefer_as_oom_victim() -> None:
    try:
        with open("/proc/self/oom_score_adj", "w") as handle:
            handle.write(str(WORKER_OOM_SCORE_ADJ))
    except OSError:
        pass


def guard_worker(*_args, **_kwargs) -> None:
    """End this worker process when the engine that started it is gone (see module doc).

    Safe to call more than once and with any arguments (so it can be passed directly as
    a pool ``initializer`` or called from an existing one). Never raises.
    """
    global _guard_started
    with _guard_lock:
        if _guard_started:
            return
        _guard_started = True
    try:
        parent_pid = os.getppid()
        if sys.platform.startswith("linux"):
            _linux_prefer_as_oom_victim()
        marker = os.environ.get(ENGINE_PID_ENV, "")
        engine_pid = int(marker) if marker.isdigit() and int(marker) != os.getpid() else 0
        target = _watch_parent_windows if os.name == "nt" else _watch_parent_posix
        threading.Thread(
            target=target, args=(parent_pid, engine_pid), name="aurora-worker-guard", daemon=True
        ).start()
    except Exception:  # noqa: BLE001 - a worker without a guard still works
        pass


def _engine_alive(psutil, engine_pid: int, child_started: float) -> bool:
    """True when the process with pid `engine_pid` is the engine that started the child
    (it exists and is older than the child; a reused pid is younger)."""
    try:
        engine = psutil.Process(engine_pid)
        return engine.is_running() and engine.create_time() <= child_started + 1.0
    except psutil.AccessDenied:
        return True   # exists but belongs to another account: not ours to judge
    except Exception:  # noqa: BLE001 - no such process
        return False


def find_orphans() -> list:
    """Aurora worker processes of this account whose engine is gone (psutil.Process list)."""
    try:
        import psutil
    except ImportError:
        return []
    me = os.getpid()
    try:
        ancestors = {p.pid for p in psutil.Process(me).parents()}
    except Exception:  # noqa: BLE001
        ancestors = set()
    orphans = []
    for process in psutil.process_iter(["pid"]):
        try:
            if process.pid == me or process.pid in ancestors:
                continue
            marker = process.environ().get(ENGINE_PID_ENV)
            if not marker or not marker.isdigit():
                continue
            engine_pid = int(marker)
            if engine_pid == me or engine_pid == process.pid:
                continue   # this engine's own child, or an engine itself
            if _engine_alive(psutil, engine_pid, process.create_time()):
                continue
            command = " ".join(process.cmdline())
            if any(marker in command for marker in _SWEEP_EXEMPT_MARKERS):
                continue
            orphans.append(process)
        except Exception:  # noqa: BLE001 - gone meanwhile, or another account's process
            continue
    return orphans


def sweep_orphans(term_seconds: float = 2.0) -> list:
    """End every orphaned Aurora worker (find_orphans). Returns what was ended as
    ``[{pid, rss_bytes, command}]`` so the engine can say how much memory came back."""
    orphans = find_orphans()
    if not orphans:
        return []
    import psutil

    ended = []
    for process in orphans:
        try:
            ended.append({
                "pid": process.pid,
                "rss_bytes": int(process.memory_info().rss),
                "command": " ".join(process.cmdline())[:160],
            })
            process.terminate()
        except Exception:  # noqa: BLE001
            continue
    try:
        _gone, alive = psutil.wait_procs(orphans, timeout=term_seconds)
    except Exception:  # noqa: BLE001
        alive = orphans
    for process in alive:
        try:
            process.kill()
        except Exception:  # noqa: BLE001
            pass
    return ended
