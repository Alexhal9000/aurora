"""A helper process that prepares the next ALPACA subject (2.0.3+).

Why a process
-------------
pipeline/alpacaAhead.py prepares subject i+1 while subject i is aligned. On a thread of
the engine, both halves share one Python interpreter lock: the preparation's long
single-core steps (background value, marching cubes, Open3D mesh clean-up) and the
alignment's Python steps (scoring, ICP) wait for each other, and the alignment, which
every later step depends on, was slowed down the most (its scoring went from 1.5 s to
about 10 s beside a preparation, on a 4-core test machine).

In its own process the preparation shares nothing with the engine, and the operating
system shares the cores between it and the subject being aligned (RANSAC workers, warp,
saves), with no fixed split, on any machine, whatever else is running. It also keeps a
preparation that runs out of memory away from the engine: the Linux out-of-memory killer
picks the helper first (workerGuard), and the engine carries on, one subject at a time.

Priority: normal by default. A lower priority (the first idea: the subject being aligned
always first) was measured slower (4 synthetic 97 Mvox subjects on 4 cores, 2026-12-14:
one at a time 280 s, a thread 228 s, the helper at normal priority 230 s, nice 4 237 s,
nice 10 247 s): when every core is busy with RANSAC tries, a low-priority preparation
barely moves, so it is still running when its subject is due, and then runs alone on
one core while the others wait. AURORA_ALPACA_PREPARE_NICE=N (1-19) lowers it anyway
("below normal" on Windows, for any N).

What it runs
------------
Any importable function ``target(*args, claim=..., log=...)`` given as
"package.module:function". The engine runs alpacaPrepare._alpaca_prepare_voxel_subject,
the same function it runs in line, so the result is the same (deterministic steps on the
same inputs; checked array for array). The helper is started once per batch and kept for
the next subjects (spawned, never forked; ended with the engine by workerGuard, and the
first process the Linux out-of-memory killer picks).

Talking to the engine (one Pipe):
  engine -> helper  ("prepare", target, args)        run target(*args, claim, log)
                    ("import", module)               import ahead of the first subject
                    ("claim", bool)                  answer to the helper's claim
                    ("stop",)
  helper -> engine  ("log", text)                    a log line (print included)
                    ("claim", bytes)                 claim(bytes) for the next step
                    ("handover", bytes)              memory during the handover (below)
                    ("array", ref, shape, dtype, fortran, nbytes) + raw chunks
                    ("done", skeleton)               the result, arrays replaced by refs
                    ("stopped", message)             the target raised alpacaAhead.NotNow
                    ("error", type, message, memory_error, traceback)

The handover: every array of the result is sent as raw bytes straight into an array the
engine allocates with the same shape, type and memory order (Connection.recv_bytes_into,
in chunks of 64 MB; no pickled copy), and the helper lets go of each array once it is
sent. Arrays that were the same object in the helper are the same object in the engine
(ALPACA uses a subject's outer surface only for the very arrays it was built from).
"""

from __future__ import annotations

import importlib
import io
import multiprocessing
import os
import sys
import threading
import traceback

import numpy as np

_CHUNK_BYTES = 64 * 1024 * 1024
_POLL_SECONDS = 0.2
_DEFAULT_NICE = 0


class Stopped(Exception):
    """The target stopped itself (alpacaAhead.NotNow in the helper)."""


class Cancelled(Exception):
    """The engine no longer wanted the result: the helper was ended."""


class HelperError(Exception):
    """The target raised an error in the helper."""

    def __init__(self, type_name, message, memory_error=False, details=""):
        super().__init__(f"{type_name}: {message}")
        self.type_name = type_name
        self.memory_error = bool(memory_error)
        self.details = details


class HelperGone(Exception):
    """The helper process ended while it worked (killed, crashed, or could not start)."""

    def __init__(self, message, exitcode=None):
        super().__init__(message)
        self.exitcode = exitcode

    @property
    def killed(self):
        """Ended by SIGKILL (POSIX): on Linux almost always the out-of-memory killer."""
        return self.exitcode is not None and self.exitcode == -9


class _ArrayRef:
    """Stands for an array in the pickled skeleton of a result."""

    __slots__ = ("ref",)

    def __init__(self, ref):
        self.ref = ref

    def __reduce__(self):
        return (_ArrayRef, (self.ref,))


# ---------------------------------------------------------------------------------------
# In the helper process
# ---------------------------------------------------------------------------------------

def _lower_priority():
    try:
        value = os.environ.get("AURORA_ALPACA_PREPARE_NICE", "").strip()
        nice = int(value) if value.lstrip("-").isdigit() else _DEFAULT_NICE
        if nice <= 0:
            return
        if os.name == "nt":
            import psutil
            psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        else:
            os.nice(nice)
    except Exception:  # noqa: BLE001 - normal priority still works, only less politely
        pass


class _LogWriter(io.TextIOBase):
    """sys.stdout of the helper: every printed line goes to the engine as a log line, so
    it is replayed with the subject's other lines when its turn comes."""

    def __init__(self, send):
        super().__init__()
        self._send = send
        self._buffer = ""

    def writable(self):
        return True

    def write(self, text):
        self._buffer += str(text)
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            self._send(("log", line))
        return len(text)

    def flush(self):
        pass


def _flat_bytes(array):
    """The bytes of a C- or Fortran-contiguous array, in memory order, as a flat view."""
    flat = array.reshape(-1) if array.flags.c_contiguous else array.T.reshape(-1)
    return memoryview(flat.view(np.uint8))


def _send_result(conn, result):
    arrays = {}

    def pack(value):
        if isinstance(value, np.ndarray):
            arrays.setdefault(id(value), value)
            return _ArrayRef(id(value))
        if type(value) is dict:
            return {key: pack(item) for key, item in value.items()}
        return value

    skeleton = pack(result)
    result = None
    for ref in list(arrays):
        array = arrays.pop(ref)
        fortran = bool(array.flags.f_contiguous and not array.flags.c_contiguous)
        if not (array.flags.c_contiguous or array.flags.f_contiguous):
            array = np.ascontiguousarray(array)       # a strided view: sent as its values
        conn.send(("array", ref, tuple(array.shape), array.dtype, fortran, int(array.nbytes)))
        view = _flat_bytes(array)
        for start in range(0, len(view), _CHUNK_BYTES):
            conn.send_bytes(view[start:start + _CHUNK_BYTES])
        view.release()
        array = None
    conn.send(("done", skeleton))


def _run(conn, target, args):
    module_name, _, function_name = target.partition(":")
    lock = threading.Lock()

    def send(message):
        with lock:
            conn.send(message)

    def log(*parts):
        send(("log", " ".join(str(part) for part in parts)))

    def claim(new_bytes):
        with lock:
            conn.send(("claim", float(new_bytes)))
            reply = conn.recv()
        return bool(reply[1])

    sys.stdout = _LogWriter(send)
    try:
        function = getattr(importlib.import_module(module_name), function_name)
        result = function(*args, claim=claim, log=log)
        # Its memory during the handover: what it keeps plus the largest array once more
        # (the engine's copy grows while the helper's is still whole).
        largest = 0
        kept = float(result.get("held_bytes") or 0) if isinstance(result, dict) else 0.0
        stack = [result]
        while stack:
            item = stack.pop()
            if isinstance(item, np.ndarray):
                largest = max(largest, int(item.nbytes))
            elif type(item) is dict:
                stack.extend(item.values())
        send(("handover", kept + largest))
        _send_result(conn, result)
    except BaseException as exc:  # noqa: BLE001 - every outcome is reported to the engine
        if type(exc).__name__ == "NotNow":
            send(("stopped", str(exc)))
            return
        memory_error = False
        try:
            from . import resourceGovernor
            memory_error = bool(resourceGovernor.is_memory_error(exc))
        except Exception:  # noqa: BLE001
            memory_error = isinstance(exc, MemoryError)
        send(("error", type(exc).__name__, str(exc), memory_error, traceback.format_exc()))
    finally:
        try:
            sys.stdout.flush()
        except Exception:  # noqa: BLE001
            pass
        sys.stdout = sys.__stdout__
        result = None
        try:
            from .alpacaPrepare import _release_scan_memory
            _release_scan_memory()
        except Exception:  # noqa: BLE001
            pass


def _helper_main(conn):
    _lower_priority()
    try:
        from .workerGuard import guard_worker
        guard_worker()
    except Exception:  # noqa: BLE001 - a helper without a guard still works
        pass
    while True:
        try:
            message = conn.recv()
        except (EOFError, OSError):
            return
        kind = message[0]
        if kind == "stop":
            return
        if kind == "import":
            try:
                importlib.import_module(message[1])
            except Exception:  # noqa: BLE001 - reported by the first "prepare" instead
                pass
        elif kind == "prepare":
            _run(conn, message[1], message[2])


# ---------------------------------------------------------------------------------------
# In the engine
# ---------------------------------------------------------------------------------------

class PrepareHelper:
    """The engine's side of one helper process (one job at a time).

        helper = PrepareHelper(preload="pipeline.alpacaPrepare")
        result = helper.run("pipeline.alpacaPrepare:_alpaca_prepare_voxel_subject",
                            (name, facts, options), claim, reserve, log, cancel)
        helper.close()

    run() raises Stopped, Cancelled, HelperError or HelperGone; after HelperGone or
    Cancelled the process is ended and the next run() starts a new one.
    """

    def __init__(self, preload=None):
        self._preload = preload
        self._process = None
        self._conn = None
        self.starts = 0

    @property
    def pid(self):
        return self._process.pid if self._process is not None else None

    def start(self):
        """Start the process now (it imports `preload` while the engine works on)."""
        if self._process is not None and self._process.is_alive():
            return
        self._end()
        context = multiprocessing.get_context("spawn")
        parent_conn, child_conn = context.Pipe(duplex=True)
        process = context.Process(target=_helper_main, args=(child_conn,),
                                  name="aurora-alpaca-prepare", daemon=True)
        process.start()
        child_conn.close()
        self._process, self._conn = process, parent_conn
        self.starts += 1
        if self._preload:
            parent_conn.send(("import", self._preload))

    def run(self, target, args, claim, reserve, log, cancel):
        """target(*args, claim=claim, log=log) in the helper; its result, with its arrays."""
        self.start()
        conn, process = self._conn, self._process
        clean = False
        try:
            conn.send(("prepare", target, tuple(args)))
            arrays = {}
            while True:
                if cancel.is_set():
                    raise Cancelled("no longer needed")
                if not conn.poll(_POLL_SECONDS):
                    if not process.is_alive():
                        raise HelperGone("the helper process ended", process.exitcode)
                    continue
                try:
                    message = conn.recv()
                except (EOFError, OSError):
                    process.join(5)
                    raise HelperGone("the helper process ended", process.exitcode)
                kind = message[0]
                if kind == "log":
                    log(message[1])
                elif kind == "claim":
                    try:
                        answer = bool(claim(message[1]))
                    except Exception:  # noqa: BLE001 - no answer means no room
                        answer = False
                    conn.send(("claim", answer))
                elif kind == "handover":
                    reserve(message[1])
                elif kind == "array":
                    _, ref, shape, dtype, fortran, nbytes = message
                    array = np.empty(shape, dtype=dtype, order="F" if fortran else "C")
                    view = _flat_bytes(array)
                    received = 0
                    while received < nbytes:
                        if cancel.is_set():
                            raise Cancelled("no longer needed")
                        received += conn.recv_bytes_into(view, received)
                    view.release()
                    arrays[ref] = array
                elif kind == "done":
                    result = _unpack(message[1], arrays)
                    clean = True
                    return result
                elif kind == "stopped":
                    clean = True
                    raise Stopped(message[1])
                elif kind == "error":
                    clean = True
                    raise HelperError(message[1], message[2], message[3], message[4])
        finally:
            if not clean:
                # Cancelled, gone, or the engine side failed mid-message: end the process
                # (its memory is given back at once); the next run starts a new one.
                self._end()

    def close(self):
        """End the helper (the batch is over)."""
        if self._process is None:
            return
        try:
            if self._process.is_alive():
                self._conn.send(("stop",))
                self._process.join(5)
        except Exception:  # noqa: BLE001
            pass
        self._end()

    def _end(self):
        process, conn = self._process, self._conn
        self._process = self._conn = None
        if process is not None:
            try:
                if process.is_alive():
                    process.kill()
                process.join(5)
            except Exception:  # noqa: BLE001
                pass
        if conn is not None:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass


def _unpack(skeleton, arrays):
    if isinstance(skeleton, _ArrayRef):
        return arrays[skeleton.ref]
    if type(skeleton) is dict:
        return {key: _unpack(item, arrays) for key, item in skeleton.items()}
    return skeleton


# ---------------------------------------------------------------------------------------
# For the tests (pipeline/tests/test_alpaca_ahead.py): a small target with the result
# shapes of the real one (aliased arrays, Fortran order, a strided view, NumPy scalars).
# ---------------------------------------------------------------------------------------

def _selftest_prepare(name, facts, options, claim=None, log=print):
    behaviour = options.get("behaviour", "ok")
    print(f"printed by {name}")
    log("log line of", name)
    if behaviour == "memory":
        raise MemoryError("pretend")
    if behaviour == "fail":
        raise ValueError("pretend failure")
    if behaviour == "stop":
        from .alpacaAhead import NotNow
        raise NotNow("pretend no room")
    if behaviour == "sleep":
        import time
        time.sleep(float(options.get("seconds", 30)))
    granted = claim(float(options.get("claim", 1000)))
    if behaviour == "die":
        os.kill(os.getpid(), 9)
    seed = int(facts.get("seed", 0))
    rng = np.random.default_rng(seed)
    scan = np.asfortranarray(rng.integers(0, 60000, size=(37, 41, 23)).astype(np.uint16))
    vertices = rng.random((500, 3)).astype(np.float32)
    faces = rng.integers(0, 500, size=(900, 3)).astype(np.int32)[:, ::-1]
    big = np.zeros(int(options.get("big_bytes", 0)) // 8, dtype=np.float64)
    if big.size:
        big[::4096] = np.arange(big[::4096].size)
    return {
        "key": facts.get("key"),
        "held_bytes": float(scan.nbytes + vertices.nbytes + faces.nbytes),
        "granted": granted,
        "pid": os.getpid(),
        "original_dtype": np.dtype("<u2"),
        "background_value": np.uint16(17),
        "scan_data": scan,
        "vertices": vertices,
        "faces": faces,
        "big": big,
        "empty": np.zeros((0, 3), dtype=np.float32),
        "outer_surface": {"input_vertices": vertices, "input_faces": faces,
                          "vertices": vertices[:10], "faces": faces},
    }
