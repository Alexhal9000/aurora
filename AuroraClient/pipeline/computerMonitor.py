"""Computer Monitor, engine side (Aurora 2.0.3+): runs the sampler process and forwards
its readings to the browser.

The readings themselves (RAM, VRAM, CPU, GPU; Aurora versus other programs; hardware
details) are taken in pipeline/computerMonitorWorker.py, a separate low-priority process,
so that measuring never takes time from the engine or the tools it runs. This module only:

* starts that process when a Computer Monitor panel opens (POST /memory-monitor/) and
  stops it when no panel is watching any more (the last WebSocket left more than
  IDLE_STOP_SECONDS ago, or DELETE /memory-monitor/ with no panel left);
* reads its output on one daemon thread and passes each line, unparsed, to the
  ``memory_group`` WebSocket group (consumers.MemoryConsumer);
* passes "a detail view is open" on to the sampler (it then also lists other programs).

Every panel of this engine (other tabs, network members) shares the one sampler.
Stdlib only, plus the channel layer for broadcasting (imported lazily).
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

_AURORA_CLIENT_DIR = Path(__file__).resolve().parent.parent
LINE_PREFIX = "CM "
GROUP = "memory_group"
IDLE_STOP_SECONDS = 20.0      # no panel watching this long: the sampler stops
DETAIL_RESEND_SECONDS = 4.0   # detail requests reach the sampler at most this often

_lock = threading.Lock()
_proc: Optional[subprocess.Popen] = None
_listeners = 0
_idle_since: Optional[float] = None
_latest: Optional[str] = None      # last JSON line, sent to a panel as soon as it connects
_detail_sent_at = 0.0
_forward_failed = False


def _log(message: str) -> None:
    print(f"[Computer monitor] {message}", flush=True)


def _broadcast(raw_json: str) -> None:
    try:
        from asgiref.sync import async_to_sync
        from channels.layers import get_channel_layer

        layer = get_channel_layer()
        if layer is not None:
            async_to_sync(layer.group_send)(GROUP, {"type": "send_memory", "raw": raw_json})
    except Exception as exc:  # noqa: BLE001 - a missed sample is harmless
        global _forward_failed
        if not _forward_failed:   # once per sampler run, not every second
            _forward_failed = True
            _log(f"could not forward a reading: {exc!r}")


def _read(proc: subprocess.Popen) -> None:
    """Forward the sampler's lines until it ends; stop it when nobody watches."""
    global _latest
    try:
        for line in proc.stdout:
            if not line.startswith(LINE_PREFIX):
                continue
            raw = line[len(LINE_PREFIX):].strip()
            _latest = raw
            _broadcast(raw)
            with _lock:
                idle = _listeners <= 0 and _idle_since is not None \
                    and time.monotonic() - _idle_since > IDLE_STOP_SECONDS
            if idle:
                _log("no panel watching; stopping the sampler.")
                stop(force=True)
                break
    except (OSError, ValueError):
        pass
    finally:
        code = proc.poll()
        if code not in (None, 0):
            _log(f"sampler ended with exit code {code}.")


def is_running() -> bool:
    return _proc is not None and _proc.poll() is None


def start() -> bool:
    """Start the sampler if it is not running. True if it runs afterwards."""
    global _proc, _idle_since, _forward_failed, _detail_sent_at
    with _lock:
        if is_running():
            return True
        _forward_failed = False
        _detail_sent_at = 0.0
        _idle_since = time.monotonic() if _listeners <= 0 else None
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        kwargs = {}
        if os.name == "nt":
            kwargs["creationflags"] = 0x00000040   # IDLE_PRIORITY_CLASS from the start
        try:
            _proc = subprocess.Popen(
                [sys.executable, "-m", "pipeline.computerMonitorWorker", str(os.getpid())],
                cwd=str(_AURORA_CLIENT_DIR), env=env,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None,
                text=True, bufsize=1, **kwargs,
            )
        except OSError as exc:
            _log(f"could not start the sampler: {exc!r}")
            _proc = None
            return False
        proc = _proc
    threading.Thread(target=_read, args=(proc,), name="computer-monitor-reader", daemon=True).start()
    _log(f"sampler started (pid {proc.pid}).")
    return True


def stop(force: bool = False) -> None:
    """Stop the sampler: always with force, otherwise only when no panel is watching."""
    global _proc, _latest
    with _lock:
        if not force and _listeners > 0:
            return
        proc, _proc = _proc, None
        _latest = None
    if proc is None:
        return
    try:
        proc.stdin.close()      # the sampler ends at EOF
        proc.wait(timeout=3)
    except Exception:  # noqa: BLE001
        try:
            proc.kill()
        except Exception:  # noqa: BLE001
            pass
    _log("sampler stopped.")


def listener_joined() -> Optional[str]:
    """A panel connected. Returns the latest reading (JSON) to show at once, if any."""
    global _listeners, _idle_since
    with _lock:
        _listeners += 1
        _idle_since = None
        return _latest


def listener_left() -> None:
    global _listeners, _idle_since
    with _lock:
        _listeners = max(0, _listeners - 1)
        if _listeners == 0:
            _idle_since = time.monotonic()


def request_detail() -> None:
    """A panel has a detail view open (sent every few seconds while it stays open)."""
    global _detail_sent_at
    with _lock:
        proc = _proc
        now = time.monotonic()
        if proc is None or now - _detail_sent_at < DETAIL_RESEND_SECONDS:
            return
        _detail_sent_at = now
    try:
        proc.stdin.write("detail\n")
        proc.stdin.flush()
    except (OSError, ValueError):
        pass
