"""Make FireANTs importable on Windows.

FireANTs 1.5.0 (requirements.txt pin) imports the POSIX-only ``fcntl`` module at
the top of ``fireants/io/image.py``. Almost every FireANTs entry point imports that
module (``fireants.io``, all ``fireants.registration.*`` classes, warputils), so
on Windows GPU Rigid, GPU FireANTs elastic and DINOv3 Elastic all stopped with
``ModuleNotFoundError: No module named 'fcntl'`` (Bassel, Windows, Aurora 2.0.2,
2026-12-02).

FireANTs uses ``fcntl`` only in ``get_lock()``: an inter-process lock around
``sitk.WriteImage`` in ``FakeBatchedImages.write_image`` for multi-GPU
(distributed) runs. Aurora never calls that path (it saves results itself, see
crashSafety.py) and runs one registration per process, so the lock has nothing
to protect here.

Fix, without editing the installed package: a ``sys.meta_path`` hook that, only
while ``fireants.io.image`` itself is executing, provides a stand-in ``fcntl``
module whose ``flock`` does nothing. The stand-in is removed from ``sys.modules``
right after, so other libraries that probe ``import fcntl`` to detect POSIX still
get ImportError on Windows. Numerical results are unaffected: nothing in the
registration maths touches the lock.

On Linux and macOS (real ``fcntl`` present) ``install_fireants_windows_shim`` does
nothing. It never imports torch or FireANTs, so calling it at module import of
the GPU tools costs nothing. Call it before the first ``import fireants...``.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import sys
import types

_TARGET_MODULE = "fireants.io.image"
_installed = False


def _make_fcntl_standin() -> types.ModuleType:
    """No-op ``fcntl`` with the names fireants/io/image.py uses (flock + LOCK_*)."""
    mod = types.ModuleType("fcntl")
    mod.__doc__ = "Aurora stand-in for POSIX fcntl while importing fireants.io.image (Windows)."
    # Values as on Linux; only passed back to flock below.
    mod.LOCK_SH = 1
    mod.LOCK_EX = 2
    mod.LOCK_NB = 4
    mod.LOCK_UN = 8

    def flock(_fd, _operation):
        # Single-process use in Aurora: nothing to lock (see module docstring).
        return None

    mod.flock = flock
    return mod


class _FcntlStandinLoader(importlib.abc.Loader):
    """Wraps the real loader of fireants.io.image; fcntl exists only during exec."""

    def __init__(self, real_loader):
        self._real_loader = real_loader

    def create_module(self, spec):
        return self._real_loader.create_module(spec)

    def exec_module(self, module):
        added = "fcntl" not in sys.modules
        if added:
            sys.modules["fcntl"] = _make_fcntl_standin()
        try:
            self._real_loader.exec_module(module)
        finally:
            # The module keeps its own reference (image.fcntl); drop the global one.
            if added:
                sys.modules.pop("fcntl", None)


class _FireantsWindowsFinder(importlib.abc.MetaPathFinder):
    """Finds fireants.io.image with the normal path finder, swaps in the wrapper loader."""

    def find_spec(self, fullname, path, target=None):
        if fullname != _TARGET_MODULE:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return None
        spec.loader = _FcntlStandinLoader(spec.loader)
        return spec


def install_fireants_windows_shim() -> bool:
    """Install the import hook when ``fcntl`` is missing (Windows). Idempotent.

    Returns True when the hook is active, False when not needed.
    """
    global _installed
    if _installed:
        return True
    try:
        import fcntl  # noqa: F401  (POSIX: FireANTs imports fine, nothing to do)
        return False
    except ImportError:
        pass
    sys.meta_path.insert(0, _FireantsWindowsFinder())
    _installed = True
    return True
