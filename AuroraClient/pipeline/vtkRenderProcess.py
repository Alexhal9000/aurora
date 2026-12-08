"""VTK/PyVista off-screen renders that are safe on macOS (Aurora 2.0.1+).

Why this exists
---------------
Aurora renders two kinds of pictures with VTK: the isometric projection PNGs of a scan
(registrationTools.generate_lossy_isometric_projection_png, written during extraction
and after every edit) and the preserved-mesh previews (meshGridTools). Both run inside
the engine's request threads: Daphne runs the synchronous DRF views in a worker thread,
never on the process's main thread.

On Linux and Windows that is fine. On macOS, VTK's only window is vtkCocoaRenderWindow,
which creates an NSWindow even for an off-screen render, and AppKit only allows that on
the main thread. Off it, macOS raises NSInternalInconsistencyException ("NSWindow should
only be instantiated on the main thread!"), which cannot be caught from Python and aborts
the whole engine (reported 2026-11-11: /extract-scans/ died right after average pooling,
while rendering the new scan's projection).

What it does
------------
run_vtk_render(func, *args) calls func(*args) in this thread everywhere except macOS off
the main thread. There, func runs in a single helper process (``spawn``), on that
process's main thread, where Cocoa allows the window. The render functions below are the
same code that used to sit inline in registrationTools/meshGridTools, moved here unchanged
in substance so the helper process imports only NumPy and PyVista (not the engine's
registration stack). Pictures are therefore identical on every platform; on Linux and
Windows the call path is the same function in the same thread as before.

  * The helper is kept alive between renders (an extraction renders two projections per
    scan) and shuts down after _POOL_IDLE_SECONDS without renders, like the Grid View
    preview pool (gridPreviewWorker.py).
  * If the helper cannot start or dies, run_vtk_render raises RuntimeError and the next
    render starts a fresh helper. Callers already handle that: projections fall back to
    the weighted-sum projection, mesh previews report the error. A render is never
    retried in the engine thread on macOS, since that is what aborts the engine.
  * AURORA_VTK_RENDER_PROCESS=1 sends every render through the helper on any platform
    (to compare outputs); =0 never uses it (old behaviour, crashes on macOS).
"""

from __future__ import annotations

import os
import sys
import threading

import numpy as np


# ---------------------------------------------------------------------------
# Where to render
# ---------------------------------------------------------------------------

def render_needs_child_process():
    """True when a VTK render in this thread must go to the helper process."""
    forced = os.environ.get('AURORA_VTK_RENDER_PROCESS', '').strip().lower()
    if forced in ('1', 'true', 'yes'):
        return True
    if forced in ('0', 'false', 'no'):
        return False
    # Cocoa (NSWindow) may only be created on the main thread; Linux/Windows windows have
    # no such rule.
    return sys.platform == 'darwin' and threading.current_thread() is not threading.main_thread()


def run_vtk_render(func, *args, **kwargs):
    """Return func(*args, **kwargs), run where VTK may open its window (see module doc).

    func must be a top-level function of this module (it is pickled by name for the
    helper process), and its arguments plain data (NumPy arrays, numbers, CameraScript).
    """
    if not render_needs_child_process():
        return func(*args, **kwargs)

    from concurrent.futures.process import BrokenProcessPool

    pool = _acquire_pool()
    broken = False
    try:
        return pool.submit(func, *args, **kwargs).result()
    except BrokenProcessPool as exc:
        broken = True
        raise RuntimeError(f"the VTK render process stopped ({exc})") from exc
    finally:
        _release_pool(broken=broken)


# ---------------------------------------------------------------------------
# Render functions (run in this thread, or in the helper process)
# ---------------------------------------------------------------------------

def render_volume_raycast(
    working_volume,
    *,
    window_size,
    opacity,
    camera_position,
    camera_focal_point,
    camera_up,
    shade,
    ambient,
    diffuse,
    specular,
):
    """Greyscale volume raycast of a windowed [0, 1] volume; returns the RGBA screenshot.

    Formerly the body of registrationTools._generate_lossy_isometric_projection_png_vtk,
    which still computes the camera and opacity and post-processes the screenshot.
    """
    import pyvista as pv

    pv.OFF_SCREEN = True
    shape = working_volume.shape
    grid = pv.ImageData(dimensions=shape, spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0))
    grid.point_data['scalars'] = working_volume.flatten(order='F')

    plotter = pv.Plotter(off_screen=True, window_size=[window_size, window_size])
    plotter.set_background([0.0, 0.0, 0.0, 0.0])
    plotter.add_volume(
        grid,
        scalars='scalars',
        clim=[0.0, 1.0],
        opacity=opacity,
        cmap='Greys',
        shade=shade,
        show_scalar_bar=False,
        ambient=ambient,
        diffuse=diffuse,
        specular=specular,
    )
    plotter.enable_parallel_projection()
    plotter.camera.position = camera_position
    plotter.camera.focal_point = camera_focal_point
    plotter.camera.up = camera_up
    plotter.reset_camera()
    plotter.hide_axes()

    rendered = plotter.screenshot(return_img=True, transparent_background=True)
    plotter.close()
    return rendered


def mesh_to_polydata(vertices, faces):
    """Triangle mesh (N x 3 vertices, M x 3 faces) as a PyVista PolyData."""
    import pyvista as pv

    faces_pv = np.hstack([np.full((faces.shape[0], 1), 3, dtype=np.int64), faces]).ravel()
    return pv.PolyData(vertices, faces_pv)


def render_mesh(vertices, faces, camera_setup, window_size, *, transparent, max_extent):
    """Shaded white mesh screenshot (RGBA, not yet oriented).

    camera_setup is either meshGridTools' callable camera_setup(plotter, center,
    max_extent) (in this thread) or the CameraScript recorded from it (helper process).
    Formerly the body of meshGridTools._render_mesh_screenshot.
    """
    import pyvista as pv

    pv.OFF_SCREEN = True
    poly = mesh_to_polydata(vertices, faces)
    plotter = pv.Plotter(off_screen=True, window_size=[window_size, window_size])
    if transparent:
        plotter.set_background([0.0, 0.0, 0.0, 0.0])
    else:
        plotter.set_background([0.0, 0.0, 0.0])

    plotter.add_mesh(
        poly,
        color='white',
        smooth_shading=True,
        ambient=0.35,
        diffuse=0.65,
        specular=0.1,
        show_scalar_bar=False,
    )

    center = np.zeros(3, dtype=np.float64)
    if isinstance(camera_setup, CameraScript):
        camera_setup.apply(plotter)
    else:
        camera_setup(plotter, center, max_extent)
    plotter.hide_axes()
    rendered = plotter.screenshot(return_img=True, transparent_background=transparent)
    plotter.close()
    return rendered


# ---------------------------------------------------------------------------
# Camera setups as data
# ---------------------------------------------------------------------------

class CameraScript:
    """A camera_setup(plotter, center, max_extent) call recorded as plain data.

    meshGridTools' camera setups are lambdas over its own helpers, which cannot be sent
    to the helper process. They only set plotter.camera attributes and call
    plotter.enable_parallel_projection(), so they are run once against a recorder here
    and the same steps, with the same values and in the same order, are replayed on the
    real plotter there. A setup that reads from the plotter raises (it would need the
    real one).
    """

    def __init__(self, steps):
        self.steps = list(steps)

    @classmethod
    def record(cls, camera_setup, center, max_extent):
        steps = []
        camera_setup(_RecordingPlotter(steps), center, max_extent)
        return cls(steps)

    def apply(self, plotter):
        for kind, name, value in self.steps:
            if kind == 'set':
                setattr(plotter.camera, name, value)
            else:
                getattr(plotter, name)()


class _RecordingCamera:
    def __init__(self, steps):
        object.__setattr__(self, '_steps', steps)

    def __setattr__(self, name, value):
        self._steps.append(('set', name, value))

    def __getattr__(self, name):
        raise AttributeError(
            f"camera setup reads plotter.camera.{name}; only setting camera values can be "
            f"sent to the VTK render process"
        )


class _RecordingPlotter:
    def __init__(self, steps):
        self._steps = steps
        self.camera = _RecordingCamera(steps)

    def enable_parallel_projection(self):
        self._steps.append(('call', 'enable_parallel_projection', None))


# ---------------------------------------------------------------------------
# Helper process (one spawn worker, kept alive between renders)
# ---------------------------------------------------------------------------

_POOL_IDLE_SECONDS = 180

_pool_lock = threading.Lock()
_pool = None
_pool_active = 0
_pool_idle_timer = None


def _acquire_pool():
    """The helper process pool (created on first use). Raises RuntimeError if it cannot start."""
    global _pool, _pool_active
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    with _pool_lock:
        if _pool_idle_timer is not None:
            _pool_idle_timer.cancel()
        if _pool is None:
            try:
                # spawn, never fork: the engine has threads, and a forked child is not on a
                # main thread Cocoa accepts.
                from . import workerGuard
                # The worker ends itself if the engine dies (pipeline/workerGuard.py): no orphan keeps memory.
                _pool = ProcessPoolExecutor(
                    max_workers=1,
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=workerGuard.guard_worker,
                )
            except (OSError, RuntimeError, ValueError) as exc:
                raise RuntimeError(
                    f"could not start the VTK render process ({type(exc).__name__}: {exc})"
                ) from exc
        _pool_active += 1
        return _pool


def _release_pool(broken=False):
    """Done with the helper for this render. A broken helper is dropped (the next render
    starts a new one); otherwise it shuts down after _POOL_IDLE_SECONDS of no use."""
    global _pool, _pool_active, _pool_idle_timer
    with _pool_lock:
        _pool_active = max(0, _pool_active - 1)
        if broken and _pool is not None:
            _pool.shutdown(wait=False, cancel_futures=True)
            _pool = None
        if _pool is not None and _pool_active == 0:
            _pool_idle_timer = threading.Timer(_POOL_IDLE_SECONDS, _shutdown_idle_pool)
            _pool_idle_timer.daemon = True
            _pool_idle_timer.start()


def _shutdown_idle_pool():
    global _pool
    with _pool_lock:
        if _pool is not None and _pool_active == 0:
            _pool.shutdown(wait=False, cancel_futures=True)
            _pool = None
