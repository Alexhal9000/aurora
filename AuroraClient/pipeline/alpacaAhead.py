"""ALPACA alignment batches: prepare the next subject while the current one aligns (2.0.3+).

Why this exists
---------------
"Align to reference" with ALPACA handles its subjects one after the other, and each one
is a chain of steps that cannot use the whole computer on their own: read and smooth the
scan, extract its surface mesh and that mesh's outer surface (the preparation; mostly one
core, some of it all cores), then the 40 RANSAC tries in worker processes, the volume
warp and the saves. Measured on a real batch (2026-12-11, ~100 Mvox scans): the
preparation is about a third to a half of a subject's time, during which the worker
processes have nothing to do, and during the tries the engine itself only waits.

So the two halves of consecutive subjects are overlapped: while subject i is in its
tries, warp and saves, subject i+1 is prepared in a helper process
(pipeline/alpacaPrepareProcess.py): the operating system shares the cores between the
two, with no fixed split, and the preparation no longer shares the engine's Python lock
with the alignment (on a thread, each slowed the other's Python steps down). If the
helper cannot be used, the work
ahead runs on a background thread of the engine instead (as in the first version;
AURORA_ALPACA_PREPARE_THREAD=1 forces that). Nothing about a subject changes: the same
function prepares it whether it runs ahead or in line
(alpacaPrepare._alpaca_prepare_voxel_subject), every step of it is deterministic, and
what is prepared ahead is used only if the subject's scan file and settings are still
what they were when the preparation started (``key``). Subjects are still aligned,
written and reported strictly in order, each inside its own transaction; the work ahead
only reads the next subject's scan and never writes to the project.

Memory: the resource governor decides everything (pipeline/resourceGovernor.py)
---------------------------------------------------------------------------------
Preparing ahead means two subjects' working memory at once, so it is the governor's
"two scans at a time", with its reserve, its calibration and its crash record:

* plan_workers('alpaca_align', ...) decides once per batch whether memory allows it at
  all (two whole subjects, the worker pool, the helper process and room for the volume
  threads must fit above the reserve). If not, or with one subject, the batch runs exactly as before: one
  subject at a time, a worker pool per subject, nothing registered.
  AURORA_ALPACA_AHEAD=1 forces that; =2 forces a try. After a memory problem with this
  tool the governor holds it to one subject at a time until it has run cleanly again
  (those runs are registered, so that it can tell).
* While it runs, the subject being aligned holds a promise for what it is about to use,
  and it is kept current as the subject learns its real size (resize): its mesh's
  triangle count, then the padding its rotation needs.
* Preparing ahead is optional work: it starts only when its need fits beside those
  promises with memory as it is at that moment (Batch.try_start; it never waits inside
  the governor, and never starts blind), asks again before its two size-dependent
  steps (a scaled volume, the outer surface: without room it stops there and the subject
  finishes its preparation in line), and holds a promise for what it keeps.
* The subject being aligned always comes first. Before its volume warp (the largest
  step, whose size depends on the rotation) it asks for that memory; if it does not fit
  beside the work ahead, it waits for that work to finish, and if it still does not fit,
  what was prepared ahead is dropped and done again later, in line.
* If free memory runs low anyway (the governor steps the batch down), or anything fails
  with an out-of-memory error (in the helper too, or the helper is killed by the
  system), nothing more is prepared ahead in this batch, the worker pool and the helper
  are no longer kept, and the governor remembers it for the next batches. Work ahead that
  is dropped ends its helper at once, so its memory is given back without waiting. A subject
  that failed with an out-of-memory error while work ahead was running is rolled back by
  its transaction and aligned once more, alone.

The formulas below were measured on 2026-12-11 (synthetic scans of 41 and 190 Mvox,
uint8 / uint16 / float32, 4 and 16 volume threads, Open3D 0.20.0; peak resident memory
per step from VmHWM). Every batch prints the governor's "predicted vs measured" line.

Stdlib + NumPy only (no Django): unit-tested in pipeline/tests/test_alpaca_ahead.py.
"""

from __future__ import annotations

import os
import threading
import time

import numpy as np

from . import alpacaPrepareProcess
from . import alpacaRansacWorker
from . import resourceGovernor

GB = 1024 ** 3
TOOL = "alpaca_align"
ENV_VAR = "AURORA_ALPACA_AHEAD"
# 1: the work ahead runs on a thread of the engine, not in the helper process.
THREAD_ENV_VAR = "AURORA_ALPACA_PREPARE_THREAD"

# ---------------------------------------------------------------------------
# Measured memory (bytes). s = bytes per voxel of the subject's stored type.
# ---------------------------------------------------------------------------
# Preparation up to the surface mesh, on top of nothing (the scan itself included):
#   reading the .nii.gz        2 s per voxel while it is read (s kept)
#   background value           s + 2 s + 1  (two near-full copies and a mask)
#   smoothing                  s + 1.6 s    (the smoothed copy and its slabs)
#   marching cubes             2 s + 5.5    (scan, smoothed copy, a float32 copy, the mesh)
# The two "signal to noise" log lines used to add 8 bytes per voxel (np.std's float64
# copy); they are computed in slabs now (mean_over_std) and add nothing.
_MESH_STEP_BYTES_PER_VOXEL = 5.5
_PREPARE_FIXED_BYTES = int(0.2 * GB)
# Outer surface of a mesh (ALPACA.get_outer_mesh, method 4): 475-615 bytes per triangle
# of the input mesh (Open3D copies, the ray scene, the viewpoints prepared ahead).
_OUTER_SURFACE_BYTES_PER_TRIANGLE = 650
_OUTER_SURFACE_FIXED_BYTES = int(0.1 * GB)
# Triangles per voxel before the mesh exists (planning only; the real count replaces it
# as soon as the mesh is there). Measured 0.022 (synthetic) and 0.034 (real skulls).
_TRIANGLES_PER_VOXEL_GUESS = 0.04
# Padded voxels per subject voxel before the rotation is known (planning only). A
# subject scanned roughly like the reference needs 1.2-2.3; any rotation can need more,
# which is why the warp asks again with the real number (before_warp).
_PADDING_GUESS = 2.5
# Volume warp: the padded scan, the reference-sized canvas, the kept block and its band
# (three reference-sized arrays in all) plus ~45 MB per volume thread.
_WARP_THREAD_BYTES = int(0.045 * GB)
_VOLUME_THREADS = 16
# Saves after the warp: the aligned volume, its copy for the parallel gzip writer, and the
# lossy preview copy (float32 and 8-bit volumes at full resolution; less when it is reduced).
_LOSSY_BYTES_PER_VOXEL = 5
_LATE_FIXED_BYTES = int(0.3 * GB)
# Room the volume threads (smoothing, warp, gzip) keep for themselves: they size
# themselves from the governor's budget, which already has this batch's promises taken
# off, so the plan leaves this much unpromised or they would run on fewer threads.
_THREAD_ROOM_BYTES = 2 * GB
# The helper process itself, between subjects (Python, NumPy, SciPy, scikit-image, Open3D
# loaded): 0.28-0.3 GB measured; a subject's working memory in it is the job's promise.
_HELPER_BYTES = int(0.5 * GB)


def prepare_bytes(file_voxels, itemsize, zoom=1.0):
    """Peak memory of one subject's preparation up to its surface mesh (scan included).
    file_voxels: voxels in the scan file; zoom: voxel-size factor applied after loading."""
    n0 = float(file_voxels)
    n = n0 * float(zoom) ** 3
    s = float(itemsize)
    return max(
        n0 * (3 * s + 1),                      # read, background value
        n0 * s + n * s,                        # resampling to the reference voxel size
        n * (2 * s + _MESH_STEP_BYTES_PER_VOXEL),   # smoothing, marching cubes
    ) + _PREPARE_FIXED_BYTES


def rescaled_prepare_bytes(voxels, itemsize, scale):
    """prepare_bytes once a centroid-size scale is known: the scan and its scaled copy,
    then smoothing and marching cubes on the scaled volume."""
    n = float(voxels)
    scaled = n * float(scale) ** 3
    s = float(itemsize)
    return max(n * s + scaled * s, scaled * (2 * s + _MESH_STEP_BYTES_PER_VOXEL)) + _PREPARE_FIXED_BYTES


def outer_surface_bytes(n_triangles):
    """Working memory of the outer-surface extraction of a mesh with n_triangles."""
    return float(n_triangles) * _OUTER_SURFACE_BYTES_PER_TRIANGLE + _OUTER_SURFACE_FIXED_BYTES


def held_bytes(*arrays):
    """What a prepared subject keeps: its arrays as they are."""
    return float(sum(int(getattr(a, "nbytes", 0) or 0) for a in arrays if a is not None))


def warp_bytes(subject_voxels, itemsize, padded_voxels, reference_voxels, reference_itemsize):
    """Peak memory from the padding to the last save of one subject (its scan included)."""
    n, p, r = float(subject_voxels), float(padded_voxels), float(reference_voxels)
    s, sr = float(itemsize), float(reference_itemsize)
    padding = s * (n + p)
    warp = s * p + r * (sr + 2 * s) + _VOLUME_THREADS * _WARP_THREAD_BYTES
    saves = r * sr + max(r * sr, r * _LOSSY_BYTES_PER_VOXEL)
    return max(padding, warp, saves) + _LATE_FIXED_BYTES


def subject_bytes(file_voxels, itemsize, zoom, reference_voxels, reference_itemsize, outer_surface):
    """One subject's largest working memory, as far as it can be known before it is read
    (the plan's "per scan" figure; the running promises use the real numbers)."""
    n = float(file_voxels) * float(zoom) ** 3
    prepare = prepare_bytes(file_voxels, itemsize, zoom)
    if outer_surface:
        prepare = max(prepare, n * itemsize + outer_surface_bytes(n * _TRIANGLES_PER_VOXEL_GUESS))
    return max(prepare, warp_bytes(n, itemsize, n * _PADDING_GUESS, reference_voxels, reference_itemsize))


def pool_bytes():
    """What the batch's RANSAC worker pool may hold (the batch's shared memory): the most
    workers alpacaRansacWorker starts for ALPACA's tries on this machine, at its
    per-worker figure for ordinary clouds."""
    return (alpacaRansacWorker.cpu_workers(alpacaRansacWorker.ALPACA_TRIES)
            * alpacaRansacWorker._WORKER_RAM_GB * 1e9)


def mean_over_std(volume, slab_voxels=8_000_000):
    """np.mean(volume) / np.std(volume) for the "signal to noise" log lines, computed in
    slabs along the first axis: np.std copies the whole volume as float64 (8 bytes per
    voxel, the largest allocation of the preparation). Log lines only: the value can
    differ from NumPy's in its last digits (float64 sums in another order)."""
    volume = np.asarray(volume)
    if volume.size == 0:
        return float("nan")
    rows = max(1, int(slab_voxels // max(1, volume[:1].size)))
    total = 0.0
    for start in range(0, volume.shape[0], rows):
        total += float(np.sum(volume[start:start + rows], dtype=np.float64))
    mean = total / volume.size
    squares = 0.0
    for start in range(0, volume.shape[0], rows):
        delta = volume[start:start + rows].astype(np.float64)
        delta -= mean
        squares += float(np.sum(delta * delta))
    std = (squares / volume.size) ** 0.5
    return mean / std if std else float("inf")


class NotNow(Exception):
    """Raised by a preparation that was told to stop (no memory for its next step, or the
    batch no longer wants it). Never reaches the user: the subject is prepared in line."""


class _Job:
    """The preparation of one subject ahead of its turn."""

    def __init__(self, name, facts):
        self.name = name
        self.facts = facts
        self.state = "waiting"        # waiting -> running -> done | failed | cancelled
        self.bytes = 0.0              # the promise it holds now
        self.result = None
        self.log_lines = []
        self.seconds = 0.0
        self.cancel = threading.Event()
        self.lock = threading.Lock()
        self.thread = None


class AheadBatch:
    """One "Align to reference" request's ALPACA subjects, with the next subject
    prepared ahead when the governor allows it. See the module doc.

        ahead = AheadBatch(names, describe, prepare, reference_voxels=..., ...)
        for idx, name in ahead.subjects():          # instead of enumerate(names)
            try:
                with subject_transaction(...):
                    prepared = ahead.take(name, facts)      # prepared ahead and still valid, or None
                    ...                                     # or prepare in line, claim=ahead.claim
                    ahead.start_next(idx)                   # before the RANSAC tries
                    ...
                    ahead.before_warp(warp_bytes(...))      # the rotation is known
            except Exception as exc:
                if ahead.retry_alone(exc):
                    continue
                ...
        ahead.close()

    helper_target: "package.module:function" with the same signature as prepare (after
        the name and facts, helper_args), run in the helper process; None for the thread.

    describe(name) -> facts dict or None (not a subject that can be prepared ahead):
        {"key": hashable, "voxels": int, "itemsize": int, "zoom": float, ...}; "key" says
        what the preparation depends on (scan file identity, threshold, voxel size...).
    prepare(name, facts, claim, log) -> dict with at least "key" and "held_bytes"; calls
        claim(bytes) before its size-dependent steps and stops (NotNow) or skips the step
        when it returns False.
    """

    def __init__(self, names, describe, prepare, reference_voxels=0, reference_itemsize=2,
                 outer_surface=False, enabled=True, on_wait=None, log=print,
                 helper_target=None, helper_args=()):
        self.names = list(names)
        self._describe = describe
        self._prepare = prepare
        self._helper_target = helper_target
        self._helper_args = tuple(helper_args)
        self._helper = None
        self._on_wait = on_wait
        self._log = log
        self._reference_voxels = int(reference_voxels or 0)
        self._reference_itemsize = int(reference_itemsize or 1)
        self._outer_surface = bool(outer_surface)
        self.active = False
        self._governed = None
        self._generator = None
        self._job = None              # work ahead for the next subject
        self._prepared = None         # finished job for the subject that is starting
        self._main_bytes = 0.0        # promise of the subject being aligned
        self._current = None
        self._overlapped = False      # work ahead was booked beside the current subject
        self._ahead = False           # the plan allows work ahead (two subjects' memory)
        self._off = False             # no more work ahead in this batch
        self._retry = False
        self._retried = None
        self._facts = {}
        self._pool_bytes = 0
        self._batch = None
        self.tier = None
        if enabled and len(self.names) >= 2:
            self._plan()

    # -- the plan -------------------------------------------------------------------

    def _safe_describe(self, name):
        try:
            return self._describe(name)
        except Exception as exc:  # noqa: BLE001 - an unreadable subject is simply not prepared ahead
            self._log(f"[ALPACA ahead] {name} cannot be prepared ahead ({type(exc).__name__}: {exc})")
            return None

    def _subject_bytes(self, facts):
        return subject_bytes(facts["voxels"], facts["itemsize"], facts.get("zoom", 1.0),
                             self._reference_voxels, self._reference_itemsize, self._outer_surface)

    def _plan(self):
        peaks = []
        for name in self.names:
            facts = self._safe_describe(name)
            if facts is not None:
                self._facts[name] = facts
                peaks.append(self._subject_bytes(facts))
        if len(peaks) < 2:
            return
        self._pool_bytes = pool_bytes()
        use_helper = bool(self._helper_target) and os.environ.get(THREAD_ENV_VAR, "").strip() != "1"
        shared = self._pool_bytes + (_HELPER_BYTES if use_helper else 0)
        workers, tier = resourceGovernor.plan_workers(
            TOOL, len(peaks), max(peaks), 2, ENV_VAR, task="subject",
            shared_bytes=shared + _THREAD_ROOM_BYTES,
        )
        self.tier = tier
        held_back = resourceGovernor.worker_cap(TOOL) is not None
        if workers < 2 and not held_back:
            self._log(f"[ALPACA ahead] one subject at a time, as before: {tier.get('reason')}")
            return
        # After a memory problem the governor holds this tool to one subject at a time
        # until it has run cleanly again. Those runs are still registered (a batch of
        # one at a time), or the governor would never see them and never lift the cap.
        self._ahead = workers >= 2
        # The threads' room was part of the decision only; the batch promises the pool
        # and the helper.
        tier["shared_bytes"] = float(shared if self._ahead else 0)
        self._batch = resourceGovernor.batch_for(TOOL, workers, tier, len(self.names))
        self.active = True
        where = "on a thread"
        if self._ahead and use_helper:
            try:
                self._helper = alpacaPrepareProcess.PrepareHelper(
                    preload=self._helper_target.partition(":")[0])
                self._helper.start()      # it loads its libraries while the first subject is prepared
                where = "in a helper process"
            except Exception as exc:  # noqa: BLE001 - the thread does the same work
                self._helper = None
                self._log(f"[ALPACA ahead] the helper process could not start "
                          f"({type(exc).__name__}: {exc}); preparing on a thread instead")
        if self._ahead:
            self._log(f"[ALPACA ahead] the next subject is prepared {where} while the current one "
                      f"aligns, and the RANSAC workers are kept between subjects: {tier.get('reason')}")
        else:
            self._log(f"[ALPACA ahead] one subject at a time: {tier.get('reason')}")

    # -- the loop -------------------------------------------------------------------

    def subjects(self):
        """(idx, name) for every subject, in order; a subject that is to be aligned again
        alone (retry_alone) is given a second time."""
        self._generator = self._subjects()
        return self._generator

    def _subjects(self):
        if not self.active:
            yield from enumerate(self.names)
            return
        with self._batch as governed:
            self._governed = governed
            try:
                idx = 0
                while idx < len(self.names):
                    name = self.names[idx]
                    self._begin_subject(idx, name)
                    try:
                        yield idx, name
                    finally:
                        self._end_subject()
                    if self._retry:
                        self._retry = False
                        continue
                    idx += 1
            finally:
                self._drop_job(self._job)
                self._job = None
                self._drop_job(self._prepared)
                self._prepared = None
                self.active = False
                self._close_helper()
                try:
                    alpacaRansacWorker.shutdown_kept_pool()
                except Exception:  # noqa: BLE001 - the idle timer closes it otherwise
                    pass

    def _close_helper(self):
        helper, self._helper = self._helper, None
        if helper is not None:
            try:
                helper.close()
            except Exception:  # noqa: BLE001 - it ends with the engine otherwise (workerGuard)
                pass

    def close(self):
        """End of the batch (also reached when the loop is left early)."""
        generator, self._generator = self._generator, None
        if generator is not None:
            generator.close()

    def _begin_subject(self, idx, name):
        job, self._job = self._job, None
        self._prepared = None
        self._current = name
        if job is not None:
            if job.name == name:
                self._settle(job, idx)
                if job.state == "done":
                    self._prepared = job
            if self._prepared is None:
                self._drop_job(job)
        self._overlapped = False
        if self._prepared is not None:
            # Its promise passes from the work ahead to the subject itself.
            start_bytes = self._prepared.bytes
            self._governed.finish(self._prepared.bytes, completed=False)
            self._prepared.bytes = 0.0
        else:
            facts = self._facts.get(name)
            start_bytes = (prepare_bytes(facts["voxels"], facts["itemsize"], facts.get("zoom", 1.0))
                           if facts else self._governed.peak_bytes)
        self._governed.start(start_bytes)
        self._main_bytes = float(start_bytes)

    def _end_subject(self):
        self._governed.finish(self._main_bytes)
        self._main_bytes = 0.0
        self._current = None

    # -- work ahead -----------------------------------------------------------------

    def _usable(self):
        return self.active and self._ahead and not self._off and not self._governed.narrowed

    def start_next(self, idx):
        """Start preparing subject idx+1 (called when subject idx is about to be aligned)."""
        if not self._usable() or self._job is not None or idx + 1 >= len(self.names):
            return
        name = self.names[idx + 1]
        facts = self._safe_describe(name)
        if facts is None:
            return
        job = _Job(name, facts)
        job.thread = threading.Thread(target=self._run_job, args=(job,),
                                      name="aurora-alpaca-ahead", daemon=True)
        self._job = job
        job.thread.start()

    def _run_job(self, job):
        facts = job.facts
        need = prepare_bytes(facts["voxels"], facts["itemsize"], facts.get("zoom", 1.0))
        # Wait for room (never inside the governor): the subject being aligned frees
        # memory as it goes, and cancels this when it gets to the next subject first.
        while True:
            with job.lock:
                if job.cancel.is_set() or not self._usable():
                    job.state = "cancelled"
                    return
                if self._governed.try_start(need):
                    job.state, job.bytes = "running", float(need)
                    self._overlapped = True
                    break
            job.cancel.wait(resourceGovernor.SAMPLE_SECONDS)

        def claim(new_bytes):
            if job.cancel.is_set() or not self._usable():
                return False
            if self._governed.resize(job.bytes, new_bytes):
                job.bytes = float(new_bytes)
                return True
            return False

        def reserve(new_bytes):
            # The handover from the helper: what it keeps plus its largest array once
            # more, for a moment. Always below the preparation's own peak, which it held
            # a moment earlier, so it is booked without asking.
            self._governed.resize(job.bytes, new_bytes, force=True)
            job.bytes = float(new_bytes)

        started = time.perf_counter()
        state = "failed"
        helper = self._helper
        try:
            self._log(f"[ALPACA ahead] preparing {job.name} while {self._current} is aligned"
                      + (" (helper process)" if helper is not None else ""))
            # Its log lines are kept and printed when the subject's turn comes (take), so
            # the engine log still reads one subject after the other.
            def collect(*parts):
                job.log_lines.append(" ".join(str(part) for part in parts))

            if helper is not None:
                try:
                    job.result = helper.run(self._helper_target,
                                            (job.name, facts) + self._helper_args,
                                            claim, reserve, collect, job.cancel)
                except alpacaPrepareProcess.Stopped as stop:
                    raise NotNow(str(stop))
                except alpacaPrepareProcess.Cancelled:
                    raise NotNow("cancelled")
                except alpacaPrepareProcess.HelperError as error:
                    if error.memory_error:
                        raise MemoryError(str(error))
                    for line in error.details.rstrip().splitlines():
                        job.log_lines.append(line)
                    raise
                except alpacaPrepareProcess.HelperGone as gone:
                    if gone.killed:
                        raise MemoryError(f"the helper process was killed by the system "
                                          f"(out of memory?) while preparing {job.name}")
                    # It crashed: whatever made it crash would do the same on a thread.
                    self._off = True
                    self._log(f"[ALPACA ahead] the helper process stopped (exit code "
                              f"{gone.exitcode}); one subject at a time for the rest of this batch.")
                    raise
            else:
                job.result = self._prepare(job.name, facts, claim, collect)
            if job.cancel.is_set():
                raise NotNow("cancelled")
            kept = float(job.result.get("held_bytes") or 0)
            if kept > 0 and kept < job.bytes:
                self._governed.resize(job.bytes, kept)
                job.bytes = kept
            state = "done"
        except NotNow as stop:
            state = "cancelled"
            self._log(f"[ALPACA ahead] {job.name} is prepared in line instead ({stop})")
        except BaseException as exc:  # noqa: BLE001 - the subject is prepared in line and reports its own errors
            if resourceGovernor.is_memory_error(exc):
                self._memory_problem(f"preparing {job.name} ahead ran out of memory")
            else:
                self._log(f"[ALPACA ahead] preparing {job.name} ahead failed "
                          f"({type(exc).__name__}: {exc}); it is prepared in line instead")
        finally:
            job.seconds = time.perf_counter() - started
            with job.lock:
                if state != "done":
                    job.result = None
                    self._governed.finish(job.bytes, completed=False)
                    job.bytes = 0.0
                job.state = state

    def _settle(self, job, idx=None):
        """Wait for work ahead that is running; cancel it if it has not started."""
        with job.lock:
            if job.state == "waiting":
                job.cancel.set()
            running = job.state == "running"
        if running and self._on_wait is not None and idx is not None:
            try:
                self._on_wait(idx, job.name)
            except Exception:  # noqa: BLE001 - a progress message must never stop the batch
                pass
        if job.thread is not None:
            job.thread.join()

    def _drop_job(self, job):
        """Stop and forget work ahead; its memory and its promise are given back."""
        if job is None:
            return
        with job.lock:
            job.cancel.set()
        if job.thread is not None:
            job.thread.join()
        with job.lock:
            job.result = None
            if job.bytes:
                self._governed.finish(job.bytes, completed=False)
                job.bytes = 0.0
            if job.state == "done":
                job.state = "cancelled"

    def take(self, name, facts):
        """What was prepared ahead for `name`, if it is still valid for `facts` (the
        subject's facts as they are now); None otherwise (prepare it in line)."""
        job, self._prepared = self._prepared, None
        if not self.active:
            return None
        if facts is not None:
            self._facts[name] = facts
        if job is None:
            if facts is not None:
                self.claim(prepare_bytes(facts["voxels"], facts["itemsize"], facts.get("zoom", 1.0)))
            return None
        result = job.result
        job.result = None
        if job.name != name or facts is None or result is None or result.get("key") != facts.get("key"):
            self._log(f"[ALPACA ahead] {name} changed since it was prepared ahead; preparing it again")
            result = None
            self.claim(prepare_bytes(facts["voxels"], facts["itemsize"], facts.get("zoom", 1.0))
                       if facts else self._governed.peak_bytes)
            return None
        self._log(f"[ALPACA ahead] {name} was prepared ahead ({job.seconds:.1f} s, during the "
                  f"previous subject); its preparation log follows")
        for line in job.log_lines:
            self._log(line)
        return result

    # -- the subject being aligned ----------------------------------------------------

    def room(self):
        """Bytes the subject being aligned may still use now, above the reserve and what
        the work ahead was promised; None when memory cannot be read. What the subject
        already holds is not free any more, so it is not counted twice."""
        memory = resourceGovernor.memory_now()
        if memory is None:
            return None
        if not self.active or self._governed is None:
            return resourceGovernor.memory_budget_bytes()
        room = memory["available"] - resourceGovernor.reserve_bytes(memory["total"])
        job = self._job
        if job is not None:
            room -= job.bytes * self._governed.factor
        return max(0.0, float(room))

    def claim(self, new_bytes):
        """The subject being aligned will use `new_bytes` from here on (it runs in any
        case; the promise only tells everything else). Always True."""
        if self.active and self._governed is not None:
            self._governed.resize(self._main_bytes, new_bytes, force=True)
            self._main_bytes = float(new_bytes)
        return True

    def before_warp(self, new_bytes):
        """The subject being aligned needs `new_bytes` for its warp and saves. Work ahead
        gives way: it is waited for if needed, and dropped if that is still not enough."""
        if not self.active:
            return
        governed = self._governed
        if governed.resize(self._main_bytes, new_bytes):
            self._main_bytes = float(new_bytes)
            return
        job = self._job
        if job is not None:
            self._log(f"[ALPACA ahead] the warp of {self._current} needs "
                      f"{new_bytes / GB:.1f} GB: waiting for the work ahead on {job.name}")
            self._settle(job)
            if not governed.resize(self._main_bytes, new_bytes):
                self._log(f"[ALPACA ahead] still not enough room: {job.name} will be "
                          f"prepared again in line")
                self._drop_job(job)
                self._job = None
            else:
                self._main_bytes = float(new_bytes)
                return
        self.claim(new_bytes)

    def ransac_pool(self):
        """Worker-pool options for this subject's RANSAC tries (ALPACA's ``ransac_pool``),
        or None for a pool per subject, as before."""
        if not self._usable():
            return None
        return {"keep": True, "promised_bytes": int(self._pool_bytes * self._governed.factor)}

    # -- memory problems ----------------------------------------------------------------

    def _memory_problem(self, why):
        if self._off:
            return
        self._off = True
        governed = self._governed
        if governed is not None:
            governed.memory_errors += 1    # the governor's record: fewer at once next time
        self._log(f"[ALPACA ahead] {why}: one subject at a time for the rest of this batch.")
        self._close_helper()
        try:
            alpacaRansacWorker.shutdown_kept_pool()
        except Exception:  # noqa: BLE001 - the idle timer closes it otherwise
            pass

    def retry_alone(self, exc):
        """True when the current subject failed with an out-of-memory error while work
        ahead was booked beside it: its transaction has rolled it back, the work ahead is
        dropped, and subjects() gives the same subject again, alone (once)."""
        if not self.active or self._current is None or self._retried == self._current:
            return False
        if not self._overlapped or not resourceGovernor.is_memory_error(exc):
            return False
        self._memory_problem(f"{self._current} ran out of memory while {getattr(self._job, 'name', 'the next subject')} "
                             f"was prepared ahead; it is aligned again alone")
        self._drop_job(self._job)
        self._job = None
        self._retried = self._current
        self._retry = True
        return True
