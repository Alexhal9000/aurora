"""Run ALPACA's RANSAC tries in parallel worker processes (Aurora 1.9.4+).

ALPACA rigid alignment (ALPACA._align_landmarks_to_mesh_impl) builds one normalized
reference/subject point-cloud pair and then makes ``n_ransac_attempts`` (40) independent
RANSAC tries on it, each with its own seed and jittered normal/FPFH/RANSAC radii. The
tries are then scored together (Otsu split of the burn-in NN distances, composite score).
Nothing in one try depends on another, but they used to run one after the other, and
parts of every try are single-core (orient_normals_consistent_tangent_plane, the 180°
axis test), so a many-core machine sat mostly idle (low total CPU % on Windows).

This module holds the body of one try, unchanged in substance, so the same code runs
either in the engine (serial) or in a pool of worker processes:

    from pipeline import alpacaRansacWorker as rw
    results = rw.run_ransac_attempts(source_points, target_points, plans, max_iter, conf)
    results[i]["transformation"], results[i]["log"]

Each try gets the same inputs it had before: the normalized full-resolution point
arrays (a few thousand points, ~120 KB each, copied to every worker once per try; no
shared memory is needed at this size), the seed, and the jittered parameters, which the
caller still draws in try order from that seed. Results come back in try order, and each
try's printed lines are returned and printed by the caller, so the log reads as before.

Parallel runs use a ``spawn`` pool (not ``fork``: Open3D's OpenMP runtime is not safe to
fork once it has started threads), with the cores split between workers through
OMP_NUM_THREADS so they do not oversubscribe the CPU. Worker count is capped by cores,
free RAM and a hard maximum; with 1 worker (2-core machines) the tries run in the engine.
AURORA_ALPACA_WORKERS=N forces N workers (1 = the previous serial behaviour). If the
pool cannot start or a worker dies, the remaining tries run serially and the alignment
continues.

Results are statistically equivalent to the serial loop, not bit-identical: like before,
seeds come from the wall clock and Open3D's RANSAC draws its own samples, so two runs of
the serial loop already differed.
"""

from __future__ import annotations

import os
import threading
import time

import numpy as np

# Exact-NN query threads for _nearest_neighbors (-1 = all cores). Workers set it to their
# own share of the cores in _init_worker so N workers do not each use every core.
_NN_WORKERS = -1

# ALPACA's RANSAC tries per subject (ALPACA._align_landmarks_to_mesh_impl, n_ransac_attempts).
ALPACA_TRIES = 40


def spare_threads(logical):
    """Logical CPUs left to everything else (the engine, the system, the next subject's
    preparation of the next subject): 2 from 16 up, 1 from 6 up."""
    if logical >= 16:
        return 2
    if logical >= 6:
        return 1
    return 0


def even_rounds(n_tasks, most):
    """The fewest workers (at most `most`) that still finish n_tasks in the fewest rounds:
    the tries run in equal rounds instead of a full round and a mostly idle last one
    (40 tries: 30 workers would take 2 rounds, like 20; 20 use less memory and leave the
    other cores free)."""
    n_tasks = max(1, int(n_tasks))
    most = max(1, min(int(most), n_tasks))
    rounds = -(-n_tasks // most)
    return -(-n_tasks // rounds)


def cpu_workers(n_tasks, logical=None):
    """Workers for n_tasks tries when memory is no limit: one per logical CPU (a few left
    free), in even rounds. 32 logical CPUs: 20 workers (2 rounds of 40 tries); 16: 14 (3);
    12: 10 (4); 8: 7 (6); 4: 4 (10)."""
    logical = int(logical or os.cpu_count() or 1)
    return even_rounds(n_tasks, max(1, logical - spare_threads(logical)))
# Rough resident memory per worker (Python + NumPy + SciPy + Open3D + clouds), used only to
# keep the pool small on machines that are short of free RAM. This is the floor for small
# clouds; plan_pool adds the per-point cost below for large ones.
_WORKER_RAM_GB = 0.5
# Resident memory one worker needs at rest (interpreter + NumPy + SciPy + Open3D imported).
_WORKER_BASE_RAM_GB = 0.3
# Extra resident memory per cloud point during one try (normals + the k=100 tangent-plane
# graph of orient_normals_consistent_tangent_plane, FPFH, RANSAC correspondences).
# Measured 2026-11-26 with Open3D 0.20.0 (5000-point reference, peak RSS per try):
# +48 MB at 5k subject points, +214 MB at 50k, +854 MB at 200k, i.e. ~4.3 KB per point,
# linear. The subject's point count is 5000 x (subject vertices / reference vertices), so
# a subject mesh 40x denser than the reference makes every worker ~1.1 GB, not 0.5 GB.
_WORKER_RAM_BYTES_PER_POINT = 4.5e3

# Resource tier levels for the "Optimized" capsule on the progress bar (beta testers only in
# the UI). Same strings as torchCompute.RESOURCE_TIER_* (DINO-Reg) and Background Offset;
# repeated here rather than imported because this module is loaded in every spawned worker
# and must not pull in torch.
_TIER_GENEROUS = "generous"
_TIER_STANDARD = "standard"
_TIER_LIMITED = "limited"


# ---------------------------------------------------------------------------
# Shared helpers (also used by ALPACA.py in the engine)
# ---------------------------------------------------------------------------

def _nearest_neighbors(target_points, query_points):
    """Exact Euclidean 1-NN of every query point among target_points.

    Vectorised replacement for the per-point ``KDTreeFlann.search_knn_vector_3d(p, 1)``
    loops used in scoring. Both are exact nearest-neighbour searches, so distances are
    identical; only an exact distance tie could resolve to a different (equidistant)
    index. The query runs in C on several cores instead of one Python call per point,
    which was a single-core hot spot repeated for every RANSAC try.

    Returns (distances, indices) as float64 / int64 arrays of len(query_points).
    """
    from scipy.spatial import cKDTree

    target_points = np.asarray(target_points, dtype=np.float64)
    query_points = np.asarray(query_points, dtype=np.float64).reshape(-1, 3)
    if len(target_points) == 0 or len(query_points) == 0:
        return (np.full(len(query_points), np.inf, dtype=np.float64),
                np.zeros(len(query_points), dtype=np.int64))
    dist, idx = cKDTree(target_points).query(query_points, k=1, workers=_NN_WORKERS)
    return np.asarray(dist, dtype=np.float64), np.asarray(idx, dtype=np.int64)


def estimate_oriented_normals(pcd, random_params, log=print):
    """Normals for one try: hybrid KD search at the try's jittered radius, then a globally
    consistent orientation over the tangent-plane graph (k=100; deterministic for given
    points and radius). Modifies pcd in place. Estimation errors are printed and ignored
    as in the original loop; orientation errors propagate."""
    import open3d as o3d

    try:
        pcd.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(
                radius=random_params["normal_search_radius"],
                max_nn=random_params["max_nn_normals"]))
    except Exception as e:
        log(f"Error estimating normals: {str(e)}")
    pcd.orient_normals_consistent_tangent_plane(100)


def test_axis_rotations(source_pcd, target_pcd, initial_transformation, description="", log=print):
    """
    Tests 180-degree rotations around each axis to handle symmetry issues.
    This addresses the common problem where anatomically symmetric structures
    can result in upside-down alignments that are mathematically valid but
    anatomically incorrect.

    IMPORTANT: These are pure 180° rotations, NOT reflections. This preserves
    the anatomical validity while testing different orientations that could
    arise from symmetry in the alignment process.

    Mathematical note: The group of 180° rotations around coordinate axes
    contains exactly 4 distinct elements: {I, R_x, R_y, R_z}. All combinations
    of these rotations reduce to one of these four basic rotations.

    Args:
        source_pcd: source point cloud
        target_pcd: target point cloud
        initial_transformation: 4x4 transformation matrix to test rotations on
        description: string for debug output
        log: print-like callable for the debug output

    Returns:
        best_transformation: 4x4 transformation matrix with best rotation applied
    """
    import copy

    log(f"Testing 180° axis rotations for {description}...")

    # Create rotation matrices for 180-degree rotations around each axis
    # These are proper rotations, NOT reflections - anatomically safe
    rot_x_180 = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
    rot_y_180 = np.array([[-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
    rot_z_180 = np.array([[-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])

    # Test only the 4 distinct 180° rotations (combinations are redundant)
    transformations_to_test = [
        ("original", initial_transformation),
        ("rot_x_180", rot_x_180 @ initial_transformation),
        ("rot_y_180", rot_y_180 @ initial_transformation),
        ("rot_z_180", rot_z_180 @ initial_transformation)
    ]

    for name, transform in transformations_to_test:
        log(f"{name}:")
        for i in range(4):
            row = transform[i, :]
            log(f"  [{row[0]:8.4f} {row[1]:8.4f} {row[2]:8.4f} {row[3]:8.4f}]")


    best_transformation = initial_transformation
    best_score = -1
    best_name = "original"

    # Check if both point clouds have normals
    if not (source_pcd.has_normals() and target_pcd.has_normals()):
        log("  Warning: Point clouds missing normals. Returning original transformation.")
        return best_transformation

    target_points = np.asarray(target_pcd.points)
    target_normals = np.asarray(target_pcd.normals)

    for name, test_transform in transformations_to_test:
        # Transform source and compute normal consistency
        source_test = copy.deepcopy(source_pcd)
        source_test.transform(test_transform)
        source_normals = np.asarray(source_test.normals)
        source_points = np.asarray(source_test.points)

        # Normal consistency = mean |n_src · n_tgt(NN)| over all source points
        # (vectorised exact 1-NN; same quantity as the former per-point loop).
        if len(source_points) > 0 and len(target_points) > 0:
            _, nn_idx = _nearest_neighbors(target_points, source_points)
            normal_alignment = np.abs(
                np.einsum("ij,ij->i", source_normals, target_normals[nn_idx])
            )
            normal_consistency = float(np.mean(normal_alignment))
        else:
            normal_consistency = 0.0

        log(f"  {name}: normal_consistency={normal_consistency:.4f}")

        if normal_consistency > best_score:
            best_score = normal_consistency
            best_transformation = test_transform
            best_name = name

    log(f"Best rotation: {best_name} with normal consistency: {best_score:.4f}")
    return best_transformation


# ---------------------------------------------------------------------------
# One RANSAC try
# ---------------------------------------------------------------------------

def run_ransac_attempt(source_points, target_points, plan, max_iteration, confidence):
    """One ALPACA RANSAC try on the normalized full-resolution clouds.

    plan: dict with "attempt" (1-based), "seed" and "random_params" (as drawn by the
    caller). Same steps as the former in-loop body: normals + consistent orientation on
    both clouds, single-scale FPFH, Porto-style feature RANSAC (mutual filter, edge-length
    and distance checkers), then the 180° axis test. The caller records the try's burn-in
    NN-distance column from the returned transform, as before.

    Returns {"transformation", "fitness", "seconds", "log"}.
    """
    import open3d as o3d

    t0 = time.perf_counter()
    lines = []
    log = lines.append
    random_params = plan["random_params"]
    # The serial loop seeded NumPy's global RNG per try; keep that for anything that uses it.
    np.random.seed(plan["seed"])

    source_pcd_full = o3d.geometry.PointCloud()
    source_pcd_full.points = o3d.utility.Vector3dVector(np.asarray(source_points, dtype=np.float64))
    target_pcd_full = o3d.geometry.PointCloud()
    target_pcd_full.points = o3d.utility.Vector3dVector(np.asarray(target_points, dtype=np.float64))

    # Normals on full-res clouds: dense neighborhoods → stable FPFH (Porto-style single resolution for RANSAC).
    # Propagate a globally consistent normal orientation using the tangent-plane
    # graph.  orient_normals_consistent_tangent_plane has no seed parameter, so
    # results are deterministic given the point positions and k=100 neighbours.
    estimate_oriented_normals(source_pcd_full, random_params, log=log)
    estimate_oriented_normals(target_pcd_full, random_params, log=log)

    # Single-scale FPFH at a radius proportional to the cloud diagonal (Porto-style).
    # A semi-global radius (5 × voxel_size) captures enough shape context to distinguish
    # points on smooth anatomy (e.g., embryo heads) where purely local radii produce
    # identical descriptors everywhere and break correspondence matching.
    try:
        source_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
            source_pcd_full,
            o3d.geometry.KDTreeSearchParamHybrid(
                radius=random_params["fpfh_radius"],
                max_nn=random_params["max_nn_fpfh"]))
        target_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
            target_pcd_full,
            o3d.geometry.KDTreeSearchParamHybrid(
                radius=random_params["fpfh_radius"],
                max_nn=random_params["max_nn_fpfh"]))
    except Exception as e:
        log(f"Error computing FPFH features: {str(e)}")
        source_fpfh = None
        target_fpfh = None

    # Porto-style RANSAC: pass FPFH Feature objects directly and let Open3D handle
    # correspondence sampling internally.  mutual_filter=True enforces mutual nearest
    # neighbour (eliminates ambiguous matches without the over-aggressive ratio test).
    # EdgeLength checker adds geometric consistency: the ratio of matched edge lengths
    # must agree to within 10 %, which reliably rejects incorrect correspondences even
    # on smooth surfaces where descriptor distances alone are uninformative.
    transformation = None
    fitness = 0.0
    if source_fpfh is not None and target_fpfh is not None:
        try:
            ransac_result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
                source_pcd_full, target_pcd_full,
                source_fpfh, target_fpfh,
                mutual_filter=True,
                max_correspondence_distance=random_params["ransac_max_correspondence_distance"],
                estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=False),
                ransac_n=random_params["ransac_n"],
                checkers=[
                    o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
                    o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(
                        random_params["ransac_max_correspondence_distance"]),
                ],
                criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(
                    max_iteration=int(max_iteration),
                    confidence=float(confidence),
                )
            )
            transformation = np.asarray(ransac_result.transformation).copy()
            fitness = float(ransac_result.fitness)
            log(f"DEBUG: current_ransac.fitness: {ransac_result.fitness}")
        except Exception as e:
            log(f"Error during RANSAC: {str(e)}")

    if transformation is None:
        log("Warning: RANSAC failed. Using identity transformation as fallback.")
        transformation = np.eye(4)
        fitness = 0.0

    # AXIS FLIP TESTING: Test flipped orientations to handle symmetry issues
    # This addresses cases where the scan gets aligned upside-down due to symmetry
    log("Testing axis rotations for RANSAC result...")
    transformation = test_axis_rotations(
        source_pcd_full, target_pcd_full,
        transformation,
        "RANSAC result",
        log=log,
    )
    transformation = np.asarray(transformation, dtype=np.float64).copy()

    return {
        "transformation": transformation,
        "fitness": fitness,
        "seconds": time.perf_counter() - t0,
        "log": lines,
    }


# ---------------------------------------------------------------------------
# Pool
# ---------------------------------------------------------------------------

def _init_worker(threads):
    """Runs first in each spawned worker, before Open3D is imported there, so the OpenMP
    runtime starts with this worker's share of the cores."""
    global _NN_WORKERS
    try:
        # The worker ends itself if the engine dies (pipeline/workerGuard.py): no orphan keeps memory.
        from pipeline import workerGuard
        workerGuard.guard_worker()
    except Exception:  # noqa: BLE001 - a worker without the guard still works
        pass
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = str(threads)
    _NN_WORKERS = threads
    import open3d  # noqa: F401  (load once per worker, with the thread limits above)


def _worker_task(args):
    return run_ransac_attempt(*args)


def plan_pool(n_tasks, n_points=0):
    """(workers, threads_per_worker) for n_tasks tries on this machine.

    See plan_pool_with_tier, which also returns the resource tier of that choice.
    """
    workers, threads, _tier = plan_pool_with_tier(n_tasks, n_points)
    return workers, threads


# ---------------------------------------------------------------------------
# A pool kept between the subjects of one batch
# ---------------------------------------------------------------------------
# Starting a pool costs every worker an Open3D import; a batch that aligns many subjects
# paid it once per subject. With keep_pool=True (run_ransac_attempts) the pool of one
# subject is handed to the next one. It is reused only when the next plan asks for the
# same workers x threads (the threads are fixed when a worker starts), by one alignment
# at a time, and it never outlives its use by long: the batch closes it when it ends
# (shutdown_kept_pool), an idle timer closes it otherwise, and its workers end with the
# engine like every other worker (pipeline/workerGuard.py).
_KEPT_POOL_IDLE_SECONDS = 120
_kept_lock = threading.Lock()
_kept = {"pool": None, "key": None, "busy": False, "timer": None}


def _cancel_kept_timer():
    timer, _kept["timer"] = _kept["timer"], None
    if timer is not None:
        timer.cancel()


def _kept_idle_workers():
    """Workers of the kept pool when no alignment is using it (their resting memory is
    part of what a new plan may count on), else 0."""
    with _kept_lock:
        if _kept["pool"] is not None and not _kept["busy"]:
            return int(_kept["key"][0])
    return 0


def _take_kept_pool(workers, threads):
    """The kept pool, if it is free and was started as workers x threads; None otherwise.
    A free kept pool of another size is closed here (the caller starts the right one)."""
    stale = None
    with _kept_lock:
        _cancel_kept_timer()
        if _kept["pool"] is None or _kept["busy"]:
            return None
        if _kept["key"] == (workers, threads):
            _kept["busy"] = True
            return _kept["pool"]
        stale, _kept["pool"], _kept["key"] = _kept["pool"], None, None
    stale.shutdown(wait=True, cancel_futures=True)
    return None


def _give_kept_pool(pool, workers, threads):
    """Keep `pool` (healthy, just used) for the next subject. False when another pool is
    already kept (two alignments at once): the caller closes its own as before."""
    with _kept_lock:
        if _kept["pool"] is not None and _kept["pool"] is not pool:
            return False
        _cancel_kept_timer()
        _kept.update(pool=pool, key=(workers, threads), busy=False)
        timer = threading.Timer(_KEPT_POOL_IDLE_SECONDS, shutdown_kept_pool)
        timer.daemon = True
        _kept["timer"] = timer
        timer.start()
    return True


def _drop_kept_pool(pool):
    """Forget `pool` if it is the kept one (it broke, or its caller is closing it)."""
    with _kept_lock:
        if _kept["pool"] is pool:
            _cancel_kept_timer()
            _kept.update(pool=None, key=None, busy=False)


def shutdown_kept_pool():
    """Close the kept pool: the end of a batch, or the idle timer. A pool that an
    alignment is using right now is left alone; that alignment hands it back when its
    tries are done and the idle timer closes it then."""
    with _kept_lock:
        if _kept["pool"] is None or _kept["busy"]:
            return
        _cancel_kept_timer()
        pool, _kept["pool"], _kept["key"] = _kept["pool"], None, None
    pool.shutdown(wait=False, cancel_futures=True)


def _tries(n):
    return f"{n} RANSAC {'try' if n == 1 else 'tries'}"


def plan_pool_with_tier(n_tasks, n_points=0, promised_bytes=0):
    """(workers, threads_per_worker, tier) for n_tasks tries on this machine.

    promised_bytes: memory the caller's governed batch already holds for this pool (its
    promise counts as used in the governor's reading of free memory, so it is given back
    here; never beyond what is really free). 0 for a caller without such a promise.

    One worker per logical core (a few left free, spare_threads), capped by free RAM and
    by n_tasks, then evened out so the tries run in equal rounds (cpu_workers,
    even_rounds); the cores are split evenly between workers (OpenMP threads per worker).
    Until 2.0.3 the count was capped at 10 (4 rounds of 40 tries on any larger machine). n_points is the
    number of points one try works on (source + target clouds): each worker's RAM estimate
    grows with it, so a dense subject gets fewer workers instead of running the machine out
    of memory (with a fixed 0.5 GB estimate, 10 workers on a 200k-point subject needed
    ~11 GB while the engine still held the volumes and meshes). Single-threaded
    workers beat fewer multi-threaded ones here (4 cores, synthetic 5000-point clouds:
    40 tries took 64 s serial, 47 s as 2 workers x 2 threads, 35 s as 4 x 1), because
    much of a try (normal orientation, Python-side steps) is single-core anyway.
    AURORA_ALPACA_WORKERS overrides the count.

    tier is {"level", "reason"} for the "Optimized" progress capsule, with the levels used
    by DINO-Reg and Background Offset:
      generous = as many tries at once as the cores and the cap allow (RAM is not the limit),
      standard = free RAM lowers the count but still more than one at a time,
      limited  = one try at a time, because of RAM or a single core.
    Only speed differs between levels: every try runs the same code on the same inputs.
    """
    logical = os.cpu_count() or 1
    usable = max(1, logical - spare_threads(logical))
    # What the cores and the number of tries would allow if RAM were no limit.
    wanted = cpu_workers(n_tasks, logical)
    memory = None
    forced = os.environ.get("AURORA_ALPACA_WORKERS", "").strip()
    if forced:
        try:
            workers = max(1, int(forced))
        except ValueError:
            workers = 1
        workers = max(1, min(workers, n_tasks))
        level = _TIER_GENEROUS if workers > 1 or n_tasks <= 1 else _TIER_LIMITED
        why = "forced by AURORA_ALPACA_WORKERS"
    else:
        workers = wanted
        try:
            import psutil
            free_gb = psutil.virtual_memory().available / 1e9
            try:
                # The engine's one definition of free memory (pipeline/resourceGovernor.py).
                from pipeline import resourceGovernor
                memory = resourceGovernor.host_memory()
                if memory is not None:
                    available = memory["available"]
                    if promised_bytes and promised_bytes > 0:
                        really_free = resourceGovernor.memory_now()
                        if really_free is not None:
                            available = min(really_free["available"], available + promised_bytes)
                    free_gb = available / 1e9
            except Exception:  # noqa: BLE001 - the plain reading above stands
                pass
            # A kept pool's resting workers already hold their base memory: it is part
            # of what this plan's workers will use, not memory taken from them.
            free_gb += _kept_idle_workers() * _WORKER_BASE_RAM_GB
            worker_gb = max(_WORKER_RAM_GB,
                            _WORKER_BASE_RAM_GB + n_points * _WORKER_RAM_BYTES_PER_POINT / 1e9)
            # Keep one worker's worth free for the engine itself (as before).
            ram_fit = max(1, int(free_gb / worker_gb) - 1)
            workers = min(workers, ram_fit)
            memory = (f"~{worker_gb:.1f} GB per try for {n_points:,} points, "
                      f"{ram_fit} fit in {free_gb:.1f} GB free RAM")
        except Exception:
            memory = "free RAM could not be read"
        workers = even_rounds(n_tasks, max(1, min(workers, n_tasks)))
        if workers >= wanted:
            if wanted > 1:
                rounds = -(-max(1, n_tasks) // wanted)
                level, why = _TIER_GENEROUS, (f"{logical} logical CPUs, {rounds} even round"
                                              f"{'s' if rounds != 1 else ''}, "
                                              f"{spare_threads(logical)} left free")
            elif n_tasks <= 1:
                level, why = _TIER_GENEROUS, "1 try to run"
            else:
                level, why = _TIER_LIMITED, "1 CPU core"
        elif workers > 1:
            level, why = _TIER_STANDARD, f"RAM-limited below {wanted}"
        else:
            level, why = _TIER_LIMITED, "RAM allows only one"
    threads = max(1, usable // workers)
    details = f"{why}; {memory}" if memory else why
    tier = {"level": level, "reason": f"{_tries(workers)} at a time ({details})"}
    return workers, threads, tier


def _report_tier(tier, on_resource_tier):
    """Print the tier to the engine log and pass it to the caller's progress callback. A
    failing callback (e.g. the progress socket) must never stop the alignment."""
    print(f"[ALPACA] resource tier {tier['level']}: {tier['reason']}", flush=True)
    if on_resource_tier is None:
        return
    try:
        on_resource_tier(dict(tier))
    except Exception as e:
        print(f"[ALPACA] could not report the resource tier ({type(e).__name__}: {e})", flush=True)


def run_ransac_attempts(source_points, target_points, plans, max_iteration, confidence,
                        on_result=None, on_resource_tier=None, keep_pool=False,
                        promised_bytes=0):
    """Run every try in plans and return their results in plan order.

    keep_pool: hand the worker pool to the next call instead of closing it (a batch of
    subjects; see "A pool kept between the subjects of one batch" above). The caller
    ends the batch with shutdown_kept_pool(). promised_bytes: see plan_pool_with_tier.
    Neither changes a try.

    on_result(plan, result) is called in plan order as results become available (the
    caller prints each try's log there, so the log keeps its serial order).
    on_resource_tier(tier) is called with {"level", "reason"} (plan_pool_with_tier) before
    the tries start, and again with level "limited" if the pool fails and the remaining
    tries fall back to one at a time; the engine forwards it to the "Optimized" capsule.
    """
    source_points = np.ascontiguousarray(source_points, dtype=np.float64)
    target_points = np.ascontiguousarray(target_points, dtype=np.float64)
    results = [None] * len(plans)
    workers, threads, tier = plan_pool_with_tier(len(plans),
                                                 len(source_points) + len(target_points),
                                                 promised_bytes)
    _report_tier(tier, on_resource_tier)

    def _done(i, result):
        results[i] = result
        if on_result is not None:
            on_result(plans[i], result)

    next_i = 0
    if workers > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        from concurrent.futures.process import BrokenProcessPool

        t0 = time.perf_counter()
        args = [(source_points, target_points, plan, max_iteration, confidence)
                for plan in plans]
        try:
            # A kept pool that broke while it rested (a worker ended) fails at once, before
            # any try ran: it is replaced by a new pool, once. Every other failure is
            # handled as before (the remaining tries run serially).
            for last_chance in (False, True):
                executor = _take_kept_pool(workers, threads) if keep_pool else None
                reused = executor is not None
                if executor is None:
                    executor = ProcessPoolExecutor(
                        max_workers=workers,
                        mp_context=multiprocessing.get_context("spawn"),
                        initializer=_init_worker,
                        initargs=(threads,),
                    )
                print(
                    f"[ALPACA] running {len(plans)} RANSAC tries in {workers} worker processes "
                    f"x {threads} threads ({os.cpu_count()} logical CPUs"
                    f"{'; workers kept from the previous subject' if reused else ''})",
                    flush=True,
                )
                finished = False
                try:
                    for result in executor.map(_worker_task, args):
                        _done(next_i, result)
                        next_i += 1
                    finished = True
                except BrokenProcessPool:
                    if not (reused and next_i == 0 and not last_chance):
                        raise
                    print("[ALPACA] the kept worker pool had stopped; starting a new one.",
                          flush=True)
                finally:
                    if not (finished and keep_pool and _give_kept_pool(executor, workers, threads)):
                        _drop_kept_pool(executor)
                        executor.shutdown(wait=True)
                if finished:
                    break
            print(f"[ALPACA] {len(plans)} RANSAC tries finished in "
                  f"{time.perf_counter() - t0:.1f} s", flush=True)
        except (BrokenProcessPool, OSError, RuntimeError, MemoryError) as e:
            # Pool could not start or a worker died (e.g. out of memory): finish the
            # remaining tries in the engine so the alignment still completes. A worker that
            # runs out of memory without being killed (Windows/macOS: Open3D's bad_alloc
            # arrives as MemoryError) used to fail the whole subject; one try at a time in
            # the engine needs a single worker's memory, so it falls back the same way.
            print(f"[ALPACA] worker pool failed after {next_i}/{len(plans)} tries "
                  f"({type(e).__name__}: {e}); running the rest serially.", flush=True)
            _report_tier({
                "level": _TIER_LIMITED,
                "reason": (f"1 RANSAC try at a time (the worker pool failed after "
                           f"{next_i}/{len(plans)} tries: {type(e).__name__})"),
            }, on_resource_tier)

    for i in range(next_i, len(plans)):
        _done(i, run_ransac_attempt(source_points, target_points, plans[i],
                                    max_iteration, confidence))
    return results
