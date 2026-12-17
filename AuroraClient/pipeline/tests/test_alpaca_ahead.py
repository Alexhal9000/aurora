"""pipeline/alpacaAhead.py: the next ALPACA subject is prepared while the current one aligns.

The manager (AheadBatch) is driven here with a pretend computer (the resource governor's
memory and engine-size readers are replaced, as in test_resource_governor) and a pretend
preparation, so every rule can be checked without scans:

* order: subjects come out in order, once each, whatever is prepared ahead;
* validity: what was prepared ahead is used only while the subject's key is unchanged;
* memory: nothing is prepared ahead when the plan does not allow two subjects, when the
  work ahead does not fit beside the running subject's promise, after the governor
  stepped the batch down, or after an out-of-memory error; the running subject's warp
  comes first (work ahead is waited for, then dropped); promises are all given back;
* failures: a preparation that fails ahead is simply done in line; a subject that runs
  out of memory beside work ahead is given a second time, alone, once;
* leaving the loop early stops the work ahead and unregisters the batch;
* the helper process (alpacaPrepareProcess): a result comes back with the same arrays
  (values, type, shape, memory order, which arrays are the same object), its log lines
  and prints in order, claims answered by the engine; errors, a stop, a killed helper
  and a cancellation are told apart; work ahead runs in it (at normal priority unless
  AURORA_ALPACA_PREPARE_NICE is set), and no process is left when the batch ends;
* RANSAC workers: even rounds, a few threads left free, never more than memory allows;
* mean_over_std equals NumPy's value to rounding; the formulas grow with every input.

Only NumPy and the standard library are needed (no Django).
Run from AuroraClient:  python manage.py test pipeline.tests.test_alpaca_ahead
"""

import os
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from pipeline import alpacaAhead
from pipeline import alpacaPrepareProcess
from pipeline import alpacaRansacWorker
from pipeline import resourceGovernor as rg

GB = rg.GB


class _Machine:
    def __init__(self, total_gb=64.0, other_gb=4.0):
        self.total = int(total_gb * GB)
        self.other = int(other_gb * GB)
        self.engine = int(1 * GB)
        self.batch = 0

    def memory(self):
        return {"total": self.total, "available": max(0, self.total - self.other - self.batch)}

    def rss(self):
        return self.engine + self.batch


class AheadCase(unittest.TestCase):
    names = ["s0", "s1", "s2", "s3"]

    def setUp(self):
        self.machine = _Machine()
        self.tmp = Path(tempfile.mkdtemp(prefix="aurora-ahead-test-"))
        patches = [
            mock.patch.object(rg, "_memory_reader", self.machine.memory),
            mock.patch.object(rg, "_rss_reader", self.machine.rss),
            mock.patch.object(rg, "_config_dir_override", self.tmp),
            mock.patch.object(rg, "_calibration_cache", None),
            mock.patch.object(rg, "_boot_id", None),
            mock.patch.object(rg, "SAMPLE_SECONDS", 0.02),
            mock.patch.object(os, "cpu_count", lambda: 8),
            mock.patch.dict(os.environ, {}, clear=False),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        os.environ.pop(alpacaAhead.ENV_VAR, None)
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.keys = {name: 1 for name in self.names}
        self.prepared_on = {}          # name -> thread name that prepared it
        self.prepare_calls = []
        self.prepare_seconds = 0.05
        self.prepare_error = {}        # name -> exception to raise when prepared ahead
        self.lines = []

    # 100 Mvox uint16 subjects: ~1 GB to prepare, a few GB in all.
    def describe(self, name):
        return {"key": (name, self.keys[name]), "voxels": 100_000_000, "itemsize": 2, "zoom": 1.0}

    def prepare(self, name, facts, claim, log):
        self.prepare_calls.append(name)
        self.prepared_on[name] = threading.current_thread().name
        error = self.prepare_error.get(name)
        if error is not None and threading.current_thread().name == "aurora-alpaca-ahead":
            raise error
        time.sleep(self.prepare_seconds)
        log("prepared", name)
        if not claim(0.6 * GB):
            raise alpacaAhead.NotNow("no room")
        return {"key": facts["key"], "held_bytes": 0.3 * GB, "name": name}

    def batch(self, names=None, **kwargs):
        return alpacaAhead.AheadBatch(
            self.names if names is None else names, self.describe, self.prepare,
            reference_voxels=100_000_000, reference_itemsize=2, outer_surface=True,
            log=lambda *parts: self.lines.append(" ".join(str(p) for p in parts)), **kwargs)

    def run_loop(self, ahead, body=None, align_seconds=0.15):
        """The alignment loop as rigidAlignment runs it; returns [(name, prepared ahead?)]."""
        done = []
        for idx, name in ahead.subjects():
            try:
                facts = self.describe(name)
                prepared = ahead.take(name, facts)
                was_ahead = prepared is not None
                if prepared is None:
                    prepared = self.prepare(name, facts, ahead.claim, lambda *parts: None)
                ahead.claim(prepared["held_bytes"])
                ahead.start_next(idx)
                if body is not None:
                    body(ahead, idx, name)
                time.sleep(align_seconds)
                ahead.before_warp(2 * GB)
                done.append((name, was_ahead))
            except Exception as exc:  # the loop's own handler
                if ahead.retry_alone(exc):
                    continue
                done.append((name, "failed"))
                continue
        ahead.close()
        return done

    def assert_nothing_left(self):
        """No batch left registered with the governor, no thread still preparing ahead."""
        self.assertEqual(rg._active, [])
        self.assertEqual([t.name for t in threading.enumerate() if t.name == "aurora-alpaca-ahead"], [])


class AheadBatchTests(AheadCase):
    def test_prepares_the_next_subject_ahead_in_order(self):
        ahead = self.batch()
        self.assertTrue(ahead.active)
        done = self.run_loop(ahead)
        self.assertEqual(done, [("s0", False), ("s1", True), ("s2", True), ("s3", True)])
        self.assertEqual(sorted(self.prepare_calls), self.names)      # each prepared once
        self.assertEqual(self.prepared_on["s1"], "aurora-alpaca-ahead")
        self.assertNotEqual(self.prepared_on["s0"], "aurora-alpaca-ahead")
        self.assertTrue(any("s1 was prepared ahead" in line for line in self.lines))
        self.assertIn("prepared s1", self.lines)                      # its log, replayed in turn
        self.assert_nothing_left()
        self.assertIsNone(rg.worker_cap(alpacaAhead.TOOL))

    def test_other_methods_and_single_subjects_are_plain_loops(self):
        for ahead in (self.batch(enabled=False), self.batch(names=["s0"])):
            self.assertFalse(ahead.active)
            self.assertIsNone(ahead.ransac_pool())
            self.assertEqual(self.run_loop(ahead, align_seconds=0), [(n, False) for n in ahead.names])
        self.assertEqual(rg._active, [])

    def test_small_computer_runs_one_at_a_time_unregistered(self):
        self.machine.total, self.machine.other = int(8 * GB), int(3 * GB)
        ahead = self.batch()
        self.assertFalse(ahead.active)
        self.assertTrue(any("one subject at a time, as before" in line for line in self.lines))
        self.assertEqual(self.run_loop(ahead, align_seconds=0), [(n, False) for n in self.names])

    def test_forced_off(self):
        os.environ[alpacaAhead.ENV_VAR] = "1"
        ahead = self.batch()
        self.assertFalse(ahead.active)

    def test_changed_subject_is_prepared_again(self):
        def body(ahead, idx, name):
            if name == "s0":
                self.keys["s1"] = 2     # s1's scan changes while s0 is aligned (after s1 was described)
                time.sleep(0.1)
        done = self.run_loop(self.batch(), body)
        self.assertEqual(done, [("s0", False), ("s1", False), ("s2", True), ("s3", True)])
        self.assertEqual(self.prepare_calls.count("s1"), 2)
        self.assert_nothing_left()

    def test_failed_preparation_ahead_is_done_in_line(self):
        self.prepare_error["s1"] = ValueError("unreadable")
        done = self.run_loop(self.batch())
        self.assertEqual(done, [("s0", False), ("s1", False), ("s2", True), ("s3", True)])
        self.assert_nothing_left()
        self.assertIsNone(rg.worker_cap(alpacaAhead.TOOL))

    def test_memory_error_ahead_ends_work_ahead_and_is_remembered(self):
        self.prepare_error["s1"] = MemoryError()
        ahead = self.batch()
        done = self.run_loop(ahead)
        self.assertEqual(done, [(n, False) for n in self.names])
        self.assertEqual(self.prepare_calls.count("s2"), 1)           # never tried ahead again
        self.assert_nothing_left()
        self.assertEqual(rg.worker_cap(alpacaAhead.TOOL), 1)
        # The next batch is held to one at a time, but registered, so the cap can lift.
        self.lines.clear()
        again = self.batch()
        self.assertTrue(again.active)
        self.assertIsNone(again.ransac_pool())
        self.assertEqual(self.run_loop(again, align_seconds=0), [(n, False) for n in self.names])
        self.assertEqual(rg._tool_record(alpacaAhead.TOOL)["clean"], 1)

    def test_no_work_ahead_without_room(self):
        # Planned with memory to spare; then something else takes most of it: work
        # ahead never fits, and the subjects are simply prepared in line.
        ahead = self.batch()
        self.assertTrue(ahead.active)
        self.machine.other = int(61.5 * GB)
        done = self.run_loop(ahead)
        self.assertEqual(done, [(n, False) for n in self.names])
        self.assertEqual(sorted(self.prepare_calls), self.names)
        self.assert_nothing_left()

    def test_subject_out_of_memory_beside_work_ahead_is_aligned_again_alone(self):
        failed = []

        def body(ahead, idx, name):
            if name == "s1" and not failed:
                time.sleep(0.03)            # work ahead on s2 has started
                failed.append(name)
                raise MemoryError()
        ahead = self.batch()
        done = self.run_loop(ahead, body)
        self.assertEqual([name for name, _ in done], self.names)       # s1 once, after its retry
        self.assertEqual(dict(done)["s2"], False)                      # nothing ahead afterwards
        self.assertTrue(any("aligned again alone" in line for line in self.lines))
        self.assert_nothing_left()
        self.assertEqual(rg.worker_cap(alpacaAhead.TOOL), 1)

    def test_other_errors_and_memory_errors_alone_are_reported(self):
        def body(ahead, idx, name):
            if name == "s1":
                raise ValueError("bad scan")
            if name == "s3":
                raise MemoryError()         # the last subject: nothing ahead beside it
        done = self.run_loop(self.batch(), body)
        self.assertEqual(done, [("s0", False), ("s1", "failed"), ("s2", True), ("s3", "failed")])
        self.assert_nothing_left()

    def test_warp_comes_first(self):
        # s0's warp needs more than what is left beside the work ahead: the work ahead
        # is waited for, and what it prepared is dropped when that is still not enough.
        self.prepare_seconds = 0.2
        ahead = self.batch()
        done = []
        for idx, name in ahead.subjects():
            prepared = ahead.take(name, self.describe(name))
            done.append((name, prepared is not None))
            ahead.claim(0.3 * GB)
            ahead.start_next(idx)
            time.sleep(0.05)
            if name == "s0":
                ahead.before_warp(60 * GB)      # does not fit even alone: forced, s1 dropped
            elif name == "s1":
                self.machine.batch = int(40 * GB)
                ahead.before_warp(12 * GB)      # fits once the work ahead has finished
                self.machine.batch = 0
        ahead.close()
        self.assertEqual(done, [("s0", False), ("s1", False), ("s2", True), ("s3", True)])
        self.assertTrue(any("still not enough room" in line for line in self.lines))
        self.assert_nothing_left()

    def test_stepping_down_stops_work_ahead(self):
        def body(ahead, idx, name):
            if name == "s1":
                time.sleep(0.03)
                self.machine.other = int(63.5 * GB)   # free memory under half the reserve
                rg._sample()
                self.machine.other = int(4 * GB)
        ahead = self.batch()
        done = self.run_loop(ahead, body)
        self.assertEqual(done[0:2], [("s0", False), ("s1", True)])
        self.assertEqual(done[3], ("s3", False))
        self.assertIsNone(ahead.ransac_pool())
        self.assert_nothing_left()
        self.assertEqual(rg.worker_cap(alpacaAhead.TOOL), 1)

    def test_leaving_the_loop_early_cleans_up(self):
        ahead = self.batch()
        for idx, name in ahead.subjects():
            ahead.take(name, self.describe(name))
            ahead.start_next(idx)
            time.sleep(0.02)
            break
        ahead.close()
        self.assert_nothing_left()
        with self.assertRaises(RuntimeError):
            ahead = self.batch()
            for idx, name in ahead.subjects():
                ahead.start_next(idx)
                raise RuntimeError("request failed")
        ahead.close()
        self.assert_nothing_left()

    def test_promises_follow_the_subject(self):
        ahead = self.batch()
        seen = []
        for idx, name in ahead.subjects():
            ahead.take(name, self.describe(name))
            governed = ahead._governed
            seen.append(governed.formula_running)
            ahead.claim(3 * GB)
            self.assertEqual(governed.formula_running, 3 * GB)
            pool = ahead.ransac_pool()
            self.assertEqual(pool["keep"], True)
            self.assertEqual(pool["promised_bytes"], int(alpacaAhead.pool_bytes() * governed.factor))
            ahead.before_warp(5 * GB)
            self.assertEqual(governed.formula_running, 5 * GB)
        ahead.close()
        self.assertEqual(seen, [alpacaAhead.prepare_bytes(100_000_000, 2)] * 4)
        self.assert_nothing_left()


_SELFTEST = "pipeline.alpacaPrepareProcess:_selftest_prepare"


def _helper_processes():
    """Live helper processes started by this test process."""
    import multiprocessing
    return [p for p in multiprocessing.active_children() if p.name == "aurora-alpaca-prepare"]


class HelperProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.helper = alpacaPrepareProcess.PrepareHelper(preload="pipeline.alpacaPrepareProcess")
        cls.helper.start()

    @classmethod
    def tearDownClass(cls):
        cls.helper.close()

    def run_helper(self, options, facts=None, claim=None, cancel=None):
        self.lines, self.claims, self.reserved = [], [], []
        return self.helper.run(
            _SELFTEST, ("s1", facts or {"seed": 5, "key": ("s1", 1)}, options),
            claim or (lambda b: self.claims.append(b) or True), self.reserved.append,
            self.lines.append, cancel or threading.Event())

    def test_result_is_the_same_as_in_line(self):
        options = {"big_bytes": 150_000_000}
        got = self.run_helper(options)
        want = alpacaPrepareProcess._selftest_prepare("s1", {"seed": 5, "key": ("s1", 1)}, options,
                                                      claim=lambda b: True, log=lambda *p: None)
        for key in ("scan_data", "vertices", "faces", "big", "empty"):
            a, b = got[key], want[key]
            self.assertTrue(np.array_equal(a, b), key)
            self.assertEqual((a.dtype, a.shape), (b.dtype, b.shape), key)
            self.assertTrue(a.flags.writeable, key)
        self.assertTrue(got["scan_data"].flags.f_contiguous)            # memory order kept
        self.assertTrue(np.array_equal(got["outer_surface"]["vertices"], want["outer_surface"]["vertices"]))
        # Arrays that were one object stay one object (ALPACA's identity check).
        self.assertIs(got["outer_surface"]["input_vertices"], got["vertices"])
        self.assertIs(got["outer_surface"]["input_faces"], got["faces"])
        self.assertIs(got["outer_surface"]["faces"], got["faces"])
        self.assertEqual(type(got["background_value"]), np.uint16)
        self.assertEqual(got["original_dtype"], np.dtype("<u2"))
        self.assertEqual(got["key"], ("s1", 1))
        self.assertNotEqual(got["pid"], os.getpid())
        self.assertEqual(self.lines, ["printed by s1", "log line of s1"])
        self.assertEqual(self.claims, [1000.0])
        self.assertTrue(got["granted"])
        self.assertEqual(len(self.reserved), 1)
        self.assertGreaterEqual(self.reserved[0], options["big_bytes"])

    def test_refused_claim_reaches_the_helper(self):
        got = self.run_helper({}, claim=lambda b: False)
        self.assertFalse(got["granted"])

    def test_errors_stops_and_the_process_is_kept(self):
        pid = self.run_helper({})["pid"]
        with self.assertRaises(alpacaPrepareProcess.HelperError) as memory:
            self.run_helper({"behaviour": "memory"})
        self.assertTrue(memory.exception.memory_error)
        with self.assertRaises(alpacaPrepareProcess.HelperError) as other:
            self.run_helper({"behaviour": "fail"})
        self.assertFalse(other.exception.memory_error)
        self.assertIn("ValueError", other.exception.details)
        with self.assertRaises(alpacaPrepareProcess.Stopped):
            self.run_helper({"behaviour": "stop"})
        self.assertEqual(self.run_helper({})["pid"], pid)

    @unittest.skipIf(os.name == "nt", "SIGKILL")
    def test_killed_helper_is_reported_and_replaced(self):
        with self.assertRaises(alpacaPrepareProcess.HelperGone) as gone:
            self.run_helper({"behaviour": "die"})
        self.assertTrue(gone.exception.killed)
        self.assertIsNotNone(self.run_helper({})["pid"])

    def test_cancel_ends_the_helper_at_once(self):
        cancel = threading.Event()
        threading.Timer(0.5, cancel.set).start()
        started = time.perf_counter()
        with self.assertRaises(alpacaPrepareProcess.Cancelled):
            self.run_helper({"behaviour": "sleep", "seconds": 60}, cancel=cancel)
        self.assertLess(time.perf_counter() - started, 10)
        self.assertIsNone(self.helper.pid)

    @unittest.skipIf(os.name == "nt", "nice values")
    def test_priority_is_normal_unless_lowered(self):
        pid = self.run_helper({})["pid"]
        self.assertEqual(os.getpriority(os.PRIO_PROCESS, pid), os.getpriority(os.PRIO_PROCESS, 0))
        lowered = alpacaPrepareProcess.PrepareHelper()
        with mock.patch.dict(os.environ, {"AURORA_ALPACA_PREPARE_NICE": "5"}):
            lowered.start()
        try:
            got = lowered.run(_SELFTEST, ("s1", {}, {}), lambda b: True, lambda b: None,
                              lambda line: None, threading.Event())
            self.assertGreater(os.getpriority(os.PRIO_PROCESS, got["pid"]),
                               os.getpriority(os.PRIO_PROCESS, 0))
        finally:
            lowered.close()


class HelperBatchTests(AheadCase):
    def prepare_args(self, name):
        return {"seed": 1, "key": (name, self.keys[name])}

    def describe(self, name):
        facts = super().describe(name)
        facts["seed"] = 1
        return facts

    def batch(self, names=None, **kwargs):
        kwargs.setdefault("helper_target", _SELFTEST)
        kwargs.setdefault("helper_args", ({"claim": 0.6 * GB},))
        return super().batch(names, **kwargs)

    def test_work_ahead_runs_in_the_helper(self):
        ahead = self.batch()
        self.assertTrue(ahead.active)
        done = self.run_loop(ahead)
        self.assertEqual([was for _, was in done], [False, True, True, True])
        self.assertTrue(any("in a helper process" in line for line in self.lines), self.lines)
        self.assertTrue(any(line == "printed by s1" for line in self.lines), self.lines)
        self.assertEqual(_helper_processes(), [])
        self.assert_nothing_left()

    def test_results_come_from_another_process(self):
        ahead = self.batch()
        got = []
        for idx, name in ahead.subjects():
            prepared = ahead.take(name, self.describe(name))
            if prepared is not None:
                got.append(prepared)
            ahead.claim(0.3 * GB)
            ahead.start_next(idx)
            time.sleep(0.1)
            ahead.before_warp(2 * GB)
        ahead.close()
        self.assertEqual(len(got), 3)
        self.assertTrue(all(p["pid"] != os.getpid() for p in got))
        self.assertEqual(len({p["pid"] for p in got}), 1)                  # one helper, kept
        self.assertEqual(_helper_processes(), [])
        self.assert_nothing_left()

    def test_memory_error_in_the_helper_ends_work_ahead(self):
        ahead = self.batch(helper_args=({"behaviour": "memory"},))
        done = self.run_loop(ahead)
        self.assertEqual([was for _, was in done], [False, False, False, False])
        self.assertTrue(any("ran out of memory" in line for line in self.lines), self.lines)
        self.assertEqual(rg.worker_cap(alpacaAhead.TOOL), 1)
        self.assertEqual(_helper_processes(), [])
        self.assert_nothing_left()

    def test_thread_switch(self):
        with mock.patch.dict(os.environ, {alpacaAhead.THREAD_ENV_VAR: "1"}):
            ahead = self.batch()
            done = self.run_loop(ahead)
        self.assertEqual([was for _, was in done], [False, True, True, True])
        self.assertEqual(self.prepared_on.get("s1"), "aurora-alpaca-ahead")   # the thread's prepare
        self.assertEqual(_helper_processes(), [])
        self.assert_nothing_left()

    def test_dropped_work_ahead_ends_the_helper(self):
        ahead = self.batch(helper_args=({"behaviour": "sleep", "seconds": 60},))
        started = time.perf_counter()
        for idx, name in ahead.subjects():
            ahead.take(name, self.describe(name))
            ahead.claim(0.3 * GB)
            ahead.start_next(idx)
            time.sleep(0.3)
            break
        ahead.close()
        self.assertLess(time.perf_counter() - started, 20)
        self.assertEqual(_helper_processes(), [])
        self.assert_nothing_left()


class RansacRoundsTests(unittest.TestCase):
    def test_even_rounds(self):
        table = {1: 1, 2: 2, 4: 4, 8: 7, 12: 10, 16: 14, 32: 20, 64: 40}
        for logical, workers in table.items():
            self.assertEqual(alpacaRansacWorker.cpu_workers(40, logical), workers, logical)
        for n_tasks in (1, 7, 40, 41):
            for most in range(1, 50):
                workers = alpacaRansacWorker.even_rounds(n_tasks, most)
                self.assertLessEqual(workers, max(1, min(most, n_tasks)))
                rounds = -(-n_tasks // max(1, min(most, n_tasks)))
                self.assertEqual(-(-n_tasks // workers), rounds)         # no extra round

    def test_plan_keeps_threads_free_and_respects_memory(self):
        with mock.patch.object(os, "cpu_count", lambda: 32), \
                mock.patch.object(rg, "host_memory", lambda: {"total": 128 * GB, "available": 100 * GB}), \
                mock.patch.dict(os.environ, {"AURORA_ALPACA_WORKERS": ""}):
            workers, threads, tier = alpacaRansacWorker.plan_pool_with_tier(40, 5000)
            self.assertEqual((workers, threads, tier["level"]), (20, 1, "generous"))
        with mock.patch.object(os, "cpu_count", lambda: 32), \
                mock.patch.object(rg, "host_memory", lambda: {"total": 16 * GB, "available": 5 * 1e9}), \
                mock.patch.dict(os.environ, {"AURORA_ALPACA_WORKERS": ""}):
            workers, threads, tier = alpacaRansacWorker.plan_pool_with_tier(40, 5000)
            self.assertLessEqual(workers, 9)                    # 5 GB / 0.5 GB, one kept back
            self.assertEqual(-(-40 // workers), -(-40 // 9))    # evened out
            self.assertEqual(tier["level"], "standard")

    def test_pool_bytes_follow_the_workers(self):
        with mock.patch.object(os, "cpu_count", lambda: 32):
            self.assertEqual(alpacaAhead.pool_bytes(), 20 * alpacaRansacWorker._WORKER_RAM_GB * 1e9)


class FormulaTests(unittest.TestCase):
    def test_mean_over_std(self):
        rng = np.random.default_rng(0)
        for dtype in (np.uint8, np.uint16, np.int16, np.float32):
            volume = (rng.random((37, 41, 29)) * 200).astype(dtype)
            expected = float(np.mean(volume, dtype=np.float64) / np.std(volume, dtype=np.float64))
            self.assertAlmostEqual(alpacaAhead.mean_over_std(volume, slab_voxels=5000), expected, places=9)
        self.assertEqual(alpacaAhead.mean_over_std(np.ones((4, 4, 4))), float("inf"))

    def test_formulas_cover_the_measurements(self):
        mvox = 189.7e6
        # Measured peaks (2026-12-11, MB above the process's start): preparation up to
        # the mesh, by stored type.
        for itemsize, measured_mb in ((1, 190 + 190 + 989), (2, 380 + 380 + 1035), (4, 759 + 759 + 1030)):
            self.assertGreaterEqual(alpacaAhead.prepare_bytes(mvox, itemsize), measured_mb * 1e6)
        self.assertGreaterEqual(alpacaAhead.outer_surface_bytes(4_234_784), 2601e6)
        # Warp of a 190 Mvox scan padded to 428 Mvox onto a 115 Mvox reference, 16 threads.
        self.assertGreaterEqual(alpacaAhead.warp_bytes(mvox, 2, 428e6, 115e6, 2), (855 + 1381) * 1e6)
        self.assertGreaterEqual(alpacaAhead.warp_bytes(mvox, 4, 428e6, 115e6, 4), (1710 + 2048) * 1e6)

    def test_formulas_grow(self):
        base = alpacaAhead.subject_bytes(1e8, 2, 1.0, 1e8, 2, True)
        self.assertGreater(alpacaAhead.subject_bytes(2e8, 2, 1.0, 1e8, 2, True), base)
        self.assertGreater(alpacaAhead.subject_bytes(1e8, 4, 1.0, 1e8, 2, True), base)
        self.assertGreater(alpacaAhead.subject_bytes(1e8, 2, 1.5, 1e8, 2, True), base)
        self.assertGreaterEqual(base, alpacaAhead.subject_bytes(1e8, 2, 1.0, 1e8, 2, False))
        self.assertGreater(alpacaAhead.rescaled_prepare_bytes(1e8, 2, 1.3), alpacaAhead.prepare_bytes(1e8, 2))


if __name__ == "__main__":
    unittest.main()
