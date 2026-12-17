"""The resource governor's rules, checked without any real memory pressure.

``resourceGovernor`` decides how many scans a batch tool runs at once and keeps a batch
safe while it runs. Here its memory and engine-size readers are replaced by numbers the
test controls (a 16 GB computer), and its settings folder by a temporary one, so every
rule can be driven exactly:

* plan: the reserve is never planned into; the formula gets CALIBRATION_MARGIN, raised
  (never lowered) by a ratio measured above it; memory shared by the whole batch is
  taken once; a crash cap and a forced worker count are honoured; unknown sizes mean one
  at a time; calibration files from before the measured formulas are ignored.
* batch: a scan only starts while the rule still holds with memory as it is then; a
  batch measures what it used (formulas of 1 GB or more); free memory under half
  the reserve steps the batch down one scan at a time, each step only after the one
  before took effect; the tier dict is updated in place.
* rerun alone: a scan that raises MemoryError beside others is run once more, alone,
  whether the tool lets the error through or catches it and asks ``retry_alone``;
  other errors and a scan that already ran alone are raised as before.
* recovery: a flight record left by an engine that died mid-work becomes a crash record
  (out of memory when free memory was low), caps the tool that was running, and can be
  acknowledged; a clean exit, an idle engine and a live engine leave none.

Only the standard library is needed (no Django, NumPy or psutil).
Run from AuroraClient:  python manage.py test pipeline.tests.test_resource_governor
"""

import concurrent.futures
import os
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from pipeline import resourceGovernor as rg

GB = rg.GB


class _Machine:
    """A pretend computer: total RAM, what other programs use, and the engine's size."""

    def __init__(self, total_gb=16.0, other_gb=4.0):
        self.total = int(total_gb * GB)
        self.other = int(other_gb * GB)   # used by everything but the batch
        self.engine = int(1 * GB)         # engine RSS (its start size counts as "other")
        self.batch = 0                    # what the running batch holds right now

    def memory(self):
        used = self.other + self.batch
        return {"total": self.total, "available": max(0, self.total - used)}

    def rss(self):
        return self.engine + self.batch


class GovernorCase(unittest.TestCase):
    def setUp(self):
        self.machine = _Machine()
        self.tmp = Path(tempfile.mkdtemp(prefix="aurora-governor-test-"))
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
        os.environ.pop("AURORA_TEST_WORKERS", None)
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def calibrate(self, tool, ratio):
        rg._tool_record(tool)["ratios"] = [ratio]


class PlanTests(GovernorCase):
    def test_reserve_and_margin(self):
        # 16 GB, 4 used: 12 free, reserve 2 -> 10 usable; 3 GB formula x 1.15 = 3.45 -> 2 fit.
        workers, tier = rg.plan_workers("t", 8, 3 * GB, 4, "AURORA_TEST_WORKERS")
        self.assertEqual(workers, 2)
        self.assertEqual(tier["level"], "standard")
        self.assertIn("3.4 GB per scan", tier["reason"])

    def test_measured_ratio_only_raises(self):
        self.calibrate("t", 2.0)            # really 4 GB per scan; x1.15 = 4.6 -> 2 fit in 10
        workers, tier = rg.plan_workers("t", 8, 2 * GB, 4)
        self.assertEqual(workers, 2)
        self.assertTrue(rg.is_calibrated("t"))
        self.calibrate("t", 0.5)            # never below the formula: 2.3 GB -> 4 fit
        self.assertEqual(rg.plan_workers("t", 8, 2 * GB, 4)[0], 4)
        self.assertEqual(rg.plan_workers("t", 8, 2 * GB, 4)[1]["level"], "generous")
        self.assertFalse(rg.is_calibrated("t"))

    def test_shared_bytes_taken_once(self):
        # 10 usable; 4.6 GB shared (4 x 1.15) leaves 5.4: 1 GB x 1.15 per scan -> 4 fit.
        workers, tier = rg.plan_workers("t", 8, 1 * GB, 8, shared_bytes=4 * GB)
        self.assertEqual(workers, 4)
        self.assertEqual(tier["shared_bytes"], 4 * GB)
        self.assertIn("GB once", tier["reason"])

    def test_old_calibration_file_ignored(self):
        rg._calibration_cache = None
        (self.tmp / rg.CALIBRATION_FILE).write_text(
            '{"total_bytes": %d, "tools": {"t": {"ratios": [66.0]}}}' % self.machine.total)
        with mock.patch.object(rg, "_calibration_cache", None):
            self.assertAlmostEqual(rg.need_factor("t"), rg.CALIBRATION_MARGIN)

    def test_one_at_a_time_cases(self):
        self.assertEqual(rg.plan_workers("t", 8, 0, 4)[0], 1)                 # size unknown
        self.assertEqual(rg.plan_workers("t", 1, 2 * GB, 4)[1]["level"], "generous")
        workers, tier = rg.plan_workers("t", 8, 20 * GB, 4)                    # does not fit
        self.assertEqual((workers, tier["level"]), (1, "limited"))
        self.assertIn("short for even one", tier["reason"])

    def test_forced_and_cap(self):
        with mock.patch.dict(os.environ, {"AURORA_TEST_WORKERS": "2"}):
            self.assertEqual(rg.plan_workers("t", 8, 50 * GB, 4, "AURORA_TEST_WORKERS")[0], 2)
        self.calibrate("t", 1.0)
        rg._tool_record("t")["cap"] = 2
        workers, tier = rg.plan_workers("t", 8, 1 * GB, 4)
        self.assertEqual(workers, 2)
        self.assertIn("earlier memory problem", tier["reason"])

    def test_simulated_small_computer(self):
        with mock.patch.object(rg, "_memory_reader", None), \
                mock.patch.dict(os.environ, {rg.SIMULATE_ENV: "0.001"}):
            memory = rg.memory_now()
        if memory is not None:   # psutil present: the simulated total is honoured
            self.assertLessEqual(memory["total"], int(0.001 * GB))
            self.assertEqual(memory["available"], 0)


class BatchTests(GovernorCase):
    def run_batch(self, tool, items, fn, workers=4, peak=2 * GB):
        """Run items through a governed pool; returns (results, batch, tier, peak seen)."""
        tier = {"level": "generous", "reason": "planned"}
        lock, state = threading.Lock(), {"now": 0, "peak": 0}

        def run_one(item):
            with lock:
                state["now"] += 1
                state["peak"] = max(state["peak"], state["now"])
            try:
                return fn(item)
            finally:
                with lock:
                    state["now"] -= 1

        with rg.batch(tool, workers, tier, peak, len(items)) as governed:
            run = governed.guard(run_one)
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
                futures = [executor.submit(run, item) for item in items]
                concurrent.futures.wait(futures)
        return futures, governed, tier, state["peak"]

    def hold(self, gb, seconds=0.15):
        """A scan that holds `gb` of memory for a moment."""
        def fn(item):
            with self.lock:
                self.machine.batch += int(gb * GB)
            try:
                rg._sample()
                time.sleep(seconds)
            finally:
                with self.lock:
                    self.machine.batch -= int(gb * GB)
            return item
        return fn

    def setUp(self):
        super().setUp()
        self.lock = threading.Lock()

    def test_runs_side_by_side_and_measures(self):
        futures, governed, tier, peak = self.run_batch("fresh", list(range(4)), self.hold(3.0), workers=2)
        self.assertEqual([f.result() for f in futures], [0, 1, 2, 3])
        self.assertEqual(peak, 2, "a new tool runs side by side from the start")
        self.assertAlmostEqual(governed.observed_ratio, 1.5, places=1)   # 3 GB / 2 GB formula
        self.assertTrue(rg.is_calibrated("fresh"))
        self.assertEqual(tier["reason"], "planned")

    def test_small_formula_not_measured(self):
        # A 0.5 GB formula that grows by 2 GB is all fixed cost: no ratio is kept.
        futures, governed, tier, peak = self.run_batch("small", [0, 1], self.hold(2.0), workers=1, peak=0.5 * GB)
        self.assertEqual(governed.observed_ratio, 0)
        self.assertFalse(rg.is_calibrated("small"))

    def test_admission_follows_live_memory(self):
        self.calibrate("t", 1.0)
        # 10 GB usable. Each scan really holds 4.5 GB although the formula says 2: after
        # the first two start, the measured ratio (2.25) stops a third from starting.
        futures, governed, tier, peak = self.run_batch("t", list(range(4)), self.hold(4.5, 0.3))
        self.assertEqual(sorted(f.result() for f in futures), [0, 1, 2, 3])
        self.assertLessEqual(peak, 2)
        self.assertGreaterEqual(rg.need_factor("t"), 2.0)   # remembered for the next plan

    def test_pressure_narrows_to_one(self):
        self.calibrate("t", 1.0)
        side_by_side = threading.Barrier(2, timeout=5)

        def fn(item):
            if item in (0, 1):
                side_by_side.wait()         # two scans are running
            if item == 0:
                # Another program takes almost everything: 0.5 GB left (< half of 2 GB).
                self.machine.other = self.machine.total - int(0.5 * GB)
                rg._sample()
                time.sleep(0.2)
                self.machine.other = int(4 * GB)
            else:
                time.sleep(0.3 if item == 1 else 0.02)
            return item

        futures, governed, tier, peak = self.run_batch("t", list(range(6)), fn, workers=2, peak=0.1 * GB)
        self.assertEqual(sorted(f.result() for f in futures), list(range(6)))
        self.assertTrue(governed.narrowed)
        self.assertEqual(tier["level"], "limited")
        self.assertEqual(rg.worker_cap("t"), 1)

    def test_pressure_steps_down_one_at_a_time(self):
        self.calibrate("t", 1.0)
        side_by_side = threading.Barrier(3, timeout=5)
        seen = {}

        def fn(item):
            if item in (0, 1, 2):
                side_by_side.wait()         # three scans are running
            if item == 0:
                self.machine.other = self.machine.total - int(0.5 * GB)
                rg._sample()                # 3 running, 3 allowed -> 2 allowed
                seen["first"] = (governed_box[0].limit, dict(tier_box[0]))
                rg._sample()                # still 3 running: the step has not taken effect yet
                seen["second"] = governed_box[0].limit
                self.machine.other = int(4 * GB)
            time.sleep(0.2 if item < 3 else 0.02)
            return item

        governed_box, tier_box = [None], [None]
        original = rg.batch

        def remember(tool, workers, tier, peak, n):
            governed_box[0] = original(tool, workers, tier, peak, n)
            tier_box[0] = tier
            return governed_box[0]

        with mock.patch.object(rg, "batch", remember):
            futures, governed, tier, peak = self.run_batch("t", list(range(7)), fn, workers=3, peak=0.1 * GB)
        self.assertEqual(sorted(f.result() for f in futures), list(range(7)))
        self.assertEqual(seen["first"][0], 2)
        self.assertEqual(seen["first"][1]["level"], "standard")
        self.assertIn("2 scans at a time", seen["first"][1]["reason"])
        self.assertEqual(seen["second"], 2)
        self.assertEqual(governed.limit, 2)   # memory came back: no further step
        self.assertEqual(rg.worker_cap("t"), 2)

    def test_memory_error_beside_others_reruns_alone(self):
        self.calibrate("t", 1.0)
        attempts, alone_on_retry = {}, []
        gate = threading.Barrier(2, timeout=5)

        def fn(item):
            attempts[item] = attempts.get(item, 0) + 1
            if item in (0, 1) and attempts[item] == 1:
                gate.wait()                 # both are running side by side
                if item == 0:
                    raise MemoryError("Unable to allocate 4.0 GiB")
                time.sleep(0.1)
            elif item == 0:
                alone_on_retry.append(governed_holder[0].running)
            return item

        governed_holder = []
        tier = {"level": "generous", "reason": "planned"}
        with rg.batch("t", 2, tier, 0.1 * GB, 2) as governed:
            governed_holder.append(governed)
            run = governed.guard(fn)
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
                results = list(executor.map(run, [0, 1]))
        self.assertEqual(results, [0, 1])
        self.assertEqual(attempts[0], 2)
        self.assertEqual(alone_on_retry, [1])
        self.assertEqual(tier["level"], "limited")

    def test_tool_that_catches_asks_retry_alone(self):
        self.calibrate("t", 1.0)
        gate = threading.Barrier(2, timeout=5)
        attempts, finished = {}, []
        tier = {"level": "generous", "reason": "planned"}
        with rg.batch("t", 2, tier, 0.1 * GB, 2) as governed:
            def fn(item):
                attempts[item] = attempts.get(item, 0) + 1
                try:
                    if attempts[item] == 1:
                        gate.wait()
                        if item == 0:
                            raise ValueError("wrapped") from MemoryError()
                        time.sleep(0.1)
                    return "ok"
                except Exception as exc:
                    if governed.retry_alone(exc):
                        raise
                    return "failed"
                finally:
                    if not governed.retrying():
                        finished.append(item)
            run = governed.guard(fn)
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
                results = list(executor.map(run, [0, 1]))
        self.assertEqual(results, ["ok", "ok"])
        self.assertEqual(sorted(finished), [0, 1])   # once each, not twice for the rerun

    def test_other_errors_and_alone_memory_errors_are_raised(self):
        self.calibrate("t", 1.0)
        tier = {}
        with rg.batch("t", 1, tier, 0.1 * GB, 1) as governed:
            with self.assertRaises(MemoryError):      # it ran alone: nothing to narrow
                governed.guard(lambda item: (_ for _ in ()).throw(MemoryError()))(0)
            with self.assertRaises(KeyError):
                governed.guard(lambda item: {}[item])(0)

    def test_is_memory_error(self):
        self.assertTrue(rg.is_memory_error(MemoryError()))
        self.assertTrue(rg.is_memory_error(OSError(12, "Cannot allocate memory")))
        self.assertTrue(rg.is_memory_error(RuntimeError("std::bad_alloc")))
        self.assertFalse(rg.is_memory_error(RuntimeError("CUDA out of memory. Tried to allocate")))
        self.assertFalse(rg.is_memory_error(ValueError("bad timestamps")))


class SideWorkTests(GovernorCase):
    """Batch.start / try_start / finish / resize: the admission of guard() for a scan that
    is not one function call and for optional work beside it (pipeline/alpacaAhead.py)."""

    def batch(self, workers=2, peak=2 * GB, shared=0):
        self.calibrate("s", 1.0)
        return rg.Batch("s", workers, {"level": "generous", "reason": "planned"}, peak, 4, shared)

    def test_side_work_starts_only_when_it_fits_now(self):
        # 16 GB, 4 GB used by others, 2 GB reserve: 10 GB usable; promises count x 1.15.
        with self.batch() as governed:
            governed.start(4 * GB)                       # the scan itself: always admitted
            self.assertTrue(governed.try_start(4 * GB))  # 4.6 promised, 5.4 left: fits
            self.assertEqual(governed.running, 2)
            self.assertFalse(governed.try_start(1 * GB))  # two already run (limit 2)
            governed.finish(4 * GB)
            self.assertFalse(governed.try_start(5 * GB))  # 5.75 needed, 5.4 left
            self.assertEqual(governed.running, 1)
            governed.finish(4 * GB)
            self.assertEqual((governed.running, governed.formula_running), (0, 0.0))

    def test_side_work_never_starts_blind_or_alone_by_right(self):
        with self.batch() as governed:
            self.assertFalse(governed.try_start(0))        # unknown size
            self.assertFalse(governed.try_start(20 * GB))  # nothing runs, but it does not fit
            self.assertEqual(governed.running, 0)
            with mock.patch.object(rg, "_memory_reader", lambda: None):
                self.assertFalse(governed.try_start(1 * GB))   # memory unreadable

    def test_side_work_sees_real_memory_not_only_promises(self):
        with self.batch() as governed:
            governed.start(1 * GB)
            self.machine.batch = int(7 * GB)     # the scan really holds 7 GB: 3 GB usable
            self.assertFalse(governed.try_start(3 * GB))
            self.assertTrue(governed.try_start(2 * GB))
            governed.finish(2 * GB)
            governed.finish(1 * GB)

    def test_no_side_work_after_stepping_down(self):
        with self.batch() as governed:
            governed.start(1 * GB)
            self.assertTrue(governed.try_start(1 * GB))
            self.machine.other = int(15.5 * GB)   # free memory under half the reserve
            rg._sample()
            self.assertEqual(governed.limit, 1)
            governed.finish(1 * GB)
            self.machine.other = int(4 * GB)
            self.assertFalse(governed.try_start(1 * GB))   # one at a time from now on
            governed.finish(1 * GB)
        self.assertEqual(rg.worker_cap("s"), 1)

    def test_resize(self):
        with self.batch() as governed:
            governed.start(2 * GB)
            self.assertTrue(governed.resize(2 * GB, 6 * GB))          # 4.6 more fits in 7.7
            self.assertEqual(governed.formula_running, 6 * GB)
            self.assertFalse(governed.resize(6 * GB, 10 * GB))        # 4.6 more, 3.1 left
            self.assertEqual(governed.formula_running, 6 * GB)
            self.assertTrue(governed.resize(6 * GB, 10 * GB, force=True))
            self.assertEqual(governed.formula_running, 10 * GB)
            self.assertFalse(governed.try_start(1 * GB))              # the promise is seen
            self.assertTrue(governed.resize(10 * GB, 1 * GB))         # shrinking always works
            self.assertTrue(governed.try_start(1 * GB))
            governed.finish(1 * GB)
            governed.finish(1 * GB)
            self.assertEqual((governed.running, governed.formula_running), (0, 0.0))
        self.assertEqual(governed.formula_peak, 10 * GB)

    def test_other_plans_see_the_promises(self):
        with self.batch(shared=1 * GB) as governed:
            governed.start(3 * GB)
            # 10 GB usable - (3 + 1) x 1.15 promised = 5.4 GB for anything else.
            self.assertAlmostEqual(rg.memory_budget_bytes() / GB, 5.4, places=2)
            governed.finish(3 * GB)


class RecoveryTests(GovernorCase):
    def flight(self, **changes):
        record = {
            "boot_id": "old", "pid": 2 ** 22 + 12345, "updated_at": time.time() - 60,
            "clean_exit": None, "working": True,
            "jobs": [{"label": "Extracting scans...", "path": "/extract-scans/"}],
            "batches": [{"tool": "extract", "running": 4, "formula_gb_per_scan": 2.0,
                         "measured_growth_gb": 12.0}],
            "memory": {"total": int(16 * GB), "available": int(0.4 * GB)},
        }
        record.update(changes)
        return record

    def test_out_of_memory_crash_record_and_cap(self):
        rg._write_json(self.tmp / rg.FLIGHT_FILE, self.flight())
        with mock.patch.object(rg, "_ensure_monitor", lambda: None), \
                mock.patch.object(rg.atexit, "register", lambda fn: None), \
                mock.patch.object(rg, "_note_terminal_close", lambda: None):
            summary = rg.engine_started("new")
        crash = summary["crash"]
        self.assertEqual(crash["verdict"], "out_of_memory")
        self.assertIn("Extracting scans", crash["headline"])
        self.assertIn("0.4 GB free of 16.0 GB", crash["detail"])
        self.assertEqual(rg.worker_cap("extract"), 2)
        self.assertGreaterEqual(rg.need_factor("extract"), 1.5)   # 12 GB / (4 x 2 GB) x 1.2
        self.assertEqual(rg.last_crash()["verdict"], "out_of_memory")
        rg.acknowledge_crash()
        self.assertIsNone(rg.last_crash())
        self.assertIsNotNone(rg.last_crash(include_acknowledged=True))

    def test_no_record_when_clean_idle_or_alive(self):
        self.assertIsNone(rg._crash_from_flight(self.flight(clean_exit="cancelled")))
        self.assertIsNone(rg._crash_from_flight(self.flight(working=False)))
        self.assertIsNone(rg._crash_from_flight(self.flight(updated_at=time.time() - 40 * 24 * 3600)))
        with mock.patch.object(rg, "_pid_alive", lambda pid, seen: True):
            self.assertIsNone(rg._crash_from_flight(self.flight()))

    def test_unknown_cause_when_memory_was_free(self):
        crash = rg._crash_from_flight(self.flight(memory={"total": int(16 * GB), "available": int(9 * GB)}))
        self.assertEqual(crash["verdict"], "unknown")
        rg._apply_crash_penalty(crash)
        self.assertIsNone(rg.worker_cap("extract"))   # no penalty without a memory verdict


if __name__ == "__main__":
    unittest.main()
