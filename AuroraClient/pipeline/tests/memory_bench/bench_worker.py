"""One measured run of one Aurora tool (memory bench, see bench_driver.py).

Runs in a fresh process: python bench_worker.py SPEC_JSON OUT_JSON
SPEC: {"kind": ..., "project": dir, "scans": [...], "method": ..., "workers": n, ...}

Measures the resident memory (RSS) of this process plus all its children every 50 ms.
Records: baseline after imports, peak, peak - baseline (growth), the RSS when the first
scan started (inside resourceGovernor's guard) and the formula bytes the tool's own
planner handed to resourceGovernor (Batch.peak_bytes). Nothing in Aurora is modified on
disk; the only runtime patches are wrappers that observe the governor (and, for
Background Offset, a missing @staticmethod in the first run, see NOTE_BG below).
"""
import ctypes
import gc
import json
import os
import sys
import threading
import time
from types import SimpleNamespace

AURORA = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
spec = json.load(open(sys.argv[1]))
out_path = sys.argv[2]

os.chdir(AURORA)
sys.path.insert(0, AURORA)
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "AuroraClient.settings")

import psutil  # noqa: E402

PROC = psutil.Process(os.getpid())
# (t, rss_self, uss_children, n_children, sys_used, rss_children)
# Children are counted by their PRIVATE memory (USS, from /proc/<pid>/smaps_rollup):
# forked workers (TIFF folder loading uses a ProcessPoolExecutor) share the parent's pages
# copy-on-write, and summing their RSS counts the parent's ~1 GB again per worker. The RSS
# sum (what resourceGovernor.engine_rss() sees) is kept as rss_children for comparison.
samples = []
_stop = threading.Event()


def _uss(pid):
    try:
        with open(f"/proc/{pid}/smaps_rollup") as fh:
            total = 0
            for line in fh:
                if line.startswith(("Private_Clean:", "Private_Dirty:")):
                    total += int(line.split()[1]) * 1024
            return total
    except OSError:
        return 0


def _rss_now(with_uss=True):
    rss = PROC.memory_info().rss
    kids_rss = 0
    kids_uss = 0
    n = 0
    for child in PROC.children(recursive=True):
        try:
            kids_rss += child.memory_info().rss
            if with_uss:
                kids_uss += _uss(child.pid)
            n += 1
        except Exception:
            pass
    return rss, (kids_uss if with_uss else kids_rss), n, kids_rss


def _sampler():
    while not _stop.is_set():
        try:
            rss, kids, n, kids_rss = _rss_now()
            vm = psutil.virtual_memory()
            samples.append((time.time(), rss, kids, n, vm.total - vm.available, kids_rss))
        except Exception:
            pass
        time.sleep(0.05)


def _trim():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


import django  # noqa: E402

django.setup()
from pipeline import resourceGovernor  # noqa: E402
from pipeline import views as V  # noqa: E402
from pipeline import preprocessingTools as PT  # noqa: E402
from pipeline import restoreTools as RT  # noqa: E402
from pipeline import registeredCleanup as RC  # noqa: E402
from pipeline import elasticNccBackfill as EB  # noqa: E402

# ---- observe the governor -------------------------------------------------------------
batches = []      # one entry per governed batch: tool, formula bytes, workers
scan_events = []  # (t_start, t_end, rss_at_start)
_orig_init = resourceGovernor.Batch.__init__
_orig_guard = resourceGovernor.Batch.guard


def _init(self, tool, workers, tier, peak_bytes_per_item, n_items, *args, **kwargs):
    _orig_init(self, tool, workers, tier, peak_bytes_per_item, n_items, *args, **kwargs)
    batches.append({"tool": str(tool), "formula_bytes": float(peak_bytes_per_item or 0),
                    "shared_bytes": float(getattr(self, "shared_bytes", 0) or 0),
                    "workers": int(workers), "n_items": int(n_items)})


def _hwm():
    """Peak RSS of this process (VmHWM) since start or the last _reset_hwm(), bytes."""
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    return 0


def _reset_hwm():
    """Linux: writing 5 to clear_refs resets VmHWM to the current RSS. Catches peaks too
    short for the 50 ms sampler (fast probes, short float64 temporaries)."""
    try:
        with open("/proc/self/clear_refs", "w") as fh:
            fh.write("5")
        return True
    except OSError:
        return False


hwm_marks = {}


def _guard(self, fn, peak_of=None):
    def observed(*args, **kwargs):
        rss, kids, _, _k = _rss_now()
        if "pre_scan_hwm" not in hwm_marks:
            # peak of everything before the first scan (reference preparation, plans)
            hwm_marks["pre_scan_hwm"] = _hwm()
            hwm_marks["scan_start_self"] = PROC.memory_info().rss
            _reset_hwm()
        ev = [time.time(), None, rss + kids, None]
        if peak_of is not None and args:
            try:
                ev[3] = float(peak_of(args[0]) or 0)
            except Exception:
                pass
        scan_events.append(ev)
        try:
            return fn(*args, **kwargs)
        finally:
            ev[1] = time.time()
    return _orig_guard(self, observed, peak_of=peak_of)


resourceGovernor.Batch.__init__ = _init
resourceGovernor.Batch.guard = _guard

# NOTE_BG: during the first run (2026-12-08) HomogenizeBackgroundView._background_scan_peak_bytes
# had lost its @staticmethod (since fixed). Kept as a guard: patched in memory only.
_bg_fn = PT.HomogenizeBackgroundView.__dict__.get("_background_scan_peak_bytes")
bg_patched = False
if _bg_fn is not None and not isinstance(_bg_fn, staticmethod):
    PT.HomogenizeBackgroundView._background_scan_peak_bytes = staticmethod(_bg_fn)
    bg_patched = True

req = lambda data: SimpleNamespace(data=data, query_params={}, user=None)  # noqa: E731

kind = spec["kind"]
project = spec["project"]
extra = {}


def run():
    if kind == "extract":
        view = V.ExtractScansView()
        extra["formula_cold"] = [view._extract_scan_peak_bytes(project, s) for s in spec["scans"]]
        resp = view.post(req({"directory": project, "scans": spec["scans"]}))
        return resp.data
    if kind == "preflight":
        resp = V.ExtractScansPreflightView().post(req({"directory": project, "scans": spec["scans"]}))
        view = V.ExtractScansView()
        # extraction's formula once the probe cache knows the real dtype/shape
        extra["extract_formula_after_probe"] = [view._extract_scan_peak_bytes(project, s) for s in spec["scans"]]
        extra["extract_formula_cold"] = None
        data = resp.data
        return {k: data[k] for k in list(data)[:6]} if isinstance(data, dict) else str(data)[:500]
    if kind == "percentile":
        d = {"directory": project, "reference": spec["reference"], "method": "percentile_normalize"}
        if spec.get("target"):
            d.update(onlyCurrentScan=True, selectedScan=spec["target"])
        return PT.MatchHistogramView().post(req(d)).data
    if kind == "threshold":
        d = {"directory": project, "reference": spec["reference"], "method": spec["method"]}
        if spec.get("target"):
            d.update(onlyCurrentScan=True, selectedScan=spec["target"])
        return PT.ApplyThresholdView().post(req(d)).data
    if kind == "background":
        return PT.HomogenizeBackgroundView().post(req({"directory": project, "background_value": None})).data
    if kind == "clahe":
        d = {"directory": project, "algorithm": "CLAHE",
             "parameters": {"kernel_size": 0, "clip_limit": 0.01, "nbins": 256}}
        if spec.get("target"):
            d.update(onlyCurrentScan=True, selectedScan=spec["target"])
        return RT.RestoreAllScansView().post(req(d)).data
    if kind == "backfill":
        return EB.BackfillElasticNccView().post(req({"directory": project})).data
    if kind == "regcleanup":
        d = {"directory": project}
        if spec.get("subjects"):
            d["subjects"] = spec["subjects"]
        return RC.RegisteredCleanupApplyView().post(req(d)).data
    raise ValueError(kind)


_trim()
time.sleep(0.3)
rss, kids, _, _k = _rss_now()
baseline = rss + kids
hwm_reset_ok = _reset_hwm()
t_sampler = threading.Thread(target=_sampler, daemon=True)
t_sampler.start()
t0 = time.time()
error = None
result = None
try:
    result = run()
except Exception as exc:  # noqa: BLE001
    import traceback
    traceback.print_exc()
    error = repr(exc)
t1 = time.time()
time.sleep(0.15)
_stop.set()
t_sampler.join()
hwm_end = _hwm()


def peak_in(ta, tb):
    best = None
    for s in samples:
        if ta <= s[0] <= tb:
            tot = s[1] + s[2]
            if best is None or tot > best[0]:
                best = (tot, s[1], s[2], s[3], s[4])
    return best


whole = peak_in(t0, t1 + 0.2) or (baseline, baseline, 0, 0, 0)
sys_base = samples[0][4] if samples else None
sys_peak = max((s[4] for s in samples), default=None)
row = {
    "id": spec["id"], "tool": spec.get("tool", kind), "kind": kind, "method": spec.get("method"),
    "format": spec.get("format"), "dtype": spec.get("dtype"), "shape": spec.get("shape"),
    "voxels": spec.get("voxels"), "workers": spec.get("workers", 1), "n_scans": len(spec.get("scans") or []) or spec.get("n_scans", 1),
    "baseline": baseline, "peak": max(whole[0], hwm_marks.get("pre_scan_hwm", 0), hwm_end),
    "growth": max(whole[0], hwm_marks.get("pre_scan_hwm", 0), hwm_end) - baseline,
    "sampled_growth": whole[0] - baseline, "hwm_end": hwm_end, "hwm_pre_scan": hwm_marks.get("pre_scan_hwm"),
    "hwm_reset_ok": hwm_reset_ok,
    "peak_self": whole[1], "peak_children": whole[2], "max_children": max((s[3] for s in samples), default=0),
    "max_self_growth": max((s[1] for s in samples), default=baseline) - baseline,
    "max_children_uss": max((s[2] for s in samples), default=0),
    # what resourceGovernor.engine_rss() would report: self RSS + children's full RSS
    "governor_view_growth": max((s[1] + s[5] for s in samples), default=baseline) - baseline,
    "sys_used_growth": (sys_peak - sys_base) if sys_base is not None else None,
    "seconds": round(t1 - t0, 2), "error": error, "batches": batches, "extra": extra,
    "bg_staticmethod_patched": bg_patched if kind == "background" else None,
}
# Per-scan window (inside the governor's guard): growth over the RSS when the first scan
# started (excludes reference preparation done before the batch, e.g. Align Thresholds).
if scan_events:
    ta = min(e[0] for e in scan_events)
    tb = max((e[1] or t1) for e in scan_events)
    w = peak_in(ta, tb + 0.1)
    if w:
        row["scan_start_rss"] = min(e[2] for e in scan_events)
        row["scan_peak"] = max(w[0], hwm_end)
        row["scan_growth"] = row["scan_peak"] - row["scan_start_rss"]
        row["scan_growth_sampled"] = w[0] - row["scan_start_rss"]
    row["scan_seconds"] = round(tb - ta, 2)
    row["scan_formula_each"] = [e[3] for e in scan_events]
formula = sum(b["formula_bytes"] for b in batches[:1])  # the per-scan formula of the tool's batch
row["formula_bytes"] = formula
row["growth_over_formula"] = (row["growth"] / formula) if formula else None
if "scan_growth" in row and formula:
    row["scan_growth_over_formula"] = row["scan_growth"] / formula
row["result"] = result if isinstance(result, (dict, list, str, type(None))) else str(result)
# timeline, decimated, for later plots/diagnosis
step = max(1, len(samples) // 400)
row["timeline"] = [(round(s[0] - t0, 2), s[1] + s[2] - baseline) for s in samples[::step]]
with open(out_path, "w") as fh:
    json.dump(row, fh, default=str)
print("BENCH_DONE", json.dumps({k: row[k] for k in ("id", "growth", "formula_bytes", "seconds", "error")}))
