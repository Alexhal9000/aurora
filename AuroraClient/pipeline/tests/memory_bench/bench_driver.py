"""Aurora memory bench: what every optimized tool really uses per scan, against the
formula it plans with (resourceGovernor). First run 2026-12-08; its numbers are the
formulas in the tools. Run it before a release when a tool's code changed:

    cd ~/Documents/BHTools/Aurora/AuroraClient/pipeline/tests/memory_bench
    PY=~/Documents/BHTools/Aurora/musenv/bin/python
    $PY make_synthetic.py 30M 120M            # inputs (add 300M for the full set)
    AURORA_MEMORY_BENCH_SIZES=30M,120M $PY bench_driver.py extract preflight downstream_inputs \
        percentile threshold background clahe check

"check" fails (exit 1) when a tool used more than its formula x CALIBRATION_MARGIN on a
scan whose formula is 0.25 GB or more: fix the formula (or the tool) before shipping.
Each (tool, scan) runs in a fresh process with bench_worker.py; the folder is
AURORA_MEMORY_BENCH_DIR (default ~/Documents/aurora_memory_bench), never the code.
Optional: real scans in AURORA_MEMORY_BENCH_DIR/inputs/real/ (see REAL), registered
projects for regcleanup / backfill (REG_SOURCES). Missing ones are skipped.
Re-running a phase skips ids already in results.jsonl (delete the row to redo one).
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import time

import psutil

# Folder for inputs, runs and results (tens of GB at full size); never inside the code.
BENCH = os.path.expanduser(os.environ.get("AURORA_MEMORY_BENCH_DIR", "~/Documents/aurora_memory_bench"))
HERE = os.path.dirname(os.path.abspath(__file__))
AURORA = os.path.abspath(os.path.join(HERE, "..", "..", ".."))   # AuroraClient
PY = sys.executable
RESULTS = os.path.join(BENCH, "results.jsonl")
MEM_LIMIT_FRACTION = 0.70          # of total RAM, whole machine
JOB_TIMEOUT = 3600

SIZES = {"30M": (300, 320, 312), "120M": (480, 500, 500), "300M": (650, 680, 680)}
if os.environ.get("AURORA_MEMORY_BENCH_SIZES"):
    SIZES = {k: v for k, v in SIZES.items() if k in os.environ["AURORA_MEMORY_BENCH_SIZES"].split(",")}
DTYPES = ["uint8", "int16", "uint16", "float32"]
SUBTYPE = {"nifti": "NIfTI (.nii.gz)", "tiff_folder": "TIFF Folder", "multipage": "Multi-page TIFF",
           "aim": "SCANCO vivaCT"}
# synthetic thresholds (between background and object means, make_synthetic.RANGES)
SYN_THRESHOLD = {"uint8": 90, "int16": 0, "uint16": 16000, "float32": 0.25}

REAL = [
    # name, format, source path, dtype note
    ("bh_cc_aa0470_skull", "aim", "inputs/real/bh_cc_aa0470_skull.aim"),
    ("Amaju_e10_5_sample4_", "aim", "inputs/real/Amaju_e10_5_sample4_.aim"),
    ("WT_5178", "multipage", "inputs/real/WT_5178.tif"),
    ("xradia_Z_Ctr_4_Eby_5", "tiff_folder", "inputs/real/xradia_Z_Ctr_4_Eby_5"),
]


def done_ids():
    ids = set()
    if os.path.exists(RESULTS):
        for line in open(RESULTS):
            try:
                ids.add(json.loads(line)["id"])
            except Exception:
                pass
    return ids


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def run_job(spec, env_extra):
    rid = spec["id"]
    spec_path = os.path.join(BENCH, "runs", f"{rid}.spec.json")
    out_path = os.path.join(BENCH, "runs", f"{rid}.out.json")
    json.dump(spec, open(spec_path, "w"), indent=1)
    env = dict(os.environ)
    env.update({"AURORA_CONFIG_DIR": os.path.join(BENCH, "config"),
                "DJANGO_SETTINGS_MODULE": "AuroraClient.settings", "PYTHONUNBUFFERED": "1"})
    env.update(env_extra)
    log_path = os.path.join(BENCH, "logs", f"{rid}.log")
    total = psutil.virtual_memory().total
    with open(log_path, "w") as lf:
        proc = subprocess.Popen([PY, os.path.join(HERE, "bench_worker.py"), spec_path, out_path],
                                cwd=AURORA, env=env, stdout=lf, stderr=subprocess.STDOUT,
                                start_new_session=True)
        t0 = time.time()
        aborted = None
        while proc.poll() is None:
            vm = psutil.virtual_memory()
            if (vm.total - vm.available) > MEM_LIMIT_FRACTION * total:
                aborted = f"machine memory above {MEM_LIMIT_FRACTION:.0%}"
            elif time.time() - t0 > JOB_TIMEOUT:
                aborted = "timeout"
            if aborted:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                break
            time.sleep(0.25)
    if aborted or not os.path.exists(out_path):
        row = {"id": rid, "tool": spec.get("tool"), "kind": spec["kind"], "method": spec.get("method"),
               "format": spec.get("format"), "dtype": spec.get("dtype"), "voxels": spec.get("voxels"),
               "error": aborted or f"worker exited {proc.returncode} without output (see logs/{rid}.log)"}
    else:
        row = json.load(open(out_path))
        row.pop("timeline", None)
    with open(RESULTS, "a") as fh:
        fh.write(json.dumps(row, default=str) + "\n")
    g = row.get("scan_growth", row.get("growth"))
    log(f"{rid}: growth {g / 1e9 if g else float('nan'):.2f} GB, formula "
        f"{(row.get('formula_bytes') or 0) / 1e9:.2f} GB, {row.get('seconds')} s, error={row.get('error')}")
    return row


def fresh_dir(path):
    if os.path.exists(path):
        shutil.rmtree(path)
    os.makedirs(path)
    return path


# ---------------------------------------------------------------------------------------
def extraction_inputs():
    """(name, format, source abs path, dtype, shape, voxels) for every extraction input."""
    items = []
    for label, shape in SIZES.items():
        vox = shape[0] * shape[1] * shape[2]
        for dt in DTYPES:
            name = f"syn_{label}_{dt}"
            items.append((name, "nifti", f"{BENCH}/inputs/nifti/{name}.nii.gz", dt, list(shape), vox))
            items.append((name, "tiff_folder", f"{BENCH}/inputs/tiff_folder/{name}", dt, list(shape), vox))
            items.append((name, "multipage", f"{BENCH}/inputs/multipage/{name}.tif", dt, list(shape), vox))
    for name, fmt, rel in REAL:
        if os.path.exists(f"{BENCH}/{rel}"):
            items.append((name, fmt, f"{BENCH}/{rel}", None, None, None))
    # anisotropic voxels: same 30M uint16 data, (0.02, 0.02, 0.04) -> registration path,
    # (0.02, 0.025, 0.03) -> physical-space resampling; both to 0.02 mm (more output voxels)
    for tag in ("aniso_reg", "aniso_res"):
        name = f"syn_30M_uint16_{tag}"
        if not os.path.exists(f"{BENCH}/inputs/nifti/{name}.nii.gz"):
            continue
        items.append((name, "nifti", f"{BENCH}/inputs/nifti/{name}.nii.gz", "uint16", list(SIZES["30M"]),
                      SIZES["30M"][0] * SIZES["30M"][1] * SIZES["30M"][2]))
    return items


def link_source(project, name, fmt, src):
    if fmt == "nifti":
        os.symlink(src, os.path.join(project, f"{name}.nii.gz"))
    elif fmt == "tiff_folder":
        os.symlink(src, os.path.join(project, name))
    elif fmt == "multipage":
        os.symlink(src, os.path.join(project, f"{name}.tif"))
    elif fmt == "aim":
        os.symlink(src, os.path.join(project, f"{name}.aim"))


def phase_extract(kind):
    have = done_ids()
    for name, fmt, src, dt, shape, vox in extraction_inputs():
        rid = f"{kind}__{fmt}__{name}"
        if rid in have:
            continue
        project = fresh_dir(os.path.join(BENCH, "runs", rid))
        link_source(project, name, fmt, src)
        spec = {"id": rid, "kind": kind, "tool": kind, "project": project, "format": fmt, "dtype": dt,
                "shape": shape, "voxels": vox,
                "scans": [{"name": name, "subtype": SUBTYPE[fmt]}]}
        run_job(spec, {"AURORA_EXTRACT_WORKERS": "1"})


# ---------------------------------------------------------------------------------------
# Downstream inputs: extracted-layout scans (what Percentile / Thresholds / Background /
# CLAHE read). uint16 from real extraction runs; uint8 / float32 written directly.
DOWN = os.path.join(BENCH, "inputs", "extracted")


def phase_downstream_inputs():
    import nibabel as nib
    import numpy as np
    os.makedirs(DOWN, exist_ok=True)
    for label in SIZES:
        src_run = os.path.join(BENCH, "runs", f"extract__nifti__syn_{label}_uint16", "extracted", f"syn_{label}_uint16")
        dst = os.path.join(DOWN, f"ex_{label}_uint16")
        if not os.path.exists(dst):
            shutil.copytree(src_run, dst)
            for f in os.listdir(dst):   # rename files to the new subject name
                os.rename(os.path.join(dst, f), os.path.join(dst, f.replace(f"syn_{label}_uint16", f"ex_{label}_uint16")))
            meta_path = os.path.join(dst, f"ex_{label}_uint16.json")
            meta = json.load(open(meta_path))
            meta["name"] = f"ex_{label}_uint16"
            json.dump(meta, open(meta_path, "w"), indent=4)
    # same template in its source dtype, as an extracted scan (uint8 / float32 / int16 edits)
    for label in ["120M"]:
        for dt in ["uint8", "float32"]:
            name = f"ex_{label}_{dt}"
            dst = os.path.join(DOWN, name)
            if os.path.exists(dst):
                continue
            os.makedirs(dst)
            os.symlink(f"{BENCH}/inputs/nifti/syn_{label}_{dt}.nii.gz", os.path.join(dst, f"{name}.nii.gz"))
            meta = {"name": name, "voxel_size": 0.02, "threshold": SYN_THRESHOLD[dt],
                    "original_format": "NIfTI (.nii.gz)", "scaling_factor": 1}
            json.dump(meta, open(os.path.join(dst, f"{name}.json"), "w"), indent=4)
    # real extracted scan
    src = os.path.join(BENCH, "runs", "extract__aim__bh_cc_aa0470_skull", "extracted", "bh_cc_aa0470_skull")
    dst = os.path.join(DOWN, "bh_cc_aa0470_skull")
    if os.path.isdir(src) and not os.path.exists(dst):
        shutil.copytree(src, dst)
    log("downstream inputs: " + ", ".join(sorted(os.listdir(DOWN))))


def downstream_list():
    import nibabel as nib
    out = []
    for name in sorted(os.listdir(DOWN)):
        img = nib.load(os.path.join(DOWN, name, f"{name}.nii.gz"))
        out.append((name, str(img.get_data_dtype()), list(img.shape[:3]), int(np.prod(img.shape[:3]))))
    return out


def make_project(rid, subjects, reference=None):
    """runs/<rid>/extracted/<subject>/ with the input volumes symlinked and the json copied.
    subjects: list of (new_name, source_name). reference: (new_name, source_name) or None."""
    project = fresh_dir(os.path.join(BENCH, "runs", rid))
    ext = os.path.join(project, "extracted")
    os.makedirs(ext)
    pairs = list(subjects) + ([reference] if reference else [])
    for new, src in pairs:
        sdir = os.path.join(DOWN, src)
        ddir = os.path.join(ext, new)
        os.makedirs(ddir)
        for f in os.listdir(sdir):
            target = os.path.join(ddir, f.replace(src, new))
            if f.endswith(".json"):
                meta = json.load(open(os.path.join(sdir, f)))
                if f == f"{src}.json":
                    meta["name"] = new
                json.dump(meta, open(target, "w"), indent=4)
            elif f == f"{src}.nii.gz":
                os.symlink(os.path.realpath(os.path.join(sdir, f)), target)
    if reference:
        json.dump({"selected_reference": reference[0]}, open(os.path.join(ext, "project_settings.json"), "w"))
    return project


import numpy as np  # noqa: E402  (driver-side helpers)

THRESHOLD_METHODS = ["reference-calibrated", "histogram-matching", "otsus-method", "li-method",
                     "kapur-entropy", "same-threshold", "percentile-matching"]


def phase_downstream(kind):
    have = done_ids()
    for name, dt, shape, vox in downstream_list():
        methods = THRESHOLD_METHODS if kind == "threshold" else [None]
        for method in methods:
            rid = f"{kind}__{method or 'default'}__{name}"
            if rid in have:
                continue
            ref = ("ref", name) if kind in ("threshold", "percentile") else None
            project = make_project(rid, [("target", name)], ref)
            spec = {"id": rid, "kind": kind, "tool": kind, "project": project, "method": method,
                    "format": "extracted", "dtype": dt, "shape": shape, "voxels": vox,
                    "target": "target", "reference": "ref" if ref else None, "n_scans": 1}
            env = {"AURORA_PERCENTILE_WORKERS": "1", "AURORA_THRESHOLD_WORKERS": "1",
                   "AURORA_BACKGROUND_WORKERS": "1", "AURORA_RESTORE_WORKERS": "1"}
            run_job(spec, env)


def phase_side():
    """2 and 3 scans side by side: extraction and Percentile Normalization (120M uint16)."""
    have = done_ids()
    for n in (1, 2, 3):
        rid = f"side_extract_w{n}__nifti__syn_120M_uint16"
        if rid not in have:
            project = fresh_dir(os.path.join(BENCH, "runs", rid))
            scans = []
            for k in range(n):
                nm = f"syn_120M_uint16_{'abc'[k]}"
                link_source(project, nm, "nifti", f"{BENCH}/inputs/nifti/syn_120M_uint16.nii.gz")
                scans.append({"name": nm, "subtype": SUBTYPE["nifti"]})
            spec = {"id": rid, "kind": "extract", "tool": "extract", "project": project, "format": "nifti",
                    "dtype": "uint16", "shape": list(SIZES["120M"]), "voxels": int(np.prod(SIZES["120M"])),
                    "scans": scans, "workers": n}
            run_job(spec, {"AURORA_EXTRACT_WORKERS": str(n)})
        rid = f"side_percentile_w{n}__ex_120M_uint16"
        if rid not in have:
            subs = [(f"s{'abc'[k]}", "ex_120M_uint16") for k in range(n)]
            project = make_project(rid, subs, None)
            json.dump({"selected_reference": "sa"}, open(os.path.join(project, "extracted", "project_settings.json"), "w"))
            spec = {"id": rid, "kind": "percentile", "tool": "percentile", "project": project, "format": "extracted",
                    "dtype": "uint16", "shape": list(SIZES["120M"]), "voxels": int(np.prod(SIZES["120M"])),
                    "reference": "sa", "target": None, "workers": n, "n_scans": n}
            run_job(spec, {"AURORA_PERCENTILE_WORKERS": str(n)})


# ---------------------------------------------------------------------------------------
# Registered cleanup / metrics backfill on copies of real registered projects.
REG_SOURCES = {
    "tomas": (os.path.expanduser("~/Documents/Tomas_Nf1K14Cre_Tiff"), "WT_5099", ["WT_5178"]),
    "fish": (os.path.expanduser("~/Documents/Gudbjorg_fish"), "PC5435", ["PC5189"]),
}


def copy_registered(rid, key, drop_metrics=False):
    src_proj, ref, subs = REG_SOURCES[key]
    project = fresh_dir(os.path.join(BENCH, "runs", rid))
    ext = os.path.join(project, "extracted")
    os.makedirs(ext)
    # cache one full copy per source, hard-link it into each run (files are replaced, not
    # modified in place, by Aurora's atomic writers; json files are copied for real)
    cache = os.path.join(BENCH, "inputs", "registered", key)
    if not os.path.exists(cache):
        os.makedirs(cache)
        for name in [ref] + subs:
            shutil.copytree(os.path.join(src_proj, "extracted", name), os.path.join(cache, name))
        shutil.copy(os.path.join(src_proj, "extracted", "project_settings.json"), cache)
    for name in [ref] + subs:
        d = os.path.join(ext, name)
        os.makedirs(d)
        for root, dirs, files in os.walk(os.path.join(cache, name)):
            rel = os.path.relpath(root, os.path.join(cache, name))
            os.makedirs(os.path.join(d, rel), exist_ok=True)
            for f in files:
                s, t = os.path.join(root, f), os.path.join(d, rel, f)
                if f.endswith(".json"):
                    meta = json.load(open(s))
                    if drop_metrics and f == f"{name}.json" and name != ref:
                        meta.pop("elastic_ncc", None)
                        meta.pop("elastic_unmatched", None)
                    json.dump(meta, open(t, "w"), indent=4)
                else:
                    os.link(s, t)
    shutil.copy(os.path.join(cache, "project_settings.json"), ext)
    return project, ref, subs


def phase_registered(kind):
    import nibabel as nib
    have = done_ids()
    for key in REG_SOURCES:
        rid = f"{kind}__{key}"
        if rid in have or not (os.path.isdir(REG_SOURCES[key][0]) or
                               os.path.isdir(os.path.join(BENCH, "inputs", "registered", key))):
            continue
        project, ref, subs = copy_registered(rid, key, drop_metrics=(kind == "backfill"))
        shape = list(nib.load(os.path.join(project, "extracted", ref, f"{ref}.nii.gz")).shape[:3])
        spec = {"id": rid, "kind": kind, "tool": kind, "project": project, "format": "registered",
                "subjects": subs, "n_scans": len(subs)}
        run_job(spec, {"AURORA_REGISTERED_CLEANUP_WORKERS": "1", "AURORA_METRICS_BACKFILL_WORKERS": "1"})


def phase_check():
    """Every measured scan against its formula; exit 1 when one used more than the plan."""
    sys.path.insert(0, AURORA)
    from pipeline.resourceGovernor import CALIBRATION_MARGIN, GB
    rows = [json.loads(line) for line in open(RESULTS)] if os.path.exists(RESULTS) else []
    over = []
    for row in rows:
        if row.get("error") or int(row.get("workers") or 1) != 1:
            continue
        formula = float(row.get("formula_bytes") or 0)
        growth = float(row.get("scan_growth") or row.get("growth") or 0)
        if formula >= 0.25 * GB and growth > formula * CALIBRATION_MARGIN:
            over.append((growth / formula, row["id"], growth / GB, formula / GB))
    for ratio, rid, growth, formula in sorted(over, reverse=True):
        log(f"OVER {rid}: used {growth:.2f} GB, formula {formula:.2f} GB ({ratio:.2f}x)")
    log(f"check: {len(rows)} runs, {len(over)} over formula x {CALIBRATION_MARGIN}")
    if over:
        raise SystemExit(1)


def main():
    for phase in sys.argv[1:]:
        log(f"=== phase {phase}")
        if phase in ("extract", "preflight"):
            phase_extract(phase)
        elif phase == "downstream_inputs":
            phase_downstream_inputs()
        elif phase in ("percentile", "threshold", "background", "clahe"):
            phase_downstream(phase)
        elif phase == "side":
            phase_side()
        elif phase in ("regcleanup", "backfill"):
            phase_registered(phase)
        elif phase == "check":
            phase_check()
        else:
            raise SystemExit(f"unknown phase {phase}")
    log("ALL DONE " + " ".join(sys.argv[1:]))


if __name__ == "__main__":
    main()
