"""Tables and fitted models from results.jsonl (memory bench, resource_bench_20261208).

python analyze.py > analysis_tables.md
Growth = peak memory while the tool's scan ran (inside resourceGovernor's guard) minus the
memory when that scan started: this process's exact peak RSS (VmHWM, reset at scan start)
or the 50 ms samples of RSS + children's private memory, whichever is larger. For tools
that prepare a reference before their batch (Align Thresholds) this excludes the reference.
Fits are least squares over the synthetic sizes: growth = a * voxels + c.
"""
import json
import os
from collections import defaultdict

import numpy as np

# Folder for inputs, runs and results (tens of GB at full size); never inside the code.
BENCH = os.path.expanduser(os.environ.get("AURORA_MEMORY_BENCH_DIR", "~/Documents/aurora_memory_bench"))
GB = 1e9


def rows():
    return [json.loads(line) for line in open(os.path.join(BENCH, "results.jsonl"))]


def g(r):
    return r.get("scan_growth", r.get("growth"))


def gb(x):
    return "" if x is None else f"{x / GB:.2f}"


def table(rs, cols):
    out = ["| " + " | ".join(c[0] for c in cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in rs:
        out.append("| " + " | ".join(str(c[1](r)) for c in cols) + " |")
    return "\n".join(out)


def vox(r):
    if r.get("voxels"):
        return r["voxels"]
    # real scans: the size the preflight probe read (extraction), or the formula's own count
    return REAL_VOXELS.get(r["id"].split("__")[-1])


REAL_VOXELS = {}


def ratio(a, b):
    return f"{a / b:.2f}" if a and b else ""


BASE_COLS = [
    ("run", lambda r: r["id"].split("__", 1)[1] if "__" in r["id"] else r["id"]),
    ("in dtype", lambda r: str(r.get("dtype") or "").replace("AIM AIMFILE_TYPE_D1Tshort", "AIM int16")),
    ("Mvox", lambda r: f"{vox(r) / 1e6:.0f}" if vox(r) else ""),
    ("growth GB", lambda r: gb(g(r))),
    ("formula GB", lambda r: gb(r.get("formula_bytes"))),
    ("growth / formula", lambda r: ratio(g(r), r.get("formula_bytes"))),
    ("B / voxel", lambda r: f"{g(r) / vox(r):.1f}" if vox(r) and g(r) else ""),
    ("s", lambda r: r.get("scan_seconds", r.get("seconds", ""))),
]
REAL_DTYPE = {}


def fit(points):
    x = np.array([p[0] for p in points], float)
    y = np.array([p[1] for p in points], float)
    if len(points) < 2:
        return y[0] / x[0], 0.0
    a, c = np.polyfit(x, y, 1)
    return a, c


def main():
    rs = rows()
    # sizes and dtypes of the real scans, from what the preflight probe read
    for r in rs:
        if r["kind"] == "preflight":
            name = r["id"].split("__")[-1]
            for b in r.get("batches", []):
                pass
    try:
        import nibabel as nib
        for r in rs:
            name = r["id"].split("__")[-1]
            if r["kind"] in ("percentile", "threshold", "background", "clahe") and not r.get("voxels"):
                pass
        for name in ("bh_cc_aa0470_skull",):
            p = os.path.join(BENCH, "inputs", "extracted", name, f"{name}.nii.gz")
            img = nib.load(p)
            REAL_VOXELS[name] = int(np.prod(img.shape[:3]))
            REAL_DTYPE[name] = "uint16 (AIM int16 after extraction)"
    except Exception:
        pass
    probe = {}
    for r in rs:
        if r["kind"] == "preflight" and r.get("extra", {}).get("extract_formula_after_probe"):
            probe[(r["format"], r["id"].split("__")[-1])] = r["extra"]["extract_formula_after_probe"][0]
    real_sizes = json.load(open(os.path.join(BENCH, "real_sizes.json"))) if os.path.exists(
        os.path.join(BENCH, "real_sizes.json")) else {}
    for name, info in real_sizes.items():
        REAL_VOXELS.setdefault(name, info["voxels"])
        REAL_DTYPE.setdefault(name, info["dtype"])

    by_kind = defaultdict(list)
    for r in rs:
        by_kind["side" if r["id"].startswith("side_") else r["kind"]].append(r)

    # ---------------- extraction
    ex = by_kind.get("extract", [])
    cols = BASE_COLS + [
        ("formula after preflight GB", lambda r: gb(probe.get((r["format"], r["id"].split("__")[-1])))),
        ("growth / that", lambda r: ratio(g(r), probe.get((r["format"], r["id"].split("__")[-1])))),
    ]
    print("### Extraction (one scan, AURORA_EXTRACT_WORKERS=1)\n")
    print("'formula' = _extract_scan_peak_bytes as the extract view computes it with no preflight "
          "cache (headers, else bytes on disk); 'after preflight' = the same formula once the "
          "preflight probe cached the real dtype/shape (the normal UI order).\n")
    print(table(ex, cols))
    print()
    for kind, title in (("preflight", "Extraction preflight probe"),
                        ("percentile", "Percentile Normalization"),
                        ("threshold", "Align Thresholds (growth excludes the reference preparation)"),
                        ("background", "Background Offset (auto estimate)"),
                        ("clahe", "CLAHE restore (kernel auto, clip 0.01, 256 bins)"),
                        ("backfill", "Elastic metrics backfill"),
                        ("regcleanup", "Registered cleanup (apply)")):
        items = by_kind.get(kind, [])
        if not items:
            continue
        if kind == "threshold":
            items = sorted(items, key=lambda r: (r["method"], vox(r) or 0))
        print(f"### {title}\n")
        print(table(items, BASE_COLS + [("error", lambda r: (r.get("error") or "")[:50])]))
        print()

    # ---------------- fits
    print("### Fits: growth = a x voxels + c (synthetic sizes 30/120/300 M)\n")
    print("| tool | method | format | in dtype | n | a (B/voxel) | c (GB) | formula B/voxel |")
    print("|---|---|---|---|---|---|---|---|")
    for kind in ("extract", "preflight", "percentile", "threshold", "background", "clahe"):
        groups = defaultdict(list)
        for r in by_kind.get(kind, []):
            name = r["id"].split("__")[-1]
            if not r.get("voxels") or not g(r) or r.get("error") or "aniso" in name:
                continue
            if not (name.startswith("syn_") or name.startswith("ex_")):
                continue
            groups[(r.get("method") or "", r.get("format"), r.get("dtype"))].append(r)
        # downstream: c from the uint16 fit is used for the single-size dtypes
        c_u16 = {}
        for key, grp in groups.items():
            if key[2] == "uint16" and len(grp) >= 3:
                c_u16[key[0]] = fit([(r["voxels"], g(r)) for r in grp])[1]
        for key, grp in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
            pts = [(r["voxels"], g(r)) for r in grp]
            if len(pts) >= 2:
                a, c = fit(pts)
                note = ""
            else:
                c = c_u16.get(key[0], 0.0)
                a = (pts[0][1] - c) / pts[0][0]
                note = " (c from uint16)"
            big = max(grp, key=lambda r: r["voxels"])
            fb = (big.get("formula_bytes") or 0) / big["voxels"]
            print(f"| {kind} | {key[0]} | {key[1]} | {key[2]} | {len(grp)} | {a:.1f} | {c / GB:.2f}{note} | {fb:.1f} |")
    print()

    # ---------------- anisotropic: bytes per output voxel
    iso = [r for r in ex if r["format"] == "nifti" and r.get("dtype") == "uint16" and "aniso" not in r["id"]]
    if iso:
        A, C = fit([(r["voxels"], g(r)) for r in iso])
        print("### Anisotropic extraction (30 M uint16 NIfTI)\n")
        print(f"Isotropic uint16 NIfTI fit: {A:.1f} B per voxel + {C / GB:.2f} GB.\n")
        for tag, vout in (("aniso_res", 300 * 400 * 468), ("aniso_reg", 300 * 320 * 624)):
            r = next((x for x in ex if x["id"].endswith(tag)), None)
            if not r:
                continue
            vin = r["voxels"]
            b_out = (g(r) - C - A * vin) / (vout - vin)
            print(f"- {tag}: in {vin / 1e6:.1f} M -> out {vout / 1e6:.1f} M voxels, growth {gb(g(r))} GB, "
                  f"formula {gb(r.get('formula_bytes'))} GB ({ratio(g(r), r.get('formula_bytes'))}x); extra per "
                  f"added output voxel ~{b_out:.1f} B; {r.get('seconds')} s")
        print()

    # ---------------- side by side
    side = by_kind.get("side", [])
    if side:
        print("### Side by side (120 M uint16; scans of one batch running at once)\n")
        print("| run | workers | scans | growth GB | formula per scan GB | workers x formula GB | growth / (workers x formula) | growth per scan GB | s |")
        print("|---|---|---|---|---|---|---|---|---|")
        for r in side:
            n = r.get("workers", 1)
            f = r.get("formula_bytes") or 0
            print(f"| {r['id']} | {n} | {r.get('n_scans')} | {gb(g(r))} | {gb(f)} | {gb(n * f)} | "
                  f"{ratio(g(r), n * f)} | {gb(g(r) / n if g(r) else None)} | {r.get('seconds')} |")
        print()

    # ---------------- what the governor itself saw (its "[resources]" summary line per run)
    gv = os.path.join(BENCH, "logs", "governor_vs_bench.json")
    if os.path.exists(gv):
        data = json.load(open(gv))
        print("### The governor's own measurement vs this bench (its printed 'engine memory grew by')\n")
        print("| run | governor GB | bench GB | governor / bench |")
        print("|---|---|---|---|")
        for rid, tool, ratio_, gov, bench, formula in sorted(data, key=lambda o: -(o[3] / o[4] if o[4] else 0)):
            if bench > 1.0 or gov > 5:
                print(f"| {rid} | {gov:.2f} | {bench:.2f} | {gov / bench if bench else 0:.2f} |")

if __name__ == "__main__":
    main()
