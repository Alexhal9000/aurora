"""Aurora Marketplace: "Inherit landmarks to current reference" (beta, 2026-12-09).

The third choice of the "Download and add to current project" dialog when the project has a
reference R. The published landmark sets of a Marketplace atlas M are carried onto R by
registration; M itself is NOT added to the project. Only R receives new landmark schemes.

Sandbox
-------
Everything runs in a throwaway mini project, ``<project>/extracted/inherit_sandbox``:

    inherit_sandbox/
        <M>.nii.gz                     the published atlas (placed like the import does)
        inherit_state.json             this module's record of the run (atomic writes)
        .inherit/<step>/               snapshots used to redo a step (see _snapshot)
        extracted/project_settings.json  copy of the project's settings; reference = R,
                                       plus one scheme per landmark set of M
        extracted/<R>/                 a COPY of R's current edit, stored as the sandbox's
                                       raw volume (<R>.nii.gz, same voxels, same voxel
                                       size, so the same mm frame), with that edit's
                                       landmark files and mask; no links, no market link
        extracted/<M>/                 M extracted by the normal extraction at the scaling
                                       whose voxel size is closest to R's

The sandbox folder has no ``inherit_sandbox.json``, so ``list_extracted_scan_names`` (and
every listing that requires ``<name>/<name>.json``) never takes it for a subject; landmark
scheme sweeps and project recovery skip it by name (SANDBOX_DIRNAME). A sandbox left by a
crash or a closed browser is deleted on project open (``cleanup_leftover``, called by
crashSafety._recover_project) and before a new run. It is always deleted with
``remove_subject_folder`` (one rename into ``.aurora_trash``, then the slow delete), never
copied back: the real project only changes at "Accept".

Steps (each one engine call that returns metrics and a verdict {ok | retry | ask})
------------------------------------------------------------------------------
The dialog runs the heavy work through the app's own endpoints, on the sandbox, exactly as
the user would run them on a project (so their progress reaches the usual progress bar and
the results are produced by the same code): this module says WHAT to run (``request``:
endpoint and body) and judges the result; the verdict logic lives here.

  1. prepare     ``begin`` (background job, marketClient status): downloads missing items,
                 builds the sandbox and places M; the dialog extracts M (/extract-scans/);
                 ``finish_prepare`` sets M's published threshold and writes its landmark
                 sets (pooling shift as in the import).
  2. rigid       M is the subject, R the sandbox reference. ALPACA with scaling first;
                 judged by the stored rigid quality (Dice of the thresholded foregrounds,
                 rigidAlignmentQuality). Fallbacks: GPU rigid (when there is a GPU), then
                 ANTs rigid (GPU rigid first: on the C57 test it took 2 min against 15 min
                 for ANTs, with a slightly higher Dice). At most RIGID_MAX_RETRIES retries,
                 then "ask".
  3. elastic     M onto R with the guided default (CC level 3, validated 2026-11-26) or the
                 user's choice; judged by the stored elastic metrics (Dice, NCC, folding).
                 One retry (FireANTs on a GPU, else CC level 4), then "ask". The elastic
                 Benchmark needs >= 3 subjects and the sandbox has one, so it is not offered.
  4. propagate   M's landmarks, carried onto M's aligned edit by the rigid step, are mapped
                 to R through the elastic warps (direction D1: M is the subject of R, so R's
                 frame is never resampled and no rigid transform has to be inverted):
                   x_R = x_S + U_inv(x_S)     the app's subject-to-reference transfer
                 and checked with the forward field: |x_R + U_fwd(x_R) - x_S| is the inverse
                 consistency of the two warps at each landmark (reported, judged). A
                 fixed-point refinement x_R = x_S - U_fwd(x_R) was tried (2026-12-09): it did
                 not lower that residual below the ~0.3-voxel floor of the field sampling and
                 did not change the accuracy, so it is not used (RESULTS.md, Part 2).
                 Judged by: every point inside R's volume, and the landmark-to-surface
                 distance on R compared with the published distance on M. Snapping is chosen
                 per set in the dialog (``set_options``: snap on / off / automatic, onto R's
                 outer shell or onto R's full surface). Automatic snaps onto the outer shell
                 only if the published set lies on M's surface (mean distance
                 < SNAP_SURFACE_VOXELS).
  5. accept      inside subject_transaction on the real R: new schemes (import rules, never
                 a scheme in use), the landmark files of R's current edit, and a
                 ``market_inherit`` record on R's JSON (scientific report). Then the sandbox
                 is deleted.
  6. discard     deletes the sandbox (also done when the dialog closes).

Thresholds of the verdicts are provisional (recorded with each verdict, VERDICT_THRESHOLDS)
and were set from the C57 tests of 2026-12-09 (RESULTS.md, "Part 2").
"""

from __future__ import annotations

import glob
import hashlib
import json
import logging
import os
import shutil
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from . import marketClient
from .atlas_paths import read_selected_reference, write_project_reference
from .coordinateFrames import is_preserved_mesh_metadata, load_project_settings, save_project_settings
from .crashSafety import atomic_copy, atomic_write_json, remove_subject_folder, subject_transaction
from .landmarkSchemes import (
    MAIN_SCHEME_ID,
    MARKET_KEY,
    add_market_scheme,
    custom_scheme_ids,
    free_scheme_name,
    generate_scheme_id,
    landmarks_filename,
)
from .marketClient import MarketError
from .marketLink import MARKET_LINK_KEY, landmarks_locked, link_of
from . import marketProjectImport as mpi

logger = logging.getLogger(__name__)

SANDBOX_DIRNAME = "inherit_sandbox"
STATE_FILE = "inherit_state.json"
SNAPSHOT_DIRNAME = ".inherit"
# R's JSON key of the inherit records (a list: one entry per accepted run).
INHERIT_KEY = "market_inherit"

# Rigid ladder (automatic mode): first method, then the fallbacks in order (GPU rigid is
# skipped without a GPU).
RIGID_LADDER = ("alpaca", "gpu-rigid", "ants")
RIGID_METHODS = ("alpaca", "ants", "gpu-rigid", "dino-reg")
RIGID_MAX_RETRIES = 2
# Elastic: guided default, then the one retry.
ELASTIC_DEFAULT = "guided-cc-3"
ELASTIC_METHODS = ("guided-cc-1", "guided-cc-2", "guided-cc-3", "guided-cc-4", "guided-cc-5",
                   "guided-mattes-3", "guided-demons-3", "fireants")
ELASTIC_MAX_RETRIES = 1
# The published set "lies on M's surface" below this mean distance (voxels of M).
SNAP_SURFACE_VOXELS = 0.5

# Provisional verdict thresholds (see module docstring). Dice values use the app's
# convention (each volume at its own threshold, rigidAlignmentQuality / elastic_dice).
VERDICT_THRESHOLDS = {
    "rigid_min_dice": 0.60,             # below: the rigid did not find the skull
    "elastic_min_dice": 0.80,           # below: elastic did not match the surfaces
    "elastic_min_gain": 0.0,            # elastic Dice must not be below the rigid Dice
    "elastic_max_folding_pct": 0.5,     # elasticAutoBenchmark.MAX_FOLDING_PCT
    "propagate_max_surface_voxels": 2.0,  # mean landmark-to-surface distance on R ...
    "propagate_surface_margin_voxels": 1.0,  # ... or the published distance on M + this
    "propagate_max_residual_voxels": 1.0,  # inverse consistency of the two warps
}

# Sandboxes of runs that are live in this engine (project-open recovery leaves them alone).
_ACTIVE = set()
_ACTIVE_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Sandbox paths, lifetime
# ---------------------------------------------------------------------------

def _key(directory: str) -> str:
    return os.path.normcase(os.path.abspath(os.path.expanduser(directory or "")))


def sandbox_path(directory: str) -> str:
    return os.path.join(os.path.abspath(os.path.expanduser(directory)), "extracted", SANDBOX_DIRNAME)


def is_sandbox_dir(path: str) -> bool:
    """True for ``<project>/extracted/inherit_sandbox`` (listings and recovery skip it)."""
    path = os.path.abspath(path)
    return (os.path.basename(path) == SANDBOX_DIRNAME
            and os.path.basename(os.path.dirname(path)) == "extracted")


def _set_active(directory: str, active: bool):
    with _ACTIVE_LOCK:
        (_ACTIVE.add if active else _ACTIVE.discard)(_key(directory))


def is_active(directory: str) -> bool:
    with _ACTIVE_LOCK:
        return _key(directory) in _ACTIVE


def remove_sandbox(directory: str, reason: str) -> bool:
    """Delete the sandbox of a project (crash-safe: remove_subject_folder). Logged."""
    path = sandbox_path(directory)
    if not os.path.isdir(path):
        _set_active(directory, False)
        return False
    remove_subject_folder(path)
    _set_active(directory, False)
    logger.info("Marketplace inherit: sandbox deleted (%s): %s", reason, path)
    print(f"[market-inherit] sandbox deleted ({reason}): {path}")
    return True


def cleanup_leftover(directory: str) -> bool:
    """Project open (crashSafety._recover_project): delete a sandbox no live run owns."""
    if not directory or is_active(directory) or not os.path.isdir(sandbox_path(directory)):
        return False
    return remove_sandbox(directory, "left over from an earlier run")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _read_json(path) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _state_path(directory: str) -> str:
    return os.path.join(sandbox_path(directory), STATE_FILE)


def load_state(directory: str) -> dict:
    state = _read_json(_state_path(directory))
    if not state or not is_active(directory):
        raise MarketError("No landmark inheritance is running for this project. Start it again.")
    return state


def _save_state(directory: str, state: dict):
    atomic_write_json(_state_path(directory), state, indent=2)


def _subject_dir(root: str, name: str) -> str:
    return os.path.join(root, "extracted", name)


def _landmark_positions(path: str):
    import numpy as np
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [dict(lm) for lm in data], np.asarray([lm["position"] for lm in data], dtype=np.float64)


def _distance_stats(distances, voxel: float) -> dict:
    import numpy as np
    d = np.asarray(distances, dtype=np.float64)
    if d.size == 0:
        return {}
    return {"mean_mm": float(d.mean()), "median_mm": float(np.median(d)), "max_mm": float(d.max()),
            "mean_vox": float(d.mean() / voxel), "median_vox": float(np.median(d) / voxel),
            "max_vox": float(d.max() / voxel)}


# ---------------------------------------------------------------------------
# The reference R: what is copied, what is refused
# ---------------------------------------------------------------------------

def _current_edit_stem(directory: str, reference: str) -> str:
    """R's current edit (newest edit, raw when unedited); refused when it is not a volume."""
    from .linkedScans import list_edit_stems
    stems = list_edit_stems(directory, reference)
    stem = stems[-1] if stems else reference
    if "elastic" in stem.lower():
        raise MarketError("The reference's newest edit is an elastic registration. Landmarks are "
                          "inherited onto a non-elastic edit: undo it first.")
    if not os.path.isfile(os.path.join(_subject_dir(directory, reference), f"{stem}.nii.gz")):
        raise MarketError("The reference's current edit is not a voxel volume.")
    return stem


def reference_facts(directory: str, atlas_item: Optional[str] = None) -> dict:
    """R, its current edit and metadata; MarketError when R cannot receive landmarks."""
    directory = os.path.expanduser(directory or "")
    reference = read_selected_reference(directory)
    json_path = os.path.join(_subject_dir(directory, reference or "_"), f"{reference}.json")
    if not reference or not os.path.isfile(json_path):
        raise MarketError("This project has no reference.")
    metadata = _read_json(json_path)
    if is_preserved_mesh_metadata(metadata):
        raise MarketError("The reference is a mesh: landmarks can only be inherited by a voxel-based reference.")
    if not isinstance(metadata.get("voxel_size"), (int, float)) or "threshold" not in metadata:
        raise MarketError("The reference is not a voxel-based scan.")
    link = link_of(metadata)
    if link and atlas_item and link.get("atlas_item") == atlas_item:
        raise MarketError("The reference is this Marketplace atlas: it already has these landmarks.")
    stem = _current_edit_stem(directory, reference)
    return {"name": reference, "stem": stem, "metadata": metadata, "json_path": json_path}


# ---------------------------------------------------------------------------
# Step 1: prepare (background job, then finish_prepare after extraction)
# ---------------------------------------------------------------------------

def begin(token: str, lab_origin: str, directory: str, collection_uuid: str):
    """Start step 1 (background job 'inherit'; progress in marketClient.status_payload)."""
    directory = os.path.expanduser(directory or "")
    if not directory or not os.path.isdir(directory):
        raise MarketError("Open a project first.")
    collection = mpi._fetch_collection(token, lab_origin, collection_uuid)
    atlas, sets = mpi._collection_items(collection)
    if not sets:
        raise MarketError("This atlas was published without landmarks.")
    reference_facts(directory, atlas["uuid"])         # refuse before anything is written
    marketClient._start_job("inherit", _begin_job, token, marketClient._origin(lab_origin),
                            directory, collection)


def _begin_job(token, origin, directory, collection):
    atlas, sets = mpi._collection_items(collection)
    wanted = [atlas["uuid"]] + [s["uuid"] for s in sets]
    for k, item_uuid in enumerate(wanted, start=1):
        marketClient._check_cancel()
        if not (marketClient.library_root() / item_uuid / "manifest.json").is_file():
            marketClient._set_state(phase=f"Downloading item {k} of {len(wanted)}")
            marketClient._download_job(token, origin, item_uuid)     # verified, or raises
    marketClient._set_state(phase="Preparing", bytes_done=0, bytes_total=0)

    ref = reference_facts(directory, atlas["uuid"])
    reference, stem, ref_meta = ref["name"], ref["stem"], ref["metadata"]
    # A sandbox of an earlier run (crash, closed dialog) goes first.
    remove_sandbox(directory, "before a new run")
    _set_active(directory, True)
    try:
        return _build_sandbox(directory, collection, atlas, sets, reference, stem, ref_meta)
    except Exception:
        remove_sandbox(directory, "preparation failed")
        raise


def _build_sandbox(directory, collection, atlas, sets, reference, stem, ref_meta):
    from .editThresholds import resolve_edit_threshold

    sandbox = sandbox_path(directory)
    real_ref_dir = _subject_dir(directory, reference)
    sb_ref_dir = _subject_dir(sandbox, reference)
    os.makedirs(sb_ref_dir)

    # Settings: the project's (general settings, label names, schemes), reference = R.
    settings = load_project_settings(directory)
    save_project_settings(sandbox, settings)
    write_project_reference(sandbox, reference)

    # Landmark sets of M: which real-project scheme each would land in (import rules), with
    # the new ids drawn now; the sandbox gets the same schemes so the app's tools can read
    # and write them there.
    plan = mpi.scheme_plan(directory, collection.get("uuid") or "", sets)
    taken = set(custom_scheme_ids(directory))
    for entry in plan:
        if entry["action"] == "reuse":
            # The atlas was imported before and its scheme is in use: inheriting never
            # writes into a used scheme, so it gets a scheme of its own.
            entry.update(action="create", scheme=None, name=free_scheme_name(directory, entry["name"]),
                         note="The scheme of this set is in use: added as its own scheme.")
        if entry["action"] == "create" and not entry["scheme"]:
            entry["scheme"] = generate_scheme_id(sorted(taken))
        if entry["scheme"] != MAIN_SCHEME_ID:
            taken.add(entry["scheme"])
            add_market_scheme(sandbox, entry["scheme"], entry["name"],
                              {"collection": collection.get("uuid"), "item": entry["item"]})

    # R: its current edit becomes the sandbox raw volume (same voxels -> same mm frame).
    threshold = resolve_edit_threshold(ref_meta, real_ref_dir, reference, stem)
    volume = os.path.join(real_ref_dir, f"{stem}.nii.gz")
    atomic_copy(volume, os.path.join(sb_ref_dir, f"{reference}.nii.gz"))
    mask = os.path.join(real_ref_dir, f"{stem}.nii.mask.gz")
    if os.path.isfile(mask):
        atomic_copy(mask, os.path.join(sb_ref_dir, f"{reference}.nii.mask.gz"))
    for path in glob.glob(os.path.join(glob.escape(real_ref_dir), f"{glob.escape(stem)}_landmark*.json")):
        atomic_copy(path, os.path.join(sb_ref_dir, reference + os.path.basename(path)[len(stem):]))
    sb_meta = {k: v for k, v in ref_meta.items()
               if k not in ("old_thresholds", MARKET_LINK_KEY, INHERIT_KEY, "linked_to", "link_channel",
                            "linked_edit_ops", "faulty", "flag", "elastic_to")}
    sb_meta["threshold"] = threshold
    # The edit's lossy preview volume (what the app's mesh views load) becomes the sandbox raw
    # lossy, with its own compression row renamed, so the dialog shows R's current edit.
    lossy_name = f"{reference}_lossy{stem[len(reference):]}.nii.gz"
    lossy_rows = [dict(row, filename=f"{reference}_lossy.nii.gz") for row in (ref_meta.get("lossy_compression") or [])
                  if isinstance(row, dict) and row.get("filename") == lossy_name]
    if lossy_rows and os.path.isfile(os.path.join(real_ref_dir, lossy_name)):
        atomic_copy(os.path.join(real_ref_dir, lossy_name), os.path.join(sb_ref_dir, f"{reference}_lossy.nii.gz"))
        sb_meta["lossy_compression"] = lossy_rows[:1]
    else:
        sb_meta["lossy_compression"] = []
    atomic_write_json(os.path.join(sb_ref_dir, f"{reference}.json"), sb_meta, indent=4)

    # M: the published file in the sandbox root, extracted by the dialog next.
    facts = atlas.get("facts") or {}
    options = mpi._scaling_options(facts)
    ref_voxel = float(ref_meta["voxel_size"])
    choice = min(options, key=lambda o: (abs(min(o["voxel_size"]) - ref_voxel), o["factor"]))
    scan_name = mpi._scan_name_from_title(collection.get("title") or "", atlas["uuid"])
    if scan_name == reference:
        scan_name = f"{scan_name}_atlas"
    atomic_copy(str(marketClient.library_root() / atlas["uuid"] / "atlas.nii.gz"),
                os.path.join(sandbox, f"{scan_name}.nii.gz"))

    manifest = marketClient._read_json(marketClient.library_root() / atlas["uuid"] / "manifest.json")
    state = {
        "format": 1,
        "started_at": _now(),
        "directory": os.path.abspath(directory),
        "reference": reference,
        "reference_stem": stem,
        "reference_sha256": _sha256(volume),
        "reference_threshold": threshold,
        "reference_voxel": ref_voxel,
        "atlas_scan": scan_name,
        "scaling_factor": choice["factor"],
        "scaling": choice,
        "collection": {"uuid": collection.get("uuid"), "title": collection.get("title") or "",
                       "doi": collection.get("doi") or ""},
        "atlas": {"item": atlas["uuid"], "title": manifest.get("title") or atlas.get("title") or "",
                  "version": manifest.get("version", 1), "licence": manifest.get("licence"),
                  "licence_label": manifest.get("licence_label"), "uploader": manifest.get("uploader") or {},
                  "published_at": manifest.get("published_at"),
                  "sha256": ((manifest.get("files") or {}).get("atlas.nii.gz") or {}).get("sha256"),
                  "threshold": facts.get("threshold")},
        "sets": plan,
        "steps": {},
    }
    _save_state(directory, state)
    logger.info("Marketplace inherit: sandbox ready for %s (reference %s, edit %s, scaling %s)",
                directory, reference, stem, choice["factor"])
    return {"sandbox": sandbox, "scan_name": scan_name, "scaling_factor": choice["factor"],
            "scan": {"name": scan_name, "type": "ct_image", "subtype": mpi.NIFTI_SUBTYPE},
            "request": {"path": "/extract-scans/",
                        "body": {"directory": sandbox, "scans": [{"name": scan_name, "type": "ct_image",
                                                                  "subtype": mpi.NIFTI_SUBTYPE}],
                                 "scaling_factor": choice["factor"]}}}


def finish_prepare(directory: str) -> dict:
    """Step 1, after the dialog extracted M in the sandbox: published threshold, landmark
    sets (pooling shift as in the import), then the first rigid request."""
    import numpy as np
    from . import views as _views

    state = load_state(directory)
    sandbox = sandbox_path(directory)
    scan = state["atlas_scan"]
    json_path = os.path.join(_subject_dir(sandbox, scan), f"{scan}.json")
    metadata = _read_json(json_path)
    if not metadata or "voxel_size" not in metadata:
        raise MarketError("The atlas was not extracted. Try again.")
    factor = int(metadata.get("scaling_factor", 1) or 1)
    shift = mpi.pooling_shift_mm(factor, float(metadata["voxel_size"]) / factor)
    metadata["threshold"] = mpi.stored_threshold(state["atlas"]["threshold"], metadata)
    atomic_write_json(json_path, metadata, indent=4)

    m_meta, mesh_json_path, sub_path, vertices, faces = _views._load_upload_mesh_and_metadata(sandbox, scan, scan)
    voxel = float(m_meta["voxel_size"])
    published = {}
    for entry in state["sets"]:
        landmarks = mpi._load_landmarks(entry["item"])
        if shift:
            landmarks = [dict(lm, position=[float(c) - shift for c in lm["position"]]) for lm in landmarks]
        positions = np.asarray([lm["position"] for lm in landmarks], dtype=np.float64)
        distances, mean_distance, std_distance, outliers, outliers_six = (
            _views._compute_landmark_mesh_distances(positions, vertices, faces, voxel))
        _views._save_landmarks_bundle(sandbox, sub_path, scan, scan, m_meta, mesh_json_path, landmarks,
                                      distances, mean_distance, std_distance, outliers, outliers_six,
                                      scheme_id=entry["scheme"])
        published[entry["scheme"]] = {"num_landmarks": len(landmarks), **_distance_stats(distances, voxel)}
    _snapshot(directory, "rigid")
    metrics = {"voxel_size": voxel, "scaling_factor": factor, "landmark_shift_mm": shift,
               "threshold": metadata["threshold"], "published_surface": published}
    state = load_state(directory)
    state["steps"]["prepare"] = {"metrics": metrics, "verdict": {"status": "ok"}}
    _save_state(directory, state)
    logger.info("Marketplace inherit: prepared %s (scaling %s, shift %.6f mm, published distance to "
                "M's surface %s)", scan, factor, shift,
                {k: round(v.get("mean_vox", 0), 4) for k, v in published.items()})
    return {"metrics": metrics, "verdict": {"status": "ok", "next": {"step": "rigid", "method": RIGID_LADDER[0]}},
            "state": public_state(directory)}


# ---------------------------------------------------------------------------
# Redo support: a step starts from the snapshot taken when the previous step finished
# ---------------------------------------------------------------------------

def _snapshot(directory: str, before_step: str):
    """Remember M's folder as it is before ``before_step`` (file list + JSON copy)."""
    sandbox = sandbox_path(directory)
    scan = _read_json(_state_path(directory))["atlas_scan"]
    folder = _subject_dir(sandbox, scan)
    target = os.path.join(sandbox, SNAPSHOT_DIRNAME, before_step)
    os.makedirs(target, exist_ok=True)
    atomic_copy(os.path.join(folder, f"{scan}.json"), os.path.join(target, f"{scan}.json"))
    atomic_write_json(os.path.join(target, "files.json"), sorted(os.listdir(folder)))


def _restore(directory: str, before_step: str):
    """Put M's folder back as it was before ``before_step`` (removes what came after)."""
    sandbox = sandbox_path(directory)
    scan = _read_json(_state_path(directory))["atlas_scan"]
    folder = _subject_dir(sandbox, scan)
    target = os.path.join(sandbox, SNAPSHOT_DIRNAME, before_step)
    keep = set(json.loads(Path(target, "files.json").read_text(encoding="utf-8")))
    for name in os.listdir(folder):
        if name in keep:
            continue
        path = os.path.join(folder, name)
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path, ignore_errors=True)   # sandbox only (debug images, txn leftovers)
        else:
            os.remove(path)
    atomic_copy(os.path.join(target, f"{scan}.json"), os.path.join(folder, f"{scan}.json"))


# ---------------------------------------------------------------------------
# Steps 2 and 3: what to run (request) and how it went (judge)
# ---------------------------------------------------------------------------

def _rigid_request(state: dict, method: str) -> dict:
    body = {"directory": sandbox_path(state["directory"]), "reference": state["reference"], "method": method,
            "allow_cpu": True}
    if method == "alpaca":
        body.update(scaling=True)
    return {"path": "/align-to-reference/", "body": body}


def _elastic_request(state: dict, method: str) -> dict:
    # The app's defaults of the elastic menu (mainAurora.js): affine initialization on,
    # one pass, Use mask on, no Dice adjustment, no distance map.
    body = {"directory": sandbox_path(state["directory"]), "reference": state["reference"],
            "quick_registration": method, "affine_initialization": True, "double_pass": False,
            "use_mask": True, "do_dice_adjustment": False, "use_distance_map": False,
            "subjects": [state["atlas_scan"]]}
    return {"path": "/elastic-registration/", "body": body}


def _gpu_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001 - no torch / no driver: no GPU methods
        return False


def plan_step(directory: str, step: str, method: Optional[str] = None) -> dict:
    """Reset the sandbox to before ``step`` and return the request that runs it."""
    state = load_state(directory)
    if step == "rigid":
        method = method or RIGID_LADDER[0]
        if method not in RIGID_METHODS:
            raise MarketError("Unknown rigid method.")
        if "prepare" not in state["steps"]:
            raise MarketError("Prepare first.")
        _restore(directory, "rigid")
        state["steps"].pop("elastic", None)
        state["steps"].pop("propagate", None)
        request = _rigid_request(state, method)
    elif step == "elastic":
        method = method or ELASTIC_DEFAULT
        if method not in ELASTIC_METHODS:
            raise MarketError("Unknown elastic method.")
        if (state["steps"].get("rigid") or {}).get("verdict", {}).get("status") not in ("ok", "ask"):
            raise MarketError("Run the rigid step first.")
        _restore(directory, "elastic")
        state["steps"].pop("propagate", None)
        request = _elastic_request(state, method)
    else:
        raise MarketError("Unknown step.")
    record = state["steps"].setdefault(step, {"attempts": []})
    record["running"] = {"method": method, "started_at": _now()}
    _save_state(directory, state)
    return {"step": step, "method": method, "request": request}


def _rigid_metrics(state: dict) -> dict:
    sandbox = sandbox_path(state["directory"])
    scan = state["atlas_scan"]
    meta = _read_json(os.path.join(_subject_dir(sandbox, scan), f"{scan}.json"))
    quality = meta.get("rigid_alignment_quality") or {}
    aligned = bool(glob.glob(os.path.join(glob.escape(_subject_dir(sandbox, scan)), f"{glob.escape(scan)}_edit_*_aligned.nii.gz")))
    return {"aligned": aligned, "dice": quality.get("dice"), "alignment_error": bool(meta.get("alignment_error")),
            "alignment_score": meta.get("alignment_score"), "scale": meta.get("alignment_scale"),
            "method": meta.get("alignment_method")}


def _elastic_metrics(state: dict) -> dict:
    sandbox = sandbox_path(state["directory"])
    scan = state["atlas_scan"]
    meta = _read_json(os.path.join(_subject_dir(sandbox, scan), f"{scan}.json"))
    regularity = meta.get("elastic_regularity") or {}
    folding = regularity.get("folding_fraction")
    return {"registered": meta.get("elastic_to") == state["reference"], "dice": meta.get("elastic_dice"),
            "ncc": meta.get("elastic_ncc"), "surface": meta.get("elastic_surface_distance"),
            "unmatched": meta.get("elastic_unmatched"),
            "folding_pct": None if folding is None else 100.0 * float(folding),
            "min_jacobian": regularity.get("min_jacobian"), "sd_log_jacobian": regularity.get("sd_log_jacobian"),
            "settings": meta.get("elastic_settings")}


def judge_step(directory: str, step: str, mode: str = "auto") -> dict:
    """Metrics of the step that just ran and the verdict: ok, retry (with the next method,
    automatic mode only) or ask (the user decides: redo with another method or go on)."""
    state = load_state(directory)
    record = state["steps"].get(step)
    if not record or not record.get("running"):
        raise MarketError("This step was not started.")
    method = record.pop("running")["method"]
    th = VERDICT_THRESHOLDS
    if step == "rigid":
        metrics = _rigid_metrics(state)
        good = metrics["aligned"] and not metrics["alignment_error"] and (metrics["dice"] or 0) >= th["rigid_min_dice"]
        record["attempts"].append({"method": method, "metrics": metrics, "ok": good})
        tried = [a["method"] for a in record["attempts"]]
        if good:
            verdict = {"status": "ok"}
        elif mode == "auto" and len(record["attempts"]) <= RIGID_MAX_RETRIES:
            remaining = [m for m in RIGID_LADDER if m not in tried and (m != "gpu-rigid" or _gpu_available())]
            verdict = ({"status": "retry", "method": remaining[0]} if remaining else
                       {"status": "ask", "reason": "No rigid method placed the atlas on the reference."})
        else:
            best = max(record["attempts"], key=lambda a: a["metrics"].get("dice") or 0)
            verdict = {"status": "ask", "reason": "The atlas does not overlap the reference well after the rigid step.",
                       "best_method": best["method"]}
        if verdict["status"] in ("retry",):
            reason = (f"Rigid ({method}) Dice {metrics['dice'] if metrics['dice'] is not None else 'n/a'} "
                      f"< {th['rigid_min_dice']}" + (" (ALPACA reported an alignment error)" if metrics["alignment_error"] else ""))
            verdict["reason"] = reason
    elif step == "elastic":
        metrics = _elastic_metrics(state)
        rigid_dice = (_final_attempt(state, "rigid") or {}).get("metrics", {}).get("dice") or 0
        problems = []
        if not metrics["registered"]:
            problems.append("the registration did not finish")
        if (metrics["dice"] or 0) < th["elastic_min_dice"]:
            problems.append(f"Dice {metrics['dice']} < {th['elastic_min_dice']}")
        if (metrics["dice"] or 0) < rigid_dice + th["elastic_min_gain"]:
            problems.append(f"Dice below the rigid Dice {rigid_dice:.3f}")
        if metrics["folding_pct"] is not None and metrics["folding_pct"] > th["elastic_max_folding_pct"]:
            problems.append(f"folding {metrics['folding_pct']:.3f}% > {th['elastic_max_folding_pct']}%")
        good = not problems
        record["attempts"].append({"method": method, "metrics": metrics, "ok": good})
        if good:
            verdict = {"status": "ok"}
        elif mode == "auto" and len(record["attempts"]) <= ELASTIC_MAX_RETRIES:
            retry = "fireants" if _gpu_available() else "guided-cc-4"
            retry = retry if retry != method else "guided-cc-4"
            verdict = {"status": "retry", "method": retry, "reason": "; ".join(problems)}
        else:
            verdict = {"status": "ask", "reason": "Elastic registration: " + "; ".join(problems)}
    else:
        raise MarketError("Unknown step.")
    record["verdict"] = verdict
    record["method"] = method
    state["steps"][step] = record
    _save_state(directory, state)
    if verdict["status"] == "ok" and step == "rigid":
        _snapshot(directory, "elastic")
    logger.info("Marketplace inherit: %s with %s -> %s %s (metrics %s)", step, method, verdict["status"],
                verdict.get("reason", ""), metrics)
    print(f"[market-inherit] {step} ({method}): {verdict['status']} {verdict.get('reason', '')}")
    if verdict["status"] == "ok":
        verdict["next"] = {"step": "elastic", "method": ELASTIC_DEFAULT} if step == "rigid" else {"step": "propagate"}
    return {"step": step, "method": method, "metrics": metrics, "verdict": verdict,
            "thresholds": VERDICT_THRESHOLDS, "state": public_state(directory)}


def continue_with(directory: str, step: str) -> dict:
    """After "ask": the user goes on with the result as it is (recorded)."""
    state = load_state(directory)
    record = state["steps"].get(step) or {}
    if (record.get("verdict") or {}).get("status") != "ask":
        raise MarketError("Nothing to confirm.")
    record["verdict"] = dict(record["verdict"], status="ask", accepted_by_user=True)
    _save_state(directory, state)
    if step == "rigid":
        _snapshot(directory, "elastic")
    return {"step": step, "verdict": record["verdict"], "state": public_state(directory)}


def _final_attempt(state: dict, step: str) -> Optional[dict]:
    """The attempt whose result is in the sandbox now (the last one run)."""
    record = state["steps"].get(step) or {}
    return record["attempts"][-1] if record.get("attempts") else None


def _step_passed(state: dict, step: str) -> bool:
    verdict = (state["steps"].get(step) or {}).get("verdict") or {}
    return verdict.get("status") == "ok" or bool(verdict.get("accepted_by_user"))


# ---------------------------------------------------------------------------
# Step 4: propagate the landmark sets onto R
# ---------------------------------------------------------------------------

def _field(path: str):
    """A displacement field as the transfer reads it: (X, Y, Z, 3) mm, x/y flipped
    (ANTs LPS -> Aurora's frame; TransferLandmarksView)."""
    import ants
    field = ants.image_read(path).numpy()
    field[..., 0] = -field[..., 0]
    field[..., 1] = -field[..., 1]
    return field


def _reference_surface(state: dict, with_shell: bool = True):
    """R's surface as the app builds it for snapping (gaussian 0.3, R's threshold, outer
    shell; TransferLandmarksView 'subject-to-reference' with autoSnapToMesh). The outer
    shell is only built when ``with_shell`` (no set snaps onto it otherwise)."""
    import nibabel as nib
    import numpy as np
    from scipy.ndimage import gaussian_filter
    from skimage import measure
    from .niftiVoxels import nifti_voxels

    sandbox = sandbox_path(state["directory"])
    reference = state["reference"]
    image = nib.load(os.path.join(_subject_dir(sandbox, reference), f"{reference}.nii.gz"))
    data = gaussian_filter(nifti_voxels(image, image.get_data_dtype()), sigma=0.3)
    voxel = float(state["reference_voxel"])
    level = float(np.clip(state["reference_threshold"], data.min(), data.max()))
    vertices, faces, _, _ = measure.marching_cubes(data, level=level, spacing=(voxel, voxel, voxel))
    shape = data.shape
    del data
    full = (vertices, faces)
    if not with_shell:
        return full, None, shape
    from .views import alpaca      # the app's shared ALPACA instance (outer shell)
    shell = alpaca.get_outer_mesh(vertices, faces[:, ::-1])
    return full, shell, shape


def _set_choice(set_options: Optional[dict], entry: dict, snap: Optional[bool]) -> tuple:
    """(snap, shell) for one landmark set. ``set_options`` is keyed by the Marketplace item
    uuid of the set (known before the sandbox exists, so the dialog can ask up front):
    {"snap": true | false | null (automatic), "shell": true | false}. A set with no entry
    follows ``snap`` (the request-wide choice) onto the outer shell."""
    opt = (set_options or {}).get(entry.get("item")) or {}
    choice = opt["snap"] if "snap" in opt else snap
    return (None if choice is None else bool(choice)), bool(opt.get("shell", True))


def propagate(directory: str, snap: Optional[bool] = None, set_options: Optional[dict] = None) -> dict:
    """Step 4: every landmark set of M onto R (inverse field, see module docstring), the
    metrics, the verdict; ``snap`` None = automatic (published set on M's surface);
    ``set_options`` overrides it per set, with the surface to snap onto (_set_choice)."""
    import nibabel as nib
    import numpy as np
    from . import views as _views

    state = load_state(directory)
    if not (_step_passed(state, "rigid") and _step_passed(state, "elastic")):
        raise MarketError("Run the rigid and elastic steps first.")
    sandbox = sandbox_path(directory)
    scan, reference = state["atlas_scan"], state["reference"]
    m_dir = _subject_dir(sandbox, scan)
    inv = glob.glob(os.path.join(glob.escape(m_dir), f"{glob.escape(scan)}*elastic_inv.nii.gz"))
    fwd = glob.glob(os.path.join(glob.escape(m_dir), f"{glob.escape(scan)}*elastic_fwd.nii.gz"))
    if len(inv) != 1 or len(fwd) != 1:
        raise MarketError("The elastic registration left no usable warps. Run it again.")
    edit_number = int(os.path.basename(inv[0]).split("_edit_")[1].split("_")[0])
    pre_elastic = sorted(glob.glob(os.path.join(glob.escape(m_dir), f"{glob.escape(scan)}_edit_{edit_number - 1}_*.nii.gz")))
    pre_elastic = [p for p in pre_elastic if not p.endswith((".nii.mask.gz", "_mask.nii.gz"))]
    if not pre_elastic:
        raise MarketError("The rigid result is missing. Run the steps again.")
    pre_stem = os.path.basename(pre_elastic[0])[:-len(".nii.gz")]
    m_meta = _read_json(os.path.join(m_dir, f"{scan}.json"))
    m_voxel = float(m_meta["voxel_size"])
    shape = tuple(int(n) for n in nib.load(pre_elastic[0]).shape[:3])
    voxel = float(state["reference_voxel"])
    transfer = _views.TransferLandmarksView()
    inv_field, fwd_field = _field(inv[0]), _field(fwd[0])

    def displace(points, field):
        return np.asarray([transfer.displace_coordinate_by_closest_field_vector(p, field, m_voxel, shape)
                           for p in points], dtype=np.float64)

    published = (state["steps"].get("prepare") or {}).get("metrics", {}).get("published_surface", {})

    def resolved_snap(entry):
        choice, shell = _set_choice(set_options, entry, snap)
        if choice is None:      # automatic: only a set published on M's surface, onto the shell
            mean = (published.get(entry["scheme"]) or {}).get("mean_vox")
            choice, shell = (mean is not None and mean < SNAP_SURFACE_VOXELS), True
        return choice, shell

    choices = {entry["scheme"]: resolved_snap(entry) for entry in state["sets"]}
    need_shell = any(do and shell for do, shell in choices.values())
    (verts, faces), shell_mesh, r_shape = _reference_surface(state, with_shell=need_shell)
    extent = np.asarray(r_shape, dtype=np.float64) * voxel
    results, positions_by_scheme = [], {}
    for entry in state["sets"]:
        sid = entry["scheme"]
        source_path = os.path.join(m_dir, landmarks_filename(pre_stem, sid))
        if not os.path.isfile(source_path):
            raise MarketError("The rigid step did not carry a landmark set. Run the steps again.")
        rows, x_s = _landmark_positions(source_path)
        x_r = displace(x_s, inv_field)
        # Inverse consistency: the forward field takes the point back to where it came from.
        residual = np.linalg.norm(displace(x_r, fwd_field) - x_s, axis=1)
        published_mean = (published.get(sid) or {}).get("mean_vox")
        do_snap, use_shell = choices[sid]
        on_surface = _views._compute_landmark_mesh_distances(x_r, verts, faces, voxel)[0]
        snap_distance = None
        if do_snap:
            # Outer shell (the app's default for snapping) or the full marching-cubes surface
            # (inner surfaces too), as the landmark editor's snap offers.
            snap_v, snap_f = shell_mesh if use_shell else (verts, faces)
            x_r, snap_distance = transfer.snap_landmarks_to_mesh(x_r, snap_v, snap_f, voxel)
            x_r = np.asarray(x_r, dtype=np.float64)
        final_surface = _views._compute_landmark_mesh_distances(x_r, verts, faces, voxel)[0]
        inside = bool(np.all((x_r >= 0) & (x_r <= extent)))
        positions_by_scheme[sid] = x_r
        out_rows = [dict(row, position=[float(c) for c in pos]) for row, pos in zip(rows, x_r)]
        atomic_write_json(os.path.join(_subject_dir(sandbox, reference), landmarks_filename(reference, sid)),
                          out_rows, indent=4)
        results.append({
            "scheme": sid, "name": entry["name"], "num_landmarks": len(out_rows), "inside": inside,
            "residual": _distance_stats(residual, voxel),
            "surface_before_snap": _distance_stats(on_surface, voxel),
            "surface": _distance_stats(final_surface, voxel),
            "published_surface_vox": published_mean,
            "snapped": do_snap,
            "snap_surface": ("outer shell" if use_shell else "full surface") if do_snap else None,
            "snap_distance": _distance_stats(snap_distance, voxel) if snap_distance is not None else None,
        })
    del inv_field, fwd_field

    th = VERDICT_THRESHOLDS
    problems = []
    for r in results:
        if not r["inside"]:
            problems.append(f"{r['name']}: landmarks outside the reference volume")
        limit = max(th["propagate_max_surface_voxels"], (r["published_surface_vox"] or 0) + th["propagate_surface_margin_voxels"])
        if r["surface_before_snap"].get("mean_vox", 0) > limit:
            problems.append(f"{r['name']}: mean distance to the reference surface "
                            f"{r['surface_before_snap']['mean_vox']:.2f} voxels > {limit:.2f}")
        if r["residual"].get("mean_vox", 0) > th["propagate_max_residual_voxels"]:
            problems.append(f"{r['name']}: warps not inverse consistent ({r['residual']['mean_vox']:.2f} voxels)")
    verdict = {"status": "ok"} if not problems else {"status": "ask", "reason": "; ".join(problems)}
    state = load_state(directory)
    state["steps"]["propagate"] = {"direction": "atlas onto reference (D1)", "snap_request": snap,
                                   "set_options": set_options or {}, "sets": results, "verdict": verdict}
    _save_state(directory, state)
    logger.info("Marketplace inherit: propagated %d set(s) -> %s %s; %s", len(results), verdict["status"],
                verdict.get("reason", ""), [(r["name"], round(r["surface"].get("mean_vox", 0), 3), r["snapped"])
                                            for r in results])
    return {"step": "propagate", "metrics": results, "verdict": verdict, "thresholds": VERDICT_THRESHOLDS,
            "state": public_state(directory)}


# ---------------------------------------------------------------------------
# Step 5: accept (the only write to the real project), step 6: discard
# ---------------------------------------------------------------------------

def accept(directory: str) -> dict:
    """Write the inherited sets onto the real R (new schemes, R's current edit) and record
    the provenance; then delete the sandbox."""
    import numpy as np
    from . import views as _views

    directory = os.path.expanduser(directory or "")
    state = load_state(directory)
    propagated = state["steps"].get("propagate")
    if not propagated:
        raise MarketError("Inherit the landmarks first.")
    ref = reference_facts(directory, state["atlas"]["item"])
    reference, stem = ref["name"], ref["stem"]
    if reference != state["reference"] or stem != state["reference_stem"]:
        raise MarketError("The reference changed since this started. Start again.")
    real_ref_dir = _subject_dir(directory, reference)
    if _sha256(os.path.join(real_ref_dir, f"{stem}.nii.gz")) != state["reference_sha256"]:
        raise MarketError("The reference's current edit changed since this started. Start again.")

    # Scheme of each set in the REAL project now (the plan of the start may be stale):
    # import rules, and never a scheme in use (a 'reuse' becomes a new scheme).
    sandbox = sandbox_path(directory)
    sets_now = []
    for entry in state["sets"]:
        manifest = marketClient._read_json(marketClient.library_root() / entry["item"] / "manifest.json")
        sets_now.append({"uuid": entry["item"], "title": manifest.get("title") or entry.get("title") or "",
                         "version": manifest.get("version", 1), "facts": manifest.get("facts") or {},
                         "status": "published"})
    plan = mpi.scheme_plan(directory, state["collection"]["uuid"] or "", sets_now)
    for entry in plan:
        if entry["action"] == "reuse":
            entry.update(action="create", scheme=None, name=free_scheme_name(directory, entry["name"]),
                         note="The scheme of this set is in use: added as its own scheme.")
    for entry in plan:
        if entry["scheme"] and landmarks_locked(ref["metadata"], entry["scheme"]):
            raise MarketError("The reference's landmarks in this scheme are fixed (Marketplace atlas).")

    by_item = {e["item"]: e for e in state["sets"]}
    results = {r["scheme"]: r for r in propagated["sets"]}
    rigid = state["steps"]["rigid"]
    elastic = state["steps"]["elastic"]
    record = {
        "format": 1,
        "inherited_at": _now(),
        "collection": state["collection"]["uuid"],
        "collection_title": state["collection"]["title"],
        "doi": state["collection"]["doi"],
        "atlas_item": state["atlas"]["item"],
        "atlas_title": state["atlas"]["title"],
        "atlas_version": state["atlas"]["version"],
        "atlas_sha256": state["atlas"]["sha256"],
        "licence": state["atlas"]["licence"],
        "licence_label": state["atlas"]["licence_label"],
        "uploader": state["atlas"]["uploader"],
        "published_at": state["atlas"]["published_at"],
        "reference_edit": stem,
        "atlas_scaling_factor": state["scaling_factor"],
        "rigid": {"method": rigid.get("method"), "metrics": (_final_attempt(state, "rigid") or {}).get("metrics"),
                  "attempts": [{"method": a["method"], "dice": a["metrics"].get("dice")} for a in rigid["attempts"]],
                  "confirmed_by_user": bool(rigid["verdict"].get("accepted_by_user"))},
        "elastic": {"method": elastic.get("method"),
                    "settings": (_final_attempt(state, "elastic") or {}).get("metrics", {}).get("settings"),
                    "metrics": {k: v for k, v in ((_final_attempt(state, "elastic") or {}).get("metrics") or {}).items()
                                if k != "settings"},
                    "attempts": [a["method"] for a in elastic["attempts"]],
                    "confirmed_by_user": bool(elastic["verdict"].get("accepted_by_user"))},
        "propagation": {"direction": propagated["direction"],
                        "confirmed_by_user": propagated["verdict"]["status"] != "ok"},
        "schemes": [],
    }

    written = []
    with subject_transaction(directory, reference, "market_inherit"):
        metadata, mesh_json_path, sub_path, vertices, faces = _views._load_upload_mesh_and_metadata(
            directory, reference, stem)
        voxel = _views._mesh_distance_unit(metadata, vertices)
        # One record per accepted run; ``record`` is filled in below and written with
        # every landmark bundle (the JSON write of _save_landmarks_bundle).
        history = [r for r in (metadata.get(INHERIT_KEY) or []) if isinstance(r, dict)]
        metadata[INHERIT_KEY] = history + [record]
        for entry in plan:
            source = by_item[entry["item"]]
            result = results[source["scheme"]]
            rows = json.loads(Path(_subject_dir(sandbox, reference), landmarks_filename(reference, source["scheme"]))
                              .read_text(encoding="utf-8"))
            positions = np.asarray([lm["position"] for lm in rows], dtype=np.float64)
            distances, mean_distance, std_distance, outliers, outliers_six = (
                _views._compute_landmark_mesh_distances(positions, vertices, faces, voxel))
            scheme_id = entry["scheme"]
            if entry["action"] == "create":
                # Schemes are project settings: created right before their files, so a failure
                # leaves at most an empty scheme (deletable in Aurora), as in the import.
                scheme_id = scheme_id or generate_scheme_id(custom_scheme_ids(directory))
                add_market_scheme(directory, scheme_id, entry["name"],
                                  {"collection": state["collection"]["uuid"], "item": entry["item"]})
            record["schemes"].append({
                "scheme": scheme_id, "name": entry["name"], "item": entry["item"], "title": entry["title"],
                "version": entry["version"], "num_landmarks": len(rows), "source_scheme": entry["source_scheme"],
                "snapped": result["snapped"], "snap_surface": result.get("snap_surface"),
                "surface_mean_vox": result["surface"].get("mean_vox"),
                "residual_mean_vox": result["residual"].get("mean_vox"),
            })
            _views._save_landmarks_bundle(directory, sub_path, stem, reference, metadata, mesh_json_path, rows,
                                          distances, mean_distance, std_distance, outliers, outliers_six,
                                          scheme_id=scheme_id)
            written.append({"scheme": scheme_id, "name": entry["name"], "num_landmarks": len(rows),
                            "mean_distance": mean_distance, "note": entry["note"]})
    logger.info("Marketplace inherit accepted: %s <- %s (collection %s), %d set(s) %s; rigid %s, elastic %s",
                reference, state["atlas"]["title"], state["collection"]["uuid"], len(written),
                [(w["scheme"], w["name"]) for w in written], record["rigid"]["method"], record["elastic"]["method"])
    remove_sandbox(directory, "accepted")
    return {"reference": reference, "edit": stem, "schemes": written}


def discard(directory: str) -> dict:
    directory = os.path.expanduser(directory or "")
    return {"discarded": remove_sandbox(directory, "discarded")}


# ---------------------------------------------------------------------------
# State for the dialog
# ---------------------------------------------------------------------------

def public_state(directory: str) -> dict:
    """What the dialog shows: steps, verdicts, sets, and where to read the two scans
    (sandbox directory, scan names, edits) and their landmark sets."""
    state = _read_json(_state_path(directory))
    if not state or not is_active(directory):
        return {"active": False}
    sandbox = sandbox_path(directory)
    scan, reference = state["atlas_scan"], state["reference"]
    m_dir, r_dir = _subject_dir(sandbox, scan), _subject_dir(sandbox, reference)
    sets = []
    for entry in state["sets"]:
        sid = entry["scheme"]
        m_file = os.path.join(m_dir, landmarks_filename(scan, sid))
        r_file = os.path.join(r_dir, landmarks_filename(reference, sid))
        sets.append({"scheme": sid, "name": entry["name"], "title": entry["title"], "item": entry["item"],
                     "num_landmarks": entry.get("num_landmarks"), "note": entry.get("note") or "",
                     "atlas": _positions_or_none(m_file), "reference": _positions_or_none(r_file)})
    # R's own landmark sets (every scheme it already has on its current edit), for context.
    own = []
    for path in sorted(glob.glob(os.path.join(glob.escape(r_dir), f"{glob.escape(reference)}_landmarks*.json"))):
        sid = os.path.basename(path)[len(reference) + len("_landmarks"):-len(".json")].lstrip("_") or MAIN_SCHEME_ID
        if sid in {s["scheme"] for s in sets}:
            continue
        own.append({"scheme": sid, "reference": _positions_or_none(path)})
    steps = {k: {kk: vv for kk, vv in v.items() if kk != "running"} for k, v in state["steps"].items()}
    # The dialog's meshes: the lossy preview volume when there is one (as the app's viewers).
    lossy = {name: os.path.isfile(os.path.join(_subject_dir(sandbox, name), f"{name}_lossy.nii.gz"))
             for name in (scan, reference)}
    return {"active": True, "sandbox": sandbox, "reference": reference, "reference_edit": state["reference_stem"],
            "lossy": lossy,
            "atlas_scan": scan, "atlas_title": state["atlas"]["title"], "collection": state["collection"],
            "scaling_factor": state["scaling_factor"], "steps": steps, "sets": sets, "reference_sets": own,
            "rigid_methods": list(RIGID_METHODS), "elastic_methods": list(ELASTIC_METHODS),
            "gpu": _gpu_available(), "thresholds": VERDICT_THRESHOLDS,
            # Automatic snapping limit, so the dialog can show what "auto" will do per set.
            "snap_surface_voxels": SNAP_SURFACE_VOXELS}


def _positions_or_none(path: str):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return [[float(c) for c in lm["position"]] for lm in data]
    except (OSError, ValueError, KeyError, TypeError):
        return None
