"""Aurora Marketplace: "Download and add to current project" (beta, 2026-12-09).

Adds a published atlas, with the landmark sets published on it, to the open project as an
ordinary scan that stays linked to its online item (marketLink.py).

Steps (the dialog drives them; each is one function here):

  1. ``import_plan``      what would be added: the atlas grid, what each extraction scaling
                          (1 to 4) gives (dimensions, voxel size), the scan name, which
                          landmark scheme each set lands in, and whether the project
                          already has a reference.
  2. ``start_place``      background job (marketClient status): downloads and verifies the
                          items that are not in the local library yet, then copies the
                          verified ``atlas.nii.gz`` into the project root as
                          ``<scan>.nii.gz`` and leaves a pending record in
                          ``extracted/.market_import_<scan>.json``.
  3. The dialog runs the normal extraction (``/extract-scans/``) on that one scan with the
     chosen scaling, so the scan is extracted exactly like any other NIfTI of the project.
  4. ``finish_import``    on the extracted scan: replaces the automatic threshold with the
                          published one, writes the landmark sets into their schemes,
                          records the Marketplace link, and applies the reference choice.

Threshold. The published threshold is in the grey levels of the published file. Extraction
may store other grey levels (int16 is shifted to uint16, float is stretched; views
``_prepare_scan_image_data``) and records how in ``intensity_value_mapping``
(``original = stored * mapping_scale + mapping_shift``). The stored threshold is the
published one sent through the inverse of that mapping; uint8 / uint16 atlases keep the
same number. Mean pooling (scaling 2 to 4) does not change the grey scale.

Landmarks. Positions are in mm in the frame Aurora meshes use: voxel index times voxel size
(skimage marching_cubes with ``spacing``), voxel 0 at 0 mm. Scaling 1 keeps that frame, so
the published positions are written unchanged. Scaling f mean-pools f x f x f blocks
(averagePooling.py, padding at the far edge only): pooled voxel j covers original voxels
f*j .. f*j+f-1, whose centre is at (f*j + (f-1)/2) * v, while the pooled scan places it at
f*j * v. Every position therefore moves by the same known amount, -(f-1)/2 * v on each
axis (``pooling_shift_mm``); nothing is fitted or snapped.

Schemes. A set never lands in a scheme the project already uses:
  * a set saved under ``main`` goes to the project's ``main`` only while no subject of the
    project has main landmarks; otherwise it gets a new scheme named after the set;
  * a set saved under a custom scheme keeps that scheme's id and name; if the id is taken
    it gets a new id, if the name is taken it gets ``name (2)``;
  * sets published before schemes travelled with them: the first is treated as ``main``,
    the others get a new scheme named after the set.
A scheme that already carries the same online item (the atlas was imported before) is
reused.

Every project write goes through the crash-safe helpers; the scan's own files are written
inside its subject transaction.
"""

from __future__ import annotations

import glob
import json
import logging
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import marketClient
from .atlas_paths import REFERENCE_ATLAS_SUBJECT, read_selected_reference, write_project_reference
from .averagePooling import VALID_SCALING_FACTORS, normalize_scaling_factor
from .coordinateFrames import list_extracted_scan_names
from .crashSafety import atomic_copy, atomic_write_json, subject_transaction
from .landmarkSchemes import (
    MAIN_SCHEME_ID,
    MAIN_SCHEME_NAME,
    MARKET_KEY,
    add_market_scheme,
    custom_scheme_ids,
    free_scheme_name,
    generate_scheme_id,
    is_custom_scheme_id,
    landmarks_suffix,
    list_schemes,
)
from .marketClient import MarketError
from .marketLink import MARKET_LINK_KEY, link_of

logger = logging.getLogger(__name__)

NIFTI_SUBTYPE = "NIfTI (.nii.gz)"
PENDING_PREFIX = ".market_import_"
SCAN_NAME_MAX = 60
# Name parts Aurora's own file naming uses; a scan must not contain them.
_RESERVED_NAME_PARTS = ("_edit_", "_lossy", "_landmark", "_mask", ".seg")
_RESERVED_NAMES = {"atlas", REFERENCE_ATLAS_SUBJECT.lower(), "extracted", "inherit_sandbox"}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def pooling_shift_mm(factor: int, voxel_size_mm: float) -> float:
    """How far (mm, each axis) a position moves when the volume it sits on is mean-pooled
    by ``factor``: -(f-1)/2 original voxels (module docstring). 0 for factor 1."""
    return (int(factor) - 1) / 2.0 * float(voxel_size_mm)


def stored_threshold(published_threshold, metadata: dict):
    """The published threshold in the extracted scan's stored grey levels (module docstring)."""
    value = float(published_threshold)
    mapping = metadata.get("intensity_value_mapping")
    mapping = mapping[0] if isinstance(mapping, list) and mapping else None
    if isinstance(mapping, dict):
        scale, shift = mapping.get("mapping_scale"), mapping.get("mapping_shift")
        if isinstance(scale, (int, float)) and isinstance(shift, (int, float)) and scale not in (0, 0.0):
            value = (value - float(shift)) / float(scale)
    return int(round(value)) if abs(value - round(value)) < 1e-6 else value


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _scan_name_from_title(title: str, fallback_uuid: str) -> str:
    """A project scan name from the collection title (letters, digits, '_' and '-')."""
    name = re.sub(r"[^A-Za-z0-9-]+", "_", title or "").strip("_-")[:SCAN_NAME_MAX].strip("_-")
    lowered = name.lower()
    if not name or lowered in _RESERVED_NAMES or any(part in f"_{lowered}_" for part in _RESERVED_NAME_PARTS):
        name = f"Marketplace_atlas_{fallback_uuid[:8]}"
    return name


def _name_taken(directory: str, name: str) -> bool:
    """True when the project already has a source or an extracted scan called ``name``."""
    root = Path(directory)
    if (root / "extracted" / name).exists():
        return True
    pattern = os.path.join(glob.escape(str(root)), name + ".*")
    return any(os.path.basename(p).split(".")[0] == name for p in glob.glob(pattern)) or (root / name).exists()


def _pending_path(directory: str, scan_name: str) -> Path:
    return Path(directory) / "extracted" / f"{PENDING_PREFIX}{scan_name}.json"


def _read_json(path) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _subject_json(directory: str, name: str) -> Path:
    return Path(directory) / "extracted" / name / f"{name}.json"


def _linked_subject(directory: str, atlas_item: str) -> Optional[str]:
    """The project scan that already is this Marketplace atlas, if any."""
    for name in list_extracted_scan_names(directory):
        link = link_of(_read_json(_subject_json(directory, name)))
        if link and link.get("atlas_item") == atlas_item:
            return name
    return None


def _main_scheme_in_use(directory: str) -> bool:
    """True when any subject (or the atlas folder) has landmarks in the main scheme."""
    root = glob.escape(os.path.join(directory, "extracted"))
    suffix = landmarks_suffix(MAIN_SCHEME_ID)
    if glob.glob(os.path.join(root, "*", "*" + suffix)):
        return True
    return bool(glob.glob(os.path.join(glob.escape(os.path.join(directory, "atlas")), "*" + suffix)))


# ---------------------------------------------------------------------------
# What the collection offers
# ---------------------------------------------------------------------------

def _collection_items(collection: dict) -> tuple:
    """(atlas item, [landmark items on it]) of a lab collection payload (published only).

    Landmark sets are ordered main scheme first, then by publication time and title, so
    the scheme plan is the same every time it is computed.
    """
    items = [i for i in (collection.get("items") or []) if isinstance(i, dict) and i.get("status") == "published"]
    atlas = next((i for i in items if i.get("kind") == "atlas"), None)
    if atlas is None or not marketClient._UUID_RE.match(str(atlas.get("uuid") or "")):
        raise MarketError("This Marketplace entry has no published atlas.")
    sets = [i for i in items if i.get("kind") == "landmarks" and i.get("parent") == atlas["uuid"]
            and marketClient._UUID_RE.match(str(i.get("uuid") or ""))]

    def order(item):
        scheme = (item.get("facts") or {}).get("scheme") or {}
        return (0 if scheme.get("id") == MAIN_SCHEME_ID else 1, str(item.get("published_at") or ""),
                str(item.get("title") or ""), item["uuid"])
    return atlas, sorted(sets, key=order)


def _source_scheme(item: dict) -> Optional[dict]:
    """{'id', 'name'} the set had in the uploader's project, or None (older uploads)."""
    scheme = (item.get("facts") or {}).get("scheme")
    if not isinstance(scheme, dict):
        return None
    sid = scheme.get("id")
    if sid != MAIN_SCHEME_ID and not is_custom_scheme_id(sid):
        return None
    name = scheme.get("name")
    return {"id": sid, "name": name.strip() if isinstance(name, str) and name.strip() else sid}


def scheme_plan(directory: str, collection_uuid: str, landmark_items: List[dict]) -> List[dict]:
    """Which project scheme each landmark set lands in (module docstring, "Schemes").

    Pure planning: nothing is written. Each entry:
    {item, title, num_landmarks, has_definitions, source_scheme, scheme (None = a new id is
    drawn when the set is written), name, action: 'main' | 'reuse' | 'create', note}.
    """
    existing = {s["id"]: s for s in list_schemes(directory) if s["id"] != MAIN_SCHEME_ID}
    by_item = {s[MARKET_KEY]["item"]: s for s in existing.values() if s.get(MARKET_KEY)}
    main_free = not _main_scheme_in_use(directory)
    taken_ids = set(existing)
    taken_names = {s["name"].casefold() for s in existing.values()}
    plan = []
    for index, item in enumerate(landmark_items):
        facts = item.get("facts") or {}
        source = _source_scheme(item)
        entry = {
            "item": item["uuid"], "title": item.get("title") or "", "version": item.get("version", 1),
            "num_landmarks": facts.get("num_landmarks"), "has_definitions": bool(item.get("has_definitions")
                                                                               or facts.get("has_definitions")),
            "source_scheme": source, "note": "",
        }
        wants_main = (source["id"] == MAIN_SCHEME_ID) if source else index == 0
        if item["uuid"] in by_item:
            record = by_item[item["uuid"]]
            entry.update(scheme=record["id"], name=record["name"], action="reuse")
        elif wants_main and main_free:
            main_free = False
            entry.update(scheme=MAIN_SCHEME_ID, name=MAIN_SCHEME_NAME, action="main")
        else:
            wanted_id = source["id"] if source and source["id"] != MAIN_SCHEME_ID else None
            wanted_name = source["name"] if source and source["id"] != MAIN_SCHEME_ID else (item.get("title") or "")
            scheme_id = wanted_id if wanted_id and wanted_id not in taken_ids else None
            name = free_scheme_name(directory, wanted_name)
            n = 1
            base = name
            while name.casefold() in taken_names:      # two sets of this import with one name
                n += 1
                name = f"{base} ({n})"
            if scheme_id:
                taken_ids.add(scheme_id)
            taken_names.add(name.casefold())
            if wants_main:
                entry["note"] = "The project's main scheme is in use: added as its own scheme."
            elif wanted_id and not scheme_id:
                entry["note"] = "Scheme code already used in this project: a new code is given."
            entry.update(scheme=scheme_id, name=name, action="create")
        plan.append(entry)
    return plan


def _scaling_options(atlas_facts: dict) -> List[dict]:
    """What each extraction scaling gives: dimensions, voxel size and size in memory."""
    shape = [int(v) for v in (atlas_facts.get("shape") or [])][:3]
    voxel = [float(v) for v in (atlas_facts.get("voxel_size") or [])][:3]
    if len(shape) != 3 or len(voxel) != 3:
        raise MarketError("The atlas does not state its dimensions.")
    # Extraction stores 8-bit data as uint8 and everything else as uint16.
    itemsize = 1 if str(atlas_facts.get("dtype") or "") in ("uint8", "int8") else 2
    options = []
    for factor in VALID_SCALING_FACTORS:
        dims = [int(math.ceil(s / factor)) for s in shape]
        options.append({
            "factor": factor,
            "shape": dims,
            "voxel_size": [v * factor for v in voxel],
            "bytes": dims[0] * dims[1] * dims[2] * itemsize,
            "landmark_shift_mm": pooling_shift_mm(factor, min(voxel)),
        })
    return options


def _reference_state(directory: str) -> dict:
    reference = read_selected_reference(directory)
    exists = bool(reference) and _subject_json(directory, reference).is_file()
    return {"name": reference if exists else "", "is_reference_atlas": exists and reference == REFERENCE_ATLAS_SUBJECT}


def _free_scan_name(directory: str, wanted: str) -> str:
    name, n = wanted, 1
    while _name_taken(directory, name):
        n += 1
        name = f"{wanted}_{n}"
    return name


def _fetch_collection(token: str, lab_origin: str, collection_uuid: str) -> dict:
    """The lab's detail payload of one collection ({'collection': {...}} on the wire)."""
    if not marketClient._UUID_RE.match(collection_uuid or ""):
        raise MarketError("Unknown Marketplace entry.")
    data = marketClient.lab_get(token, lab_origin, f"collections/{collection_uuid}")
    collection = data.get("collection") if isinstance(data, dict) else None
    if not isinstance(collection, dict) or collection.get("uuid") != collection_uuid:
        raise MarketError("The lab site did not return this Marketplace entry.")
    return collection


def import_plan(token: str, lab_origin: str, directory: str, collection_uuid: str) -> dict:
    """Step 1: everything the dialog shows before anything is downloaded or written."""
    directory = os.path.expanduser(directory or "")
    if not directory or not os.path.isdir(directory):
        raise MarketError("Open a project first.")
    collection = _fetch_collection(token, lab_origin, collection_uuid)
    atlas, sets = _collection_items(collection)
    facts = atlas.get("facts") or {}
    already = _linked_subject(directory, atlas["uuid"])
    pending = next((p for p in _pending_records(directory) if p.get("atlas_item") == atlas["uuid"]), None)
    if pending:
        scan_name = pending["scan_name"]            # an import that was placed but not finished
    else:
        scan_name = _free_scan_name(directory, _scan_name_from_title(collection.get("title") or "", atlas["uuid"]))
    library = {entry["item"] for entry in marketClient.library()}
    wanted = [atlas["uuid"]] + [s["uuid"] for s in sets]
    return {
        "collection": collection_uuid,
        "title": collection.get("title") or "",
        "scan_name": scan_name,
        "already_in_project": already,
        "resume": bool(pending),
        "atlas": {"item": atlas["uuid"], "title": atlas.get("title") or "", "shape": facts.get("shape"),
                  "voxel_size": facts.get("voxel_size"), "space_unit": facts.get("space_unit"),
                  "dtype": facts.get("dtype"), "threshold": facts.get("threshold")},
        "scaling": _scaling_options(facts),
        # Already in the project: nothing would be added (start_place refuses), so no
        # scheme rows that read as if new schemes were about to be created.
        "schemes": [] if already else scheme_plan(directory, collection_uuid, sets),
        "reference": _reference_state(directory),
        "to_download": [u for u in wanted if u not in library],
    }


# ---------------------------------------------------------------------------
# Step 2: download what is missing and place the atlas in the project root
# ---------------------------------------------------------------------------

def _pending_records(directory: str) -> List[dict]:
    folder = Path(directory) / "extracted"
    out = []
    if folder.is_dir():
        for path in sorted(folder.glob(f"{PENDING_PREFIX}*.json")):
            record = _read_json(path)
            if record.get("scan_name") and record.get("atlas_item"):
                out.append(record)
    return out


def start_place(token: str, lab_origin: str, directory: str, collection_uuid: str):
    """Step 2 (background job, kind 'import'; progress in marketClient.status_payload)."""
    plan = import_plan(token, lab_origin, directory, collection_uuid)
    if plan["already_in_project"]:
        raise MarketError(f"This atlas is already in the project as {plan['already_in_project']}.")
    collection = _fetch_collection(token, lab_origin, collection_uuid)
    marketClient._start_job("import", _place_job, token, marketClient._origin(lab_origin),
                            os.path.expanduser(directory), collection, plan)


def _place_job(token, origin, directory, collection, plan):
    atlas_uuid = plan["atlas"]["item"]
    wanted = [atlas_uuid] + [s["item"] for s in plan["schemes"]]
    for k, item_uuid in enumerate(wanted, start=1):
        marketClient._check_cancel()
        if not (marketClient.library_root() / item_uuid / "manifest.json").is_file():
            marketClient._set_state(phase=f"Downloading item {k} of {len(wanted)}")
            marketClient._download_job(token, origin, item_uuid)     # verified, or raises
    marketClient._set_state(phase="Adding the atlas to the project", bytes_done=0, bytes_total=0)

    source = marketClient.library_root() / atlas_uuid / "atlas.nii.gz"
    manifest = marketClient._read_json(marketClient.library_root() / atlas_uuid / "manifest.json")
    if not source.is_file() or manifest.get("item") != atlas_uuid:
        raise MarketError("The atlas is not in your Marketplace library.")
    scan_name = plan["scan_name"]
    target = Path(directory) / f"{scan_name}.nii.gz"
    pending_path = _pending_path(directory, scan_name)
    if not plan["resume"]:
        if _name_taken(directory, scan_name):
            raise MarketError("A scan with this name was just added to the project. Try again.")
        os.makedirs(pending_path.parent, exist_ok=True)
        # The pending record goes first: a file in the project root is only ever removed
        # again (discard_import) when this record says the import placed it.
        atomic_write_json(str(pending_path), {
            "format": 1,
            "scan_name": scan_name,
            "placed_file": target.name,
            "placed_at": _now(),
            "lab_origin": origin,
            "collection": collection.get("uuid"),
            "collection_title": collection.get("title") or "",
            "doi": collection.get("doi") or "",
            "atlas_item": atlas_uuid,
            "landmark_items": [s["item"] for s in plan["schemes"]],
        })
        atomic_copy(str(source), str(target))
    elif not target.is_file():
        atomic_copy(str(source), str(target))
    logger.info("Marketplace import: placed %s in %s", target.name, directory)
    return {"scan_name": scan_name,
            "scan": {"name": scan_name, "type": "ct_image", "subtype": NIFTI_SUBTYPE}}


def discard_import(directory: str, scan_name: str) -> dict:
    """Undo step 2 for an import that was not finished: remove the placed file and the
    pending record. Refused once the scan is extracted (delete it in Aurora instead)."""
    directory = os.path.expanduser(directory or "")
    pending_path = _pending_path(directory, scan_name or "")
    record = _read_json(pending_path)
    if not record or record.get("scan_name") != scan_name:
        return {"discarded": False}
    if _subject_json(directory, scan_name).is_file():
        raise MarketError("This atlas is already extracted in the project.")
    placed = Path(directory) / str(record.get("placed_file") or "")
    if placed.name == f"{scan_name}.nii.gz" and placed.is_file() and not placed.is_symlink():
        os.remove(placed)
    os.remove(pending_path)
    return {"discarded": True}


# ---------------------------------------------------------------------------
# Step 4: threshold, landmark sets, link, reference
# ---------------------------------------------------------------------------

def _load_landmarks(item_uuid: str) -> List[dict]:
    path = marketClient.library_root() / item_uuid / "landmarks.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise MarketError("A landmark set is missing from your Marketplace library.") from None
    if not isinstance(data, list) or not data or not all(
            isinstance(lm, dict) and isinstance(lm.get("position"), list) and len(lm["position"]) == 3 for lm in data):
        raise MarketError("A landmark set in your Marketplace library is not valid.")
    return data


def finish_import(directory: str, scan_name: str, reference_mode: str = "keep") -> dict:
    """Step 4, on the scan the dialog just extracted. ``reference_mode``: 'set' makes the
    atlas the project's reference, 'keep' leaves the reference as it is."""
    import numpy as np
    from . import views as _views          # mesh + landmark writers shared with landmark upload

    directory = os.path.expanduser(directory or "")
    pending_path = _pending_path(directory, scan_name or "")
    pending = _read_json(pending_path)
    if not pending or pending.get("scan_name") != scan_name:
        raise MarketError("This import was not started here. Start it again from the Marketplace.")
    if reference_mode not in ("set", "keep"):
        raise MarketError("Unknown reference choice.")
    json_path = _subject_json(directory, scan_name)
    metadata = _read_json(json_path)
    if not metadata or "voxel_size" not in metadata or "threshold" not in metadata:
        raise MarketError("The atlas was not extracted. Extract it and try again.")

    library = marketClient.library_root()
    atlas_uuid = pending["atlas_item"]
    atlas_manifest = marketClient._read_json(library / atlas_uuid / "manifest.json")
    if atlas_manifest.get("item") != atlas_uuid:
        raise MarketError("The atlas is not in your Marketplace library.")
    atlas_facts = atlas_manifest.get("facts") or {}
    factor = normalize_scaling_factor(metadata.get("scaling_factor", 1))
    # Voxel size of the published grid in the scan's own units: the extracted voxel size
    # divided by the scaling extraction applied (averagePooling.apply_extract_scaling).
    source_voxel = float(metadata["voxel_size"]) / factor
    shift = pooling_shift_mm(factor, source_voxel)

    # Landmark sets as the lab published them (manifest facts carry the uploader's scheme).
    sets = []
    for item_uuid in pending.get("landmark_items") or []:
        manifest = marketClient._read_json(library / item_uuid / "manifest.json")
        if manifest.get("item") != item_uuid or manifest.get("kind") != "landmarks":
            raise MarketError("A landmark set is missing from your Marketplace library.")
        sets.append({"uuid": item_uuid, "title": manifest.get("title") or "", "version": manifest.get("version", 1),
                     "facts": manifest.get("facts") or {}, "status": "published",
                     "files": manifest.get("files") or {}})
    plan = scheme_plan(directory, pending.get("collection") or "", sets)

    published_threshold = atlas_facts.get("threshold")
    if not isinstance(published_threshold, (int, float)):
        raise MarketError("The atlas was published without a threshold.")
    threshold = stored_threshold(published_threshold, metadata)

    link = {
        "format": 1,
        "lab_origin": pending.get("lab_origin") or "",
        "collection": pending.get("collection") or atlas_manifest.get("collection"),
        "collection_title": pending.get("collection_title") or "",
        "atlas_item": atlas_uuid,
        "atlas_title": atlas_manifest.get("title") or "",
        "atlas_version": atlas_manifest.get("version", 1),
        "atlas_sha256": ((atlas_manifest.get("files") or {}).get("atlas.nii.gz") or {}).get("sha256"),
        "licence": atlas_manifest.get("licence"),
        "licence_label": atlas_manifest.get("licence_label"),
        "doi": pending.get("doi") or "",
        "uploader": atlas_manifest.get("uploader") or {},
        "published_at": atlas_manifest.get("published_at"),
        "imported_at": _now(),
        "scaling_factor": factor,
        "landmark_shift_mm": shift,
        "threshold": {"marketplace": float(published_threshold), "stored": threshold, "locked": True},
        "schemes": [],
    }

    with subject_transaction(directory, scan_name, "market_import"):
        # The published threshold first: the mesh the landmark distances are measured on
        # is built at the scan's stored threshold.
        metadata["threshold"] = threshold
        metadata[MARKET_LINK_KEY] = link
        atomic_write_json(str(json_path), metadata, indent=4)

        written = []
        if plan:
            metadata, mesh_json_path, sub_path, vertices, faces = _views._load_upload_mesh_and_metadata(
                directory, scan_name, scan_name)
            voxel_size = _views._mesh_distance_unit(metadata, vertices)
            for entry in plan:
                landmarks = _load_landmarks(entry["item"])
                if shift:
                    landmarks = [dict(lm, position=[float(c) - shift for c in lm["position"]]) for lm in landmarks]
                positions = np.asarray([lm["position"] for lm in landmarks], dtype=np.float64)
                distances, mean_distance, std_distance, outliers, outliers_six = (
                    _views._compute_landmark_mesh_distances(positions, vertices, faces, voxel_size))
                scheme_id = entry["scheme"]
                if entry["action"] == "create":
                    # Schemes are project settings: created right before their files, so a
                    # failure leaves at most an empty scheme (deletable in Aurora).
                    scheme_id = scheme_id or generate_scheme_id(custom_scheme_ids(directory))
                    add_market_scheme(directory, scheme_id, entry["name"],
                                      {"collection": link["collection"], "item": entry["item"]})
                link["schemes"].append({
                    "scheme": scheme_id, "name": entry["name"], "item": entry["item"], "title": entry["title"],
                    "version": entry["version"], "num_landmarks": len(landmarks),
                    "has_definitions": entry["has_definitions"], "source_scheme": entry["source_scheme"],
                    "locked": True,
                })
                metadata[MARKET_LINK_KEY] = link
                _views._save_landmarks_bundle(
                    directory, sub_path, scan_name, scan_name, metadata, mesh_json_path, landmarks,
                    distances, mean_distance, std_distance, outliers, outliers_six, scheme_id=scheme_id)
                written.append({"scheme": scheme_id, "name": entry["name"], "num_landmarks": len(landmarks),
                                "mean_distance": mean_distance, "note": entry["note"]})

    previous_reference = read_selected_reference(directory)
    if reference_mode == "set":
        write_project_reference(directory, scan_name)
    try:
        os.remove(pending_path)
    except OSError:
        pass
    logger.info("Marketplace import finished: %s (collection %s, scaling %s, threshold %s -> %s, %d landmark sets, "
                "landmark shift %.6f mm, reference %s)", scan_name, link["collection"], factor, published_threshold,
                threshold, len(written), shift, reference_mode)
    return {"scan_name": scan_name, "threshold": threshold, "schemes": written,
            "reference": scan_name if reference_mode == "set" else previous_reference,
            "previous_reference": previous_reference}
