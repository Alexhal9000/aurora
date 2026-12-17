"""Landmark schemes: several independent landmark sets per project (beta, 2026-12-01).

A *landmark scheme* is one named set of landmarks (e.g. "Cranial vault", "Mandible")
that every subject of a project may carry. Until now a project had exactly one set;
that set is now the built-in scheme ``main``. Every landmark operation (place/save,
upload + auto-fit, transfer, smart landmarking, export, delete, heatmaps, linked
children, marketplace upload) works on ONE scheme at a time: the active one.

Storage (extracted/project_settings.json)
-----------------------------------------
    "landmark_schemes": [
        {"id": "k3x9qa", "name": "Cranial vault", "created_at": "2026-12-01T21:07:32+00:00"},
        ...
    ],
    "active_landmark_scheme": "k3x9qa"        # or "main"

``main`` is implicit: it is never stored in ``landmark_schemes``, always exists, and
can be neither renamed nor deleted. A project without these keys behaves exactly as
before (only ``main``), so no migration is needed.

File names (the ONLY place they are spelled; use these helpers, never literals)
------------------------------------------------------------------------------
    scheme   landmarks file                       distances file
    main     <base>_landmarks.json                <base>_landmark_distances.json
    k3x9qa   <base>_landmarks_k3x9qa.json         <base>_landmark_distances_k3x9qa.json

``<base>`` is the edit stem (``<scan>_edit_3_crop``), the raw scan name, or
``atlas`` / ``atlas_edit_N_...`` in the atlas folder, exactly as before.

Why the id goes AFTER the word "landmarks" (and not before it):
  * every legacy main-scheme reader matches the suffix ``_landmarks.json`` /
    ``_landmark_distances.json`` (``glob('<scan>*_landmarks.json')``,
    ``name.endswith('_landmarks.json')``). A custom file ends in ``_<id>.json``, so
    those globs can never pick it up by accident, and the main scheme stays
    byte-for-byte compatible with projects written by older Aurora versions;
  * a custom-scheme glob (``*_landmarks_k3x9qa.json``) can only match that scheme;
  * edit globs keyed on the edit stem (``<scan>_*_<edit>_*``) still catch every
    scheme's file, so deleting an edit removes all of its landmark sets.

Scheme ids are 6 lowercase alphanumeric characters starting with a letter (so an id
can never be read as an edit number by the ``_edit_(\\d+)_`` parsers), drawn with
``secrets`` and unique within the project. They are validated strictly before they
ever reach a path: an unknown or malformed id is rejected, never "cleaned up".

Which scheme a request uses (resolve_request_scheme)
---------------------------------------------------
  1. ``landmark_scheme`` in the request body / query string (the UI sends its active
     scheme with landmark calls), else
  2. ``active_landmark_scheme`` from project_settings.json, else
  3. ``main``.
Schemes are a beta feature: for a non-beta engine session the answer is always
``main`` (unchanged behaviour), whatever the project settings say.

Edit propagation (crop, rotate, mask, denoise, align, ...) is NOT scheme-scoped: a new
edit must carry every scheme's landmarks forward, otherwise a custom scheme would lose
its points on the next edit. Those call sites loop over ``all_scheme_ids(directory)``
(or use ``copy_landmark_files_all_schemes`` for plain copies).
"""

from __future__ import annotations

import glob
import os
import re
import secrets
import string
from datetime import datetime, timezone

from .coordinateFrames import load_project_settings, save_project_settings
from .crashSafety import atomic_copy, subject_transaction, tracked_remove

MAIN_SCHEME_ID = "main"
MAIN_SCHEME_NAME = "main"
SCHEMES_KEY = "landmark_schemes"
ACTIVE_SCHEME_KEY = "active_landmark_scheme"
REQUEST_PARAM = "landmark_scheme"

SCHEME_ID_LENGTH = 6
SCHEME_NAME_MAX_LENGTH = 60
_CUSTOM_ID_RE = re.compile(r"^[a-z][a-z0-9]{5}$")
_ID_FIRST = string.ascii_lowercase
_ID_REST = string.ascii_lowercase + string.digits

_LANDMARKS_WORD = "_landmarks"
_DISTANCES_WORD = "_landmark_distances"


class LandmarkSchemeError(ValueError):
    """Bad scheme request (unknown id, invalid name, main cannot be changed, ...)."""


# --------------------------------------------------------------------------------------
# Ids and file names (pure functions: no disk access)
# --------------------------------------------------------------------------------------

def is_custom_scheme_id(value) -> bool:
    """True for a syntactically valid custom id (does not check it exists in a project)."""
    return isinstance(value, str) and bool(_CUSTOM_ID_RE.match(value))


def is_valid_scheme_id(value) -> bool:
    """Syntax check for ``main`` or a custom id."""
    return value == MAIN_SCHEME_ID or is_custom_scheme_id(value)


def _checked(scheme_id) -> str:
    """Return the id when it is safe to put in a file name, else raise.

    Every file-name helper goes through this, so no unvalidated text can ever end up in
    a path even when a caller forgot to resolve the scheme first. ``None`` / ``""``
    mean main (callers that predate schemes).
    """
    if scheme_id in (None, ""):
        return MAIN_SCHEME_ID
    if not is_valid_scheme_id(scheme_id):
        raise LandmarkSchemeError(f"Invalid landmark scheme id: {scheme_id!r}")
    return scheme_id


def landmarks_suffix(scheme_id=MAIN_SCHEME_ID) -> str:
    """``_landmarks.json`` for main, ``_landmarks_<id>.json`` for a custom scheme."""
    sid = _checked(scheme_id)
    return f"{_LANDMARKS_WORD}.json" if sid == MAIN_SCHEME_ID else f"{_LANDMARKS_WORD}_{sid}.json"


def distances_suffix(scheme_id=MAIN_SCHEME_ID) -> str:
    """``_landmark_distances.json`` for main, ``_landmark_distances_<id>.json`` otherwise."""
    sid = _checked(scheme_id)
    return f"{_DISTANCES_WORD}.json" if sid == MAIN_SCHEME_ID else f"{_DISTANCES_WORD}_{sid}.json"


def landmarks_filename(base, scheme_id=MAIN_SCHEME_ID) -> str:
    """File name (no folder) of the landmarks of edit/scan stem ``base`` in a scheme."""
    return f"{base}{landmarks_suffix(scheme_id)}"


def distances_filename(base, scheme_id=MAIN_SCHEME_ID) -> str:
    """File name (no folder) of the landmark distances of ``base`` in a scheme."""
    return f"{base}{distances_suffix(scheme_id)}"


def landmarks_glob(prefix_pattern, scheme_id=MAIN_SCHEME_ID) -> str:
    """Glob pattern ``<prefix_pattern><landmarks suffix>`` (prefix may hold ``*``)."""
    return f"{prefix_pattern}{landmarks_suffix(scheme_id)}"


def distances_glob(prefix_pattern, scheme_id=MAIN_SCHEME_ID) -> str:
    """Glob pattern ``<prefix_pattern><distances suffix>``."""
    return f"{prefix_pattern}{distances_suffix(scheme_id)}"


def landmarks_to_distances_name(landmarks_name, scheme_id=MAIN_SCHEME_ID) -> str:
    """Map a landmarks path/name to its distances sibling (replaces the suffix only)."""
    lm, dist = landmarks_suffix(scheme_id), distances_suffix(scheme_id)
    if not landmarks_name.endswith(lm):
        raise LandmarkSchemeError(f"{landmarks_name!r} is not a {scheme_id!r} landmarks file")
    return landmarks_name[: -len(lm)] + dist


def strip_landmarks_suffix(name, scheme_id=MAIN_SCHEME_ID):
    """Base stem of a landmarks file name of this scheme, or None when it is not one."""
    suffix = landmarks_suffix(scheme_id)
    return name[: -len(suffix)] if name.endswith(suffix) else None


def is_scheme_landmark_file(name, scheme_id=MAIN_SCHEME_ID) -> bool:
    """True when ``name`` is a landmarks or distances file of exactly this scheme."""
    return name.endswith(landmarks_suffix(scheme_id)) or name.endswith(distances_suffix(scheme_id))


def landmarks_metadata_key(scheme_id=MAIN_SCHEME_ID) -> str:
    """Key of the per-scan landmark summary in ``<scan>.json``.

    ``landmarks`` for main (unchanged); ``landmarks_<id>`` for a custom scheme, so a
    custom scheme's counts/outliers never overwrite the main summary.
    """
    sid = _checked(scheme_id)
    return "landmarks" if sid == MAIN_SCHEME_ID else f"landmarks_{sid}"


# --------------------------------------------------------------------------------------
# Project settings
# --------------------------------------------------------------------------------------

def _stored_schemes(settings) -> list:
    """Valid custom scheme records from a settings dict (malformed entries skipped)."""
    raw = settings.get(SCHEMES_KEY) if isinstance(settings, dict) else None
    out, seen = [], set()
    for entry in raw if isinstance(raw, list) else []:
        if not isinstance(entry, dict):
            continue
        sid = entry.get("id")
        if not is_custom_scheme_id(sid) or sid in seen:
            continue
        seen.add(sid)
        name = entry.get("name")
        record = {
            "id": sid,
            "name": name.strip() if isinstance(name, str) and name.strip() else sid,
            "created_at": entry.get("created_at") or "",
        }
        # Scheme that came with a Marketplace atlas (marketProjectImport.py): the link to
        # the online item is kept on the record, so it survives every settings rewrite.
        market = _clean_market_link(entry.get(MARKET_KEY))
        if market:
            record[MARKET_KEY] = market
        out.append(record)
    return out


MARKET_KEY = "market"
_MARKET_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


def _clean_market_link(value):
    """{'collection', 'item'} (Marketplace uuids) of a scheme record, or None."""
    if not isinstance(value, dict):
        return None
    collection, item = value.get("collection"), value.get("item")
    if not (isinstance(collection, str) and _MARKET_UUID_RE.match(collection)
            and isinstance(item, str) and _MARKET_UUID_RE.match(item)):
        return None
    return {"collection": collection, "item": item}


def custom_scheme_ids(directory) -> list:
    """Ids of the project's custom schemes, in creation order."""
    if not directory:
        return []
    return [s["id"] for s in _stored_schemes(load_project_settings(directory))]


def all_scheme_ids(directory) -> list:
    """``['main', <custom ids>...]``: every scheme whose files an edit must carry forward."""
    return [MAIN_SCHEME_ID] + custom_scheme_ids(directory)


def list_schemes(directory) -> list:
    """Scheme records for the UI: main first, then custom schemes in creation order."""
    main = {"id": MAIN_SCHEME_ID, "name": MAIN_SCHEME_NAME, "created_at": "", "builtin": True}
    customs = _stored_schemes(load_project_settings(directory)) if directory else []
    return [main] + [{**s, "builtin": False} for s in customs]


def scheme_exists(directory, scheme_id) -> bool:
    return scheme_id == MAIN_SCHEME_ID or (
        is_custom_scheme_id(scheme_id) and scheme_id in custom_scheme_ids(directory)
    )


def scheme_name(directory, scheme_id) -> str:
    """Display name of a scheme (``main`` for main, the id when the record is missing)."""
    sid = _checked(scheme_id)
    if sid == MAIN_SCHEME_ID:
        return MAIN_SCHEME_NAME
    for s in _stored_schemes(load_project_settings(directory)):
        if s["id"] == sid:
            return s["name"]
    return sid


def get_active_scheme_id(directory) -> str:
    """Persisted active scheme of the project; ``main`` when unset or stale."""
    if not directory:
        return MAIN_SCHEME_ID
    settings = load_project_settings(directory)
    active = settings.get(ACTIVE_SCHEME_KEY)
    if active == MAIN_SCHEME_ID or not is_custom_scheme_id(active):
        return MAIN_SCHEME_ID
    # A scheme deleted by another client: fall back to main instead of failing.
    return active if active in {s["id"] for s in _stored_schemes(settings)} else MAIN_SCHEME_ID


def normalize_scheme_id(directory, value) -> str:
    """Validate a client-supplied scheme id against the project (strict).

    Empty → the project's active scheme. Anything else must be ``main`` or a custom id
    that exists in the project; otherwise LandmarkSchemeError.
    """
    if value in (None, ""):
        return get_active_scheme_id(directory)
    if not isinstance(value, str):
        raise LandmarkSchemeError("landmark_scheme must be a string")
    value = value.strip()
    if value == MAIN_SCHEME_ID:
        return MAIN_SCHEME_ID
    if not is_custom_scheme_id(value) or value not in custom_scheme_ids(directory):
        raise LandmarkSchemeError(f"Unknown landmark scheme: {value!r}")
    return value


def _session_allows_schemes(request) -> bool:
    """Schemes are beta: non-beta engine sessions always work on main.

    Requests built inside the engine (no ``aurora_session`` attribute at all) are
    trusted to carry an explicit scheme.
    """
    if request is None:
        return True
    try:
        session = getattr(request, "aurora_session")
    except AttributeError:
        return True
    from .engineAuth import is_beta_session
    return is_beta_session(session)


def resolve_request_scheme(request, directory=None) -> str:
    """The scheme a landmark request works on (see module docstring).

    Raises LandmarkSchemeError for an unknown/malformed explicit id; views turn that
    into HTTP 400 so nothing is written to a wrong set.
    """
    if not _session_allows_schemes(request):
        return MAIN_SCHEME_ID
    value = None
    data = getattr(request, "data", None)
    if isinstance(data, dict) or hasattr(data, "get"):
        try:
            value = data.get(REQUEST_PARAM)
        except Exception:
            value = None
    if value in (None, ""):
        params = getattr(request, "query_params", None)
        if params is not None:
            value = params.get(REQUEST_PARAM)
    if directory is None and data is not None and hasattr(data, "get"):
        directory = data.get("directory")
    return normalize_scheme_id(directory, value)


def scheme_error_response(exc):
    """HTTP 400 for a LandmarkSchemeError (shared by every landmark view)."""
    from rest_framework import status
    from rest_framework.response import Response
    return Response({"error": str(exc), "code": "landmark_scheme_invalid"},
                    status=status.HTTP_400_BAD_REQUEST)


def _clean_name(name) -> str:
    if not isinstance(name, str):
        raise LandmarkSchemeError("Scheme name is required")
    cleaned = " ".join(name.split())
    if not cleaned:
        raise LandmarkSchemeError("Scheme name is required")
    if len(cleaned) > SCHEME_NAME_MAX_LENGTH:
        raise LandmarkSchemeError(f"Scheme name is longer than {SCHEME_NAME_MAX_LENGTH} characters")
    return cleaned


def _check_name_free(schemes, name, ignore_id=None):
    lowered = name.casefold()
    if lowered == MAIN_SCHEME_NAME:
        raise LandmarkSchemeError('"main" is the built-in scheme; choose another name')
    for s in schemes:
        if s["id"] != ignore_id and s["name"].casefold() == lowered:
            raise LandmarkSchemeError(f'A scheme named "{s["name"]}" already exists')


def generate_scheme_id(existing) -> str:
    """New random id (letter + 5 letters/digits), unique among ``existing``."""
    taken = set(existing or ())
    for _ in range(1000):
        candidate = secrets.choice(_ID_FIRST) + "".join(
            secrets.choice(_ID_REST) for _ in range(SCHEME_ID_LENGTH - 1)
        )
        if candidate not in taken:
            return candidate
    raise LandmarkSchemeError("Could not allocate a landmark scheme id")


def create_scheme(directory, name, make_active=True) -> dict:
    """Add a custom scheme (no files are created; subjects start with no landmarks)."""
    cleaned = _clean_name(name)
    settings = load_project_settings(directory)
    schemes = _stored_schemes(settings)
    _check_name_free(schemes, cleaned)
    record = {
        "id": generate_scheme_id(s["id"] for s in schemes),
        "name": cleaned,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    settings[SCHEMES_KEY] = schemes + [record]
    if make_active:
        settings[ACTIVE_SCHEME_KEY] = record["id"]
    save_project_settings(directory, settings)
    return record


def free_scheme_name(directory, name, fallback="Marketplace landmarks") -> str:
    """``name`` cleaned to a valid scheme name that no scheme of the project uses yet
    (``name (2)``, ``name (3)``, ... on a clash; "main" is never returned)."""
    base = " ".join(str(name or "").split())[:SCHEME_NAME_MAX_LENGTH - 6].strip() or fallback
    if base.casefold() == MAIN_SCHEME_NAME:
        base = fallback
    taken = {s["name"].casefold() for s in _stored_schemes(load_project_settings(directory))}
    candidate, n = base, 1
    while candidate.casefold() in taken:
        n += 1
        candidate = f"{base} ({n})"
    return candidate


def add_market_scheme(directory, scheme_id, name, market) -> dict:
    """Add a custom scheme that came with a Marketplace atlas, keeping its original id.

    ``scheme_id`` must be a valid custom id not used in the project (the caller picks a
    fresh one with ``generate_scheme_id`` on a clash); ``name`` must be free
    (``free_scheme_name``). The active scheme is left as it is.
    """
    if not is_custom_scheme_id(scheme_id):
        raise LandmarkSchemeError(f"Invalid landmark scheme id: {scheme_id!r}")
    cleaned = _clean_name(name)
    settings = load_project_settings(directory)
    schemes = _stored_schemes(settings)
    if any(s["id"] == scheme_id for s in schemes):
        raise LandmarkSchemeError(f"Landmark scheme {scheme_id!r} already exists")
    _check_name_free(schemes, cleaned)
    record = {
        "id": scheme_id,
        "name": cleaned,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    link = _clean_market_link(market)
    if link:
        record[MARKET_KEY] = link
    settings[SCHEMES_KEY] = schemes + [record]
    save_project_settings(directory, settings)
    return record


def _market_locked_subjects(directory, scheme_id) -> list:
    """Subjects whose Marketplace link fixes ``scheme_id`` (marketLink.py)."""
    from .marketLink import subjects_locking_scheme
    return subjects_locking_scheme(directory, scheme_id)


def rename_scheme(directory, scheme_id, name) -> dict:
    """Rename a custom scheme (main is fixed). File names use the id, so nothing moves."""
    if scheme_id == MAIN_SCHEME_ID:
        raise LandmarkSchemeError("The main scheme cannot be renamed")
    cleaned = _clean_name(name)
    settings = load_project_settings(directory)
    schemes = _stored_schemes(settings)
    target = next((s for s in schemes if s["id"] == scheme_id), None)
    if target is None:
        raise LandmarkSchemeError(f"Unknown landmark scheme: {scheme_id!r}")
    # A scheme that came with a Marketplace atlas keeps the name it has online.
    if target.get(MARKET_KEY) and _market_locked_subjects(directory, scheme_id):
        raise LandmarkSchemeError("This scheme came with a Marketplace atlas and keeps its name")
    _check_name_free(schemes, cleaned, ignore_id=scheme_id)
    target["name"] = cleaned
    settings[SCHEMES_KEY] = schemes
    save_project_settings(directory, settings)
    return target


def set_active_scheme(directory, scheme_id) -> str:
    sid = normalize_scheme_id(directory, scheme_id or MAIN_SCHEME_ID)
    settings = load_project_settings(directory)
    settings[ACTIVE_SCHEME_KEY] = sid
    save_project_settings(directory, settings)
    return sid


def _subject_dirs(directory):
    """(subject name, folder) for every extracted subject folder."""
    extracted = os.path.join(directory, "extracted")
    if not os.path.isdir(extracted):
        return []
    out = []
    for name in sorted(os.listdir(extracted)):
        path = os.path.join(extracted, name)
        if os.path.isdir(path) and not name.startswith("."):
            out.append((name, path))
    return out


def scheme_files_in_folder(folder, scheme_id) -> list:
    """Every landmarks/distances file of exactly ``scheme_id`` directly in ``folder``."""
    sid = _checked(scheme_id)
    pattern_lm = os.path.join(glob.escape(folder), "*" + landmarks_suffix(sid))
    pattern_dist = os.path.join(glob.escape(folder), "*" + distances_suffix(sid))
    return sorted(set(glob.glob(pattern_lm)) | set(glob.glob(pattern_dist)))


def delete_scheme(directory, scheme_id) -> dict:
    """Remove a custom scheme: its per-subject files first, then the settings record.

    Each subject's files are removed inside that subject's crash-safe transaction
    (crashSafety.subject_transaction + tracked_remove), so a crash leaves each subject
    either untouched or fully cleaned. The atlas folder is not a subject transaction
    (same as other atlas writers) and uses tracked_remove directly. Main files are never
    touched: ``scheme_files_in_folder`` matches only the ``_<id>.json`` suffixes.
    The settings record goes last, so an interrupted delete can simply be repeated.
    """
    if scheme_id == MAIN_SCHEME_ID:
        raise LandmarkSchemeError("The main scheme cannot be deleted")
    if not is_custom_scheme_id(scheme_id) or scheme_id not in custom_scheme_ids(directory):
        raise LandmarkSchemeError(f"Unknown landmark scheme: {scheme_id!r}")
    # A Marketplace atlas keeps its schemes: delete that atlas first.
    locked_by = _market_locked_subjects(directory, scheme_id)
    if locked_by:
        raise LandmarkSchemeError(
            f"This scheme belongs to the Marketplace atlas {locked_by[0]}; delete that atlas first")

    removed = []
    for name, folder in _subject_dirs(directory):
        files = scheme_files_in_folder(folder, scheme_id)
        if not files:
            continue
        with subject_transaction(directory, name, "delete_landmark_scheme"):
            for path in files:
                tracked_remove(path)
                removed.append(os.path.relpath(path, directory))
    atlas_dir = os.path.join(directory, "atlas")
    if os.path.isdir(atlas_dir):
        for path in scheme_files_in_folder(atlas_dir, scheme_id):
            tracked_remove(path)
            removed.append(os.path.relpath(path, directory))

    settings = load_project_settings(directory)
    settings[SCHEMES_KEY] = [s for s in _stored_schemes(settings) if s["id"] != scheme_id]
    if settings.get(ACTIVE_SCHEME_KEY) == scheme_id:
        settings[ACTIVE_SCHEME_KEY] = MAIN_SCHEME_ID
    # Drop the per-scan summary key of the deleted scheme as well (best effort).
    save_project_settings(directory, settings)
    _drop_metadata_key(directory, landmarks_metadata_key(scheme_id))
    return {"removed_files": removed, "active": get_active_scheme_id(directory)}


def _drop_metadata_key(directory, key):
    """Remove ``key`` from every ``<scan>.json`` (stale summary of a deleted scheme)."""
    import json
    from .crashSafety import atomic_write_json
    for name, folder in _subject_dirs(directory):
        path = os.path.join(folder, f"{name}.json")
        if not os.path.isfile(path):
            continue
        try:
            with open(path, "r") as f:
                data = json.load(f)
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and key in data:
            data.pop(key, None)
            try:
                with subject_transaction(directory, name, "delete_landmark_scheme"):
                    atomic_write_json(path, data, indent=4)
            except Exception as exc:  # never fail the delete over a summary key
                print(f"Warning: could not drop {key} from {path}: {exc}")


# --------------------------------------------------------------------------------------
# Edit propagation and export helpers
# --------------------------------------------------------------------------------------

def copy_landmark_files_all_schemes(directory, src_dir, src_base, dst_dir, dst_base,
                                    copy_fn=atomic_copy, include_distances=True, log=True):
    """Copy every scheme's landmarks (+ distances) from one edit stem to another.

    Used where an edit is created without moving the geometry (masking, denoise, N4,
    background, restore, ...): the new edit inherits each scheme's points unchanged.
    ``copy_fn(src, dst)`` defaults to the crash-safe atomic_copy. Returns the list of
    destination paths written.
    """
    written = []
    for sid in all_scheme_ids(directory):
        pairs = [(landmarks_filename(src_base, sid), landmarks_filename(dst_base, sid))]
        if include_distances:
            pairs.append((distances_filename(src_base, sid), distances_filename(dst_base, sid)))
        for src_name, dst_name in pairs:
            src = os.path.join(src_dir, src_name)
            if not os.path.isfile(src):
                continue
            dst = os.path.join(dst_dir, dst_name)
            copy_fn(src, dst)
            written.append(dst)
            if log:
                print(f"  Copied landmarks ({sid}) to: {dst}")
    return written


def _slug(text) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", str(text or "")).strip("_")
    return slug[:40] or "scheme"


def export_name_tag(directory, scheme_id) -> str:
    """Tag inserted in export file names: ``''`` for main (unchanged names), else
    ``_<slug of name>_<id>`` so exports of different schemes never overwrite each other."""
    sid = _checked(scheme_id)
    if sid == MAIN_SCHEME_ID:
        return ""
    return f"_{_slug(scheme_name(directory, sid))}_{sid}"


# --------------------------------------------------------------------------------------
# API views (registered in AuroraClient/urls.py under /landmark-schemes/...)
# --------------------------------------------------------------------------------------
# ``directory`` is checked by the global networkFolders.NetworkPathPermission like every
# other project endpoint. Listing is open to everyone (non-beta sessions just see main);
# changing schemes is beta-only, mirroring marketViews._MarketView.

from rest_framework import status as _status  # noqa: E402
from rest_framework.response import Response as _Response  # noqa: E402
from rest_framework.views import APIView as _APIView  # noqa: E402

BETA_ONLY_MESSAGE = "Landmark schemes are open to Aurora beta testers only."


def _schemes_payload(request, directory):
    """Common response body: every scheme + the active one for this session."""
    if not _session_allows_schemes(request):
        return {"schemes": list_schemes(None), "active": MAIN_SCHEME_ID, "enabled": False}
    return {"schemes": list_schemes(directory), "active": get_active_scheme_id(directory),
            "enabled": True}


def _directory_of(request):
    data = request.data if isinstance(getattr(request, "data", None), dict) else {}
    directory = data.get("directory") or request.query_params.get("directory") or ""
    if not directory or not os.path.isdir(os.path.join(directory, "extracted")):
        raise LandmarkSchemeError("Open a project first.")
    return directory


class _SchemeEditView(_APIView):
    """Base for the beta-only scheme mutations."""

    def initial(self, request, *args, **kwargs):
        super().initial(request, *args, **kwargs)
        if not _session_allows_schemes(request):
            from rest_framework.exceptions import PermissionDenied
            raise PermissionDenied(BETA_ONLY_MESSAGE)


class ListLandmarkSchemesView(_APIView):
    """POST {directory} → {schemes: [{id, name, builtin}], active, enabled}."""

    def post(self, request):
        try:
            directory = _directory_of(request)
        except LandmarkSchemeError as exc:
            return scheme_error_response(exc)
        return _Response(_schemes_payload(request, directory))


class CreateLandmarkSchemeView(_SchemeEditView):
    """POST {directory, name} → new scheme (made active) + full list."""

    def post(self, request):
        try:
            directory = _directory_of(request)
            record = create_scheme(directory, request.data.get("name"), make_active=True)
        except LandmarkSchemeError as exc:
            return scheme_error_response(exc)
        return _Response({**_schemes_payload(request, directory), "created": record},
                         status=_status.HTTP_201_CREATED)


class RenameLandmarkSchemeView(_SchemeEditView):
    """POST {directory, scheme_id, name} → renamed scheme + full list."""

    def post(self, request):
        try:
            directory = _directory_of(request)
            record = rename_scheme(directory, request.data.get("scheme_id"), request.data.get("name"))
        except LandmarkSchemeError as exc:
            return scheme_error_response(exc)
        return _Response({**_schemes_payload(request, directory), "renamed": record})


class DeleteLandmarkSchemeView(_SchemeEditView):
    """POST {directory, scheme_id} → deletes the scheme AND its per-subject files."""

    def post(self, request):
        try:
            directory = _directory_of(request)
            result = delete_scheme(directory, request.data.get("scheme_id"))
        except LandmarkSchemeError as exc:
            return scheme_error_response(exc)
        except Exception as exc:  # file removal failed: subjects already rolled back
            return _Response({"error": f"Could not delete the scheme: {exc}"},
                             status=_status.HTTP_500_INTERNAL_SERVER_ERROR)
        return _Response({**_schemes_payload(request, directory),
                          "removed_files": len(result["removed_files"])})


class SetActiveLandmarkSchemeView(_SchemeEditView):
    """POST {directory, scheme_id} → persists the project's active scheme."""

    def post(self, request):
        try:
            directory = _directory_of(request)
            set_active_scheme(directory, request.data.get("scheme_id"))
        except LandmarkSchemeError as exc:
            return scheme_error_response(exc)
        return _Response(_schemes_payload(request, directory))
