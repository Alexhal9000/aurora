"""Aurora Marketplace, engine side (beta testers only): share and fetch reference atlases and
landmark sets through the lab site (BHTools frontend/auroraMarket.py).

The browser never talks to the Marketplace directly: every call goes through this engine,
so it works the same at the computer and over network sharing, and so files are read from
and written to the project only here.

Upload (share the open project's ReferenceAtlas and/or its landmark sets):
  1. ``project_candidates`` lists what can be shared (ReferenceAtlas edits with their
     threshold, landmark files with their count, number of specimens).
  2. ``start_upload`` (background thread) copies the chosen files into a private staging
     folder, hashes them, builds the provenance record and signs it with this engine's
     Ed25519 key (networkMode.load_or_create_key, the key the lab already knows for
     paired computers), then sends: create -> 8 MB chunks -> finish. Every request carries
     the person's lab token AND the engine signature (frontend/auroraServers.py scheme).
     The signed provenance holds no paths, addresses or user names (the lab refuses any).
  3. The lab checks, re-builds and a lab admin reviews before anything is published.

Download: ``start_download`` fetches an item's manifest.json + manifest.sig, verifies the lab
signature (keys from <lab>/auroraMarketKeys over HTTPS), verifies the engine's provenance
signature inside it, downloads every file and checks each SHA-256 against the manifest,
then moves the verified folder into the local library (<config>/market/<item uuid>/).
Nothing unverified is ever left in the library.

Progress of the one running job is kept in _STATE and read by GET /aurora-market/status/.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import platform
import re
import shutil
import socket
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from AuroraClient import engineConfig

from .aiModels.foundation_download import DownloadError, normalize_lab_origin
from .atlas_paths import REFERENCE_ATLAS_SUBJECT, reference_atlas_dir
from .editThresholds import resolve_edit_threshold
# Landmark schemes: which of the project's landmark sets is offered / uploaded.
from .landmarkSchemes import MAIN_SCHEME_ID, landmarks_filename, list_schemes, scheme_exists, scheme_name

logger = logging.getLogger(__name__)

CHUNK_BYTES = 8 * 1024 * 1024
REQUEST_TIMEOUT = 60
MAX_REPORT_PAGES = 40
MAX_REPORT_PAGE_BYTES = 4 * 1024 * 1024
_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_STEM_RE = re.compile(r"^[A-Za-z0-9_.-]{1,200}$")
# Lab paths the browse proxy may call (GET), relative to <lab>/auroraMarket/.
_PROXY_PATHS = re.compile(
    r"^(?:vocabularies|collections|collections/[0-9a-f-]{36}|uploads)$")
_PROXY_PARAMS = {"q", "species", "region", "modality", "licence", "kind", "has_definitions",
                 "min_specimens", "min_landmarks", "sort"}
_PUBLISHED_NAMES = {"atlas.nii.gz", "landmarks.json", "definitions.json", "report.pdf",
                    "preview.png", "manifest.json", "manifest.sig"}

_LOCK = threading.Lock()
_STATE: Dict[str, Any] = {
    "active": False, "kind": None, "phase": "", "bytes_done": 0, "bytes_total": 0,
    "error": None, "result": None, "cancel": False, "thread": None,
}


class MarketError(Exception):
    """Message safe to show in Aurora."""


# ---------------------------------------------------------------------------
# Paths and small helpers
# ---------------------------------------------------------------------------

def library_root() -> Path:
    path = engineConfig.config_dir() / "market"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    return base64.urlsafe_b64decode((segment + "=" * (-len(segment) % 4)).encode("ascii"))


def canonical_signing_bytes(value) -> bytes:
    """Must match BHTools frontend/marketValidation.canonical_signing_bytes."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("ascii")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def _origin(lab_origin: str) -> str:
    try:
        return normalize_lab_origin(lab_origin)
    except DownloadError as exc:
        raise MarketError(str(exc)) from None


def _lab_error(response) -> str:
    try:
        data = response.json()
        message = data.get("error") or data.get("detail") or data.get("message")
    except ValueError:
        message = None
    return str(message or f"The lab site answered {response.status_code}.")[:300]


def _auth(token: str) -> dict:
    if not token:
        raise MarketError("Sign in to the lab site to use the Marketplace.")
    return {"Authorization": f"Token {token}"}


def _signed_headers(method: str, path: str, body: bytes) -> dict:
    """Engine signature headers (frontend/auroraServers.py verify_engine_request)."""
    from .networkMode import load_or_create_key, public_key_b64

    key = load_or_create_key()
    timestamp = str(int(time.time()))
    message = f"{timestamp}\n{method}\n{path}\n{hashlib.sha256(body).hexdigest()}".encode("utf-8")
    return {
        "X-Aurora-Engine-Key": public_key_b64(key),
        "X-Aurora-Timestamp": timestamp,
        "X-Aurora-Signature": _b64url(key.sign(message)),
    }


def _aurora_version() -> str:
    from .networkMode import _installed_version

    version = _installed_version()
    if version:
        return version
    try:
        from .views import _dev_version_fields
        next_version = _dev_version_fields().get("next_version")
    except Exception:  # noqa: BLE001 - views import is heavy; fall back
        next_version = None
    return f"{next_version}-dev" if next_version else "0.0.0-dev"


def _os_fields() -> Dict[str, str]:
    """OS name and version only: nothing that names a person or a path."""
    system = platform.system() or "Unknown"
    if system == "Linux":
        try:
            info = platform.freedesktop_os_release()
            version = info.get("PRETTY_NAME") or info.get("NAME", "")
        except OSError:
            version = platform.release()
    elif system == "Darwin":
        system, version = "macOS", platform.mac_ver()[0]
    elif system == "Windows":
        version = f"{platform.release()} ({platform.version()})"
    else:
        version = platform.release()
    clean = lambda s, n: re.sub(r"[^A-Za-z0-9 ._()+-]", "", str(s))[:n].strip() or "unknown"
    return {"os_name": clean(system, 40), "os_version": clean(version, 60)}


def _computer_name() -> str:
    name = re.sub(r"[^A-Za-z0-9 ._-]", "", socket.gethostname() or "")[:80].strip()
    return name or "unnamed computer"


def _set_state(**changes):
    with _LOCK:
        _STATE.update(changes)


def status_payload() -> dict:
    with _LOCK:
        return {k: v for k, v in _STATE.items() if k not in ("thread", "cancel")}


def cancel():
    _set_state(cancel=True)


def _check_cancel():
    with _LOCK:
        if _STATE["cancel"]:
            raise MarketError("Cancelled.")


def _start_job(kind: str, target, *args):
    with _LOCK:
        thread = _STATE.get("thread")
        if thread is not None and thread.is_alive():
            raise MarketError("Another Marketplace transfer is running. Wait for it or cancel it.")
        _STATE.update(active=True, kind=kind, phase="Starting", bytes_done=0, bytes_total=0,
                      error=None, result=None, cancel=False)
        worker = threading.Thread(target=_run_job, args=(target,) + args, daemon=True,
                                  name=f"aurora-market-{kind}")
        _STATE["thread"] = worker
    worker.start()


def _run_job(target, *args):
    try:
        result = target(*args)
        _set_state(active=False, phase="Done", result=result)
    except MarketError as exc:
        _set_state(active=False, phase="Failed", error=str(exc))
    except Exception as exc:  # noqa: BLE001 - never kill the engine; report it
        logger.exception("Aurora Marketplace job failed")
        _set_state(active=False, phase="Failed", error=f"Unexpected error: {type(exc).__name__}")


# ---------------------------------------------------------------------------
# Browse proxy
# ---------------------------------------------------------------------------

def lab_get(token: str, lab_origin: str, path: str, params: Optional[dict] = None) -> dict:
    """GET <lab>/auroraMarket/<path> for the browse dialog (whitelisted paths and params)."""
    import requests

    if not _PROXY_PATHS.match(path or ""):
        raise MarketError("Unknown Marketplace request.")
    clean = {k: str(v)[:200] for k, v in (params or {}).items() if k in _PROXY_PARAMS and v not in (None, "")}
    response = requests.get(f"{_origin(lab_origin)}/auroraMarket/{path}", params=clean,
                            headers=_auth(token), timeout=REQUEST_TIMEOUT)
    if not response.ok:
        raise MarketError(_lab_error(response))
    return response.json()


def preview_bytes(token: str, lab_origin: str, item_uuid: str) -> bytes:
    """An item's preview.png, cached on disk (the lab file never changes once published)."""
    import requests

    if not _UUID_RE.match(item_uuid or ""):
        raise MarketError("Unknown item.")
    cache = library_root() / ".preview_cache"
    cache.mkdir(exist_ok=True)
    cached = cache / f"{item_uuid}.png"
    if cached.is_file():
        return cached.read_bytes()
    response = requests.get(f"{_origin(lab_origin)}/auroraMarket/items/{item_uuid}/files/preview.png",
                            headers=_auth(token), timeout=REQUEST_TIMEOUT)
    if not response.ok:
        raise MarketError(_lab_error(response))
    data = response.content
    if not data.startswith(b"\x89PNG\r\n\x1a\n") or len(data) > 5 * 1024 * 1024:
        raise MarketError("The preview is not a PNG image.")
    tmp = cached.with_suffix(".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, cached)
    return data


# ---------------------------------------------------------------------------
# What the open project can share
# ---------------------------------------------------------------------------

def _read_json(path: Path) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _edit_volume(scan_dir: Path, stem: str, subject: str = REFERENCE_ATLAS_SUBJECT) -> Optional[Path]:
    for name in (f"{stem}.nii.gz", f"{stem.replace(subject, subject + '_lossy', 1)}.nii.gz"):
        path = scan_dir / name
        if path.is_file():
            return path
    return None


# External atlases (2026-12-02, Alejandro): an atlas built outside Aurora (e.g. imported
# from MINC) lives in the project as an ordinary scan, not as a promoted ReferenceAtlas.
# It may still be shared, as an explicit exception: the person picks the scan, declares
# where the atlas comes from and how many specimens it averages, and the lab marks the
# item "Built outside Aurora" (origin "external") so nobody mistakes it for an Aurora-built
# atlas with Aurora provenance (atlas_subjects, registrations).
EXTERNAL_SOURCE_MAX = 1000


def _project_scans(directory: str) -> List[str]:
    """Scans of the project (folders under extracted/ with their own <name>.json), sorted."""
    extracted = Path(os.path.expanduser(directory)) / "extracted"
    if not extracted.is_dir():
        return []
    names = []
    for path in extracted.iterdir():
        if (path.is_dir() and path.name != REFERENCE_ATLAS_SUBJECT and _STEM_RE.match(path.name)
                and (path / f"{path.name}.json").is_file()):
            names.append(path.name)
    return sorted(names, key=str.lower)


def _atlas_source(directory: str, subject: Optional[str]) -> tuple:
    """(scan folder, subject name, origin) of the atlas source the person picked.

    No subject (or ReferenceAtlas) = the promoted ReferenceAtlas, origin "aurora".
    Any other subject must be an existing scan of the project, origin "external".
    """
    directory = os.path.expanduser(directory)
    if not subject or subject == REFERENCE_ATLAS_SUBJECT:
        return Path(reference_atlas_dir(directory)), REFERENCE_ATLAS_SUBJECT, "aurora"
    if not _STEM_RE.match(subject) or subject not in _project_scans(directory):
        raise MarketError("That scan is not part of this project.")
    return Path(directory) / "extracted" / subject, subject, "external"


def _latest_stem(directory: str, subject: str) -> str:
    """Stem of the subject's newest edit (any kind), or the subject name when unedited."""
    from .linkedScans import latest_edit_stem_any
    return latest_edit_stem_any(os.path.expanduser(directory), subject)


def _latest_landmark_sets(directory: str, scan_dir: Path, stem: str) -> List[dict]:
    """One entry per landmark scheme that has a file on ``stem`` (main first)."""
    sets = []
    for scheme in list_schemes(os.path.expanduser(directory)):
        path = scan_dir / landmarks_filename(stem, scheme["id"])
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            count = len(data) if isinstance(data, list) else None
        except (OSError, ValueError):
            count = None
        if count:
            sets.append({"scheme": scheme["id"], "scheme_name": scheme["name"], "num_landmarks": count})
    return sets


def project_candidates(directory: str, scheme_id: str = MAIN_SCHEME_ID, subject: Optional[str] = None) -> dict:
    """What the atlas source can share: its LATEST edit only (volume, threshold) and that
    edit's landmark files, one set per landmark scheme (Alejandro, 2026-12-02: earlier
    edits are never offered; to share an earlier state, delete the newer edits first).

    ``scheme_id`` is accepted for the view's validation but no longer narrows the list.
    ``subject`` picks an external atlas scan instead of the promoted ReferenceAtlas.
    ``scans`` always lists the project's scans so the dialog can offer the exception.
    """
    scans = _project_scans(directory)
    has_reference = Path(reference_atlas_dir(os.path.expanduser(directory))).is_dir()
    if not subject and not has_reference:
        return {"reference_atlas": False, "edits": [], "landmark_sets": [], "scans": scans, "origin": None,
                "message": "This project has no ReferenceAtlas yet. Build and promote an atlas first, "
                           "or share a scan that is an atlas built outside Aurora."}
    scan_dir, subject_name, origin = _atlas_source(directory, subject)
    metadata = _read_json(scan_dir / f"{subject_name}.json")
    subjects = metadata.get("atlas_subjects") if origin == "aurora" else None
    latest = _latest_stem(directory, subject_name)
    volume = _edit_volume(scan_dir, latest, subject_name)
    threshold = resolve_edit_threshold(metadata, str(scan_dir), subject_name, latest)
    return {
        "reference_atlas": has_reference,
        "origin": origin,
        "subject": subject_name,
        "scans": scans,
        "specimens": len(subjects) if isinstance(subjects, list) and subjects else None,
        "voxel_size": metadata.get("voxel_size"),
        "latest_edit": latest,
        # Kept as a one-entry list so the dialog's shape stays the same.
        "edits": [{
            "edit": latest,
            "has_volume": volume is not None,
            "volume_bytes": volume.stat().st_size if volume else None,
            "threshold": threshold,
        }],
        "landmark_sets": [dict(entry, threshold=threshold)
                          for entry in _latest_landmark_sets(directory, scan_dir, latest)],
    }


# ---------------------------------------------------------------------------
# Upload
# ---------------------------------------------------------------------------

def _stage_file(source: Path, staging: Path, role: str) -> Dict[str, Any]:
    """Copy a project file into staging (so it cannot change mid-upload) and hash it."""
    target = staging / role
    shutil.copyfile(source, target)
    return {"path": target, "size": target.stat().st_size, "sha256": _sha256_file(target)}


def _decode_pages(pages: List[str]) -> List[bytes]:
    if not isinstance(pages, list) or not (1 <= len(pages) <= MAX_REPORT_PAGES):
        raise MarketError("The scientific report pages are missing. Open the report and try again.")
    out = []
    for i, page in enumerate(pages, start=1):
        if not isinstance(page, str) or not page.startswith("data:image/jpeg;base64,"):
            raise MarketError(f"Report page {i} is not a JPEG image.")
        try:
            raw = base64.b64decode(page.split(",", 1)[1], validate=True)
        except ValueError:
            raise MarketError(f"Report page {i} could not be read.") from None
        if not raw.startswith(b"\xff\xd8\xff") or len(raw) > MAX_REPORT_PAGE_BYTES:
            raise MarketError(f"Report page {i} is too large or not a JPEG image.")
        out.append(raw)
    return out


def start_upload(request_body: dict, scheme_id: str = MAIN_SCHEME_ID):
    """Validate what the dialog sent, then upload in the background (status_payload).

    Every landmark set names its own scheme (``landmark_sets[].scheme``, main when left
    out); ``scheme_id`` from the view is no longer used for the files and is kept only so
    the view's request validation stays the same. The uploaded file is still ``landmarks.json``.
    """
    token = str(request_body.get("token") or "")
    origin = _origin(str(request_body.get("lab_origin") or ""))
    _auth(token)
    directory = os.path.expanduser(str(request_body.get("directory") or ""))
    # External atlases: "atlas_subject" names a scan of the project (an atlas built outside
    # Aurora); empty = the promoted ReferenceAtlas, as before.
    scan_dir, subject_name, atlas_origin = _atlas_source(directory, str(request_body.get("atlas_subject") or ""))
    if not scan_dir.is_dir():
        raise MarketError("This project has no ReferenceAtlas.")
    # Only the latest edit is shared (Alejandro, 2026-12-02): its volume is the atlas and
    # its landmark files (one per scheme) are the landmark sets. Sharing an earlier state
    # means deleting the newer edits in Aurora first.
    latest = _latest_stem(directory, subject_name)
    mode = request_body.get("mode")
    if mode not in ("new_atlas", "add_landmarks"):
        raise MarketError("Unknown upload type.")
    pages = _decode_pages(request_body.get("report_pages"))
    metadata = _read_json(scan_dir / f"{subject_name}.json")

    sources: Dict[str, Path] = {}
    payload: Dict[str, Any] = {"mode": mode}
    if mode == "new_atlas":
        stem = latest
        if request_body.get("atlas_edit") not in (None, "", latest):
            raise MarketError("Only the latest edit can be shared. Reopen the Share tab to refresh it.")
        volume = _edit_volume(scan_dir, stem, subject_name)
        if volume is None:
            raise MarketError("The latest edit has no volume file (a mesh-only edit cannot be shared as an atlas).")
        sources["atlas"] = volume
        atlas_in = request_body.get("atlas") if isinstance(request_body.get("atlas"), dict) else {}
        payload["collection"] = request_body.get("collection")
        payload["atlas"] = {
            "title": atlas_in.get("title", ""),
            "description": atlas_in.get("description", ""),
            "threshold": resolve_edit_threshold(metadata, str(scan_dir), subject_name, stem),
            "origin": atlas_origin,
        }
        if atlas_origin == "aurora":
            # Aurora-built: the specimen count comes from the atlas's own record.
            subjects = metadata.get("atlas_subjects")
            payload["atlas"]["specimens"] = len(subjects) if isinstance(subjects, list) and subjects else None
        else:
            # Built outside Aurora: the person declares the source and specimen count
            # (the lab validates both again). When how the atlas was built is unknown
            # (Alejandro, 2026-12-02), both may be left out, but that must be stated
            # explicitly (formation_unknown) so downloaders are told so.
            formation_unknown = atlas_in.get("formation_unknown") is True
            source = str(atlas_in.get("source") or "").strip()
            specimens = atlas_in.get("specimens")
            if not source and not formation_unknown:
                raise MarketError("Say where this atlas comes from, or mark how it was built as unknown.")
            if len(source) > EXTERNAL_SOURCE_MAX:
                raise MarketError(f"The atlas source is too long (up to {EXTERNAL_SOURCE_MAX} characters).")
            if specimens is None and formation_unknown:
                pass
            elif isinstance(specimens, bool) or not isinstance(specimens, int) or not 1 <= specimens <= 100000:
                raise MarketError("Give the number of specimens the atlas averages, or mark how it was built as unknown.")
            if atlas_in.get("rights_confirmed") is not True:
                raise MarketError("Confirm that you may share this atlas under the chosen licence.")
            payload["atlas"].update({"source": source, "specimens": specimens, "rights_confirmed": True,
                                     "formation_unknown": formation_unknown})
    else:
        parent = str(request_body.get("parent_atlas") or "")
        if not _UUID_RE.match(parent):
            raise MarketError("Choose the published atlas these landmarks belong to.")
        payload["parent_atlas"] = parent

    sets_in = request_body.get("landmark_sets") or []
    if not isinstance(sets_in, list) or len(sets_in) > 10:
        raise MarketError("Choose up to 10 landmark sets.")
    payload["landmark_sets"] = []
    seen_schemes = set()
    for k, entry in enumerate(sets_in, start=1):
        # Each set is one landmark scheme of the latest edit (main = legacy file names).
        set_scheme = str((entry or {}).get("scheme") or MAIN_SCHEME_ID)
        if not scheme_exists(directory, set_scheme) or set_scheme in seen_schemes:
            raise MarketError(f"Landmark set {k}: unknown landmark scheme.")
        seen_schemes.add(set_scheme)
        stem = latest
        path = scan_dir / landmarks_filename(stem, set_scheme)
        if not path.is_file():
            raise MarketError(f"Landmark set {k}: the latest edit has no landmarks in this scheme.")
        try:
            count = len(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):
            raise MarketError(f"Landmark set {k}: the landmark file could not be read.") from None
        sources[f"landmarks-{k}"] = path
        payload["landmark_sets"].append({
            "title": entry.get("title", ""),
            "description": entry.get("description", ""),
            "threshold": resolve_edit_threshold(metadata, str(scan_dir), subject_name, stem),
            "num_landmarks": count,
            "definitions": entry.get("definitions") or [],
            "replaces": entry.get("replaces") or None,
            # The scheme (code + name) travels with the set, so "Download and add to
            # current project" can restore the same schemes (marketProjectImport.py).
            "scheme": {"id": set_scheme, "name": scheme_name(directory, set_scheme)},
        })
    _start_job("upload", _upload_job, token, origin, payload, sources, pages)


def _upload_job(token, origin, payload, sources, pages):
    import requests

    staging = Path(tempfile.mkdtemp(prefix="upload_", dir=library_root()))
    try:
        _set_state(phase="Preparing files")
        files = {}
        for role, source in sources.items():
            files[role] = _stage_file(source, staging, role)
            _check_cancel()
        for i, raw in enumerate(pages, start=1):
            role = f"page-{i:03d}"
            path = staging / role
            path.write_bytes(raw)
            files[role] = {"path": path, "size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}

        from .networkMode import load_or_create_key
        provenance = {
            "aurora_version": _aurora_version(),
            **_os_fields(),
            "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
            "files": {role: info["sha256"] for role, info in sorted(files.items())},
        }
        body = dict(payload)
        body["files"] = {role: {"size": info["size"], "sha256": info["sha256"]} for role, info in files.items()}
        body["provenance"] = provenance
        body["provenance_signature"] = _b64url(load_or_create_key().sign(canonical_signing_bytes(provenance)))
        body["machine"] = {"computer_name": _computer_name(), "engine_id": engineConfig.engine_id()}

        _set_state(phase="Starting upload")
        raw_body = json.dumps(body, separators=(",", ":")).encode("utf-8")
        path = "/auroraMarket/uploads"
        response = requests.post(f"{origin}{path}", data=raw_body, timeout=REQUEST_TIMEOUT, headers={
            **_auth(token), **_signed_headers("POST", path, raw_body), "Content-Type": "application/json"})
        if response.status_code != 201:
            raise MarketError(_lab_error(response))
        upload_uuid = response.json()["upload"]
        if not _UUID_RE.match(str(upload_uuid)):
            raise MarketError("The lab site answered with an invalid upload id.")
        total = sum(info["size"] for info in files.values())
        _set_state(phase="Uploading", bytes_total=total, bytes_done=0, result={"upload": upload_uuid})
        done = 0
        for role, info in sorted(files.items()):
            chunk_path = f"/auroraMarket/uploads/{upload_uuid}/files/{role}"
            with open(info["path"], "rb") as handle:
                offset = 0
                while True:
                    _check_cancel()
                    chunk = handle.read(CHUNK_BYTES)
                    if not chunk:
                        break
                    for attempt in range(4):
                        try:
                            r = requests.put(f"{origin}{chunk_path}", params={"offset": offset}, data=chunk,
                                             timeout=REQUEST_TIMEOUT, headers={
                                                 **_auth(token), **_signed_headers("PUT", chunk_path, chunk),
                                                 "Content-Type": "application/octet-stream"})
                        except requests.RequestException:
                            r = None
                        if r is not None and r.ok:
                            break
                        if r is not None and r.status_code not in (429, 500, 502, 503, 504):
                            raise MarketError(_lab_error(r))
                        time.sleep(2 ** attempt)
                    else:
                        raise MarketError("The connection to the lab site keeps failing. Try again later.")
                    offset += len(chunk)
                    done += len(chunk)
                    _set_state(bytes_done=done)
        finish_path = f"/auroraMarket/uploads/{upload_uuid}/finish"
        response = requests.post(f"{origin}{finish_path}", data=b"{}", timeout=REQUEST_TIMEOUT, headers={
            **_auth(token), **_signed_headers("POST", finish_path, b"{}"), "Content-Type": "application/json"})
        if not response.ok:
            raise MarketError(_lab_error(response))
        return {"upload": upload_uuid, "status": "checking"}
    except MarketError:
        with _LOCK:
            uploaded = (_STATE.get("result") or {}).get("upload")
        if uploaded:
            _cancel_on_lab(token, origin, uploaded)
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _cancel_on_lab(token, origin, upload_uuid):
    import requests

    try:
        requests.post(f"{origin}/auroraMarket/uploads/{upload_uuid}/cancel", headers=_auth(token),
                      timeout=REQUEST_TIMEOUT)
    except requests.RequestException:
        pass


# ---------------------------------------------------------------------------
# Verified download into the local library
# ---------------------------------------------------------------------------

def _lab_keys(origin: str) -> List[bytes]:
    import requests

    response = requests.get(f"{origin}/auroraMarketKeys", timeout=REQUEST_TIMEOUT)
    if not response.ok:
        raise MarketError("Could not fetch the lab's signing keys.")
    keys = []
    for entry in response.json().get("keys", []):
        if entry.get("alg") == "Ed25519":
            keys.append(_b64url_decode(str(entry.get("public_key", ""))))
    if not keys:
        raise MarketError("The lab site published no signing keys.")
    return keys


def verify_manifest(manifest_bytes: bytes, signature_text: str, lab_keys: List[bytes]) -> dict:
    """Return the manifest if the lab signed it and the engine's provenance signature inside
    it verifies; raise MarketError otherwise."""
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    try:
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        signature = _b64url_decode(signature_text.strip())
    except (ValueError, UnicodeDecodeError):
        raise MarketError("The item's manifest is not valid.") from None
    if not isinstance(manifest, dict) or manifest.get("format") != "aurora-market-manifest":
        raise MarketError("The item's manifest is not an Aurora Marketplace manifest.")
    message = canonical_signing_bytes(manifest)
    for raw_key in lab_keys:
        try:
            Ed25519PublicKey.from_public_bytes(raw_key).verify(signature, message)
            break
        except (InvalidSignature, ValueError):
            continue
    else:
        raise MarketError("The lab signature on this item does not verify. It was not downloaded.")
    try:
        Ed25519PublicKey.from_public_bytes(_b64url_decode(manifest["engine_public_key"])).verify(
            _b64url_decode(manifest["provenance_signature"]), canonical_signing_bytes(manifest["provenance"]))
    except (InvalidSignature, ValueError, KeyError, TypeError):
        raise MarketError("The uploader's provenance signature does not verify. It was not downloaded.") from None
    return manifest


def start_download(token: str, lab_origin: str, item_uuid: str):
    if not _UUID_RE.match(item_uuid or ""):
        raise MarketError("Unknown item.")
    _auth(token)
    _start_job("download", _download_job, token, _origin(lab_origin), item_uuid)


def _download_job(token, origin, item_uuid):
    import requests

    target = library_root() / item_uuid
    if (target / "manifest.json").is_file():
        return {"item": item_uuid, "path": str(target), "already": True}
    base = f"{origin}/auroraMarket/items/{item_uuid}/files"
    staging = Path(tempfile.mkdtemp(prefix="download_", dir=library_root()))
    try:
        _set_state(phase="Checking signatures")
        manifest_bytes = requests.get(f"{base}/manifest.json", headers=_auth(token), timeout=REQUEST_TIMEOUT)
        signature = requests.get(f"{base}/manifest.sig", headers=_auth(token), timeout=REQUEST_TIMEOUT)
        if not (manifest_bytes.ok and signature.ok):
            raise MarketError(_lab_error(manifest_bytes if not manifest_bytes.ok else signature))
        manifest = verify_manifest(manifest_bytes.content, signature.text, _lab_keys(origin))
        if manifest.get("item") != item_uuid:
            raise MarketError("The manifest belongs to another item.")
        files = manifest.get("files") or {}
        if not files or any(name not in _PUBLISHED_NAMES for name in files):
            raise MarketError("The manifest lists unexpected files.")
        total = sum(int(meta.get("size", 0)) for meta in files.values())
        _set_state(phase="Downloading", bytes_total=total, bytes_done=0)
        done = 0
        for name, meta in sorted(files.items()):
            digest = hashlib.sha256()
            path = staging / name
            with requests.get(f"{base}/{name}", headers=_auth(token), timeout=REQUEST_TIMEOUT, stream=True) as r:
                if not r.ok:
                    raise MarketError(_lab_error(r))
                with open(path, "wb") as handle:
                    for block in r.iter_content(chunk_size=1024 * 1024):
                        _check_cancel()
                        handle.write(block)
                        digest.update(block)
                        done += len(block)
                        if done > total + 1024:
                            raise MarketError("The download is larger than the manifest says.")
                        _set_state(bytes_done=done)
            if digest.hexdigest() != meta.get("sha256") or path.stat().st_size != int(meta.get("size", -1)):
                raise MarketError(f"{name} does not match the signed manifest. It was not kept.")
        (staging / "manifest.json").write_bytes(manifest_bytes.content)
        (staging / "manifest.sig").write_text(signature.text, encoding="ascii")
        if target.exists():
            shutil.rmtree(target)
        os.replace(staging, target)
        return {"item": item_uuid, "path": str(target), "kind": manifest.get("kind"), "title": manifest.get("title")}
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def library() -> List[dict]:
    """Items downloaded to this computer (verified when they were downloaded)."""
    items = []
    for folder in sorted(library_root().iterdir()):
        manifest_path = folder / "manifest.json"
        if not (folder.is_dir() and _UUID_RE.match(folder.name) and manifest_path.is_file()):
            continue
        manifest = _read_json(manifest_path)
        items.append({
            "item": folder.name,
            "kind": manifest.get("kind"),
            "title": manifest.get("title"),
            "collection": manifest.get("collection"),
            "parent": manifest.get("parent"),
            "version": manifest.get("version"),
            "species": manifest.get("species"),
            "region": manifest.get("region"),
            "licence_label": manifest.get("licence_label"),
            "facts": manifest.get("facts"),
            "files": sorted(manifest.get("files", {})),
        })
    return items


# Files that are already compressed are stored as-is in the zip (deflating them again only
# costs time); the small JSON / signature files are deflated.
_ZIP_STORED_SUFFIXES = (".gz", ".png", ".pdf")
LIBRARY_ZIP_MAX_ITEMS = 50


def _zip_folder_name(title: str, item_uuid: str) -> str:
    """Readable, filesystem-safe folder name inside the zip: '<title>_<first 8 of uuid>'."""
    safe = re.sub(r"[^A-Za-z0-9._ -]+", "_", title or "item").strip(" ._") or "item"
    return f"{safe[:60]}_{item_uuid[:8]}"


def library_zip(item_uuids: List[str]):
    """Anonymous temporary file holding a zip of downloaded items (Browse > Download all).

    Each item becomes one folder with exactly the verified files kept in the library
    (data, report, preview, manifest.json and manifest.sig, so the signature can still be
    checked later). Only names from the published set are read and symlinks are skipped.
    The caller streams the file; it is deleted when closed (tempfile.TemporaryFile).
    Raises MarketError if any item is not in the library.
    """
    import zipfile

    uuids = [u for u in dict.fromkeys(item_uuids or []) if u]
    if not uuids or len(uuids) > LIBRARY_ZIP_MAX_ITEMS or not all(_UUID_RE.match(u) for u in uuids):
        raise MarketError("Choose the downloaded items to put in the zip.")
    root = library_root().resolve()
    entries = []
    for item_uuid in uuids:
        folder = root / item_uuid
        manifest_path = folder / "manifest.json"
        if folder.is_symlink() or not manifest_path.is_file():
            raise MarketError("Download every item first; one of them is not in your Marketplace library.")
        prefix = _zip_folder_name(_read_json(manifest_path).get("title") or "", item_uuid)
        for name in sorted(_PUBLISHED_NAMES):
            path = folder / name
            if path.is_file() and not path.is_symlink():
                entries.append((path, f"{prefix}/{name}"))
    handle = tempfile.TemporaryFile(dir=root)
    with zipfile.ZipFile(handle, "w", allowZip64=True) as archive:
        for path, arcname in entries:
            method = zipfile.ZIP_STORED if path.name.endswith(_ZIP_STORED_SUFFIXES) else zipfile.ZIP_DEFLATED
            archive.write(path, arcname, compress_type=method)
    size = handle.tell()
    handle.seek(0)
    logger.info("Marketplace zip of %d item(s), %d files, %d bytes", len(uuids), len(entries), size)
    return handle, size


_LIBRARY_FILE_TYPES = {"report.pdf": "application/pdf", "preview.png": "image/png",
                       "definitions.json": "application/json", "landmarks.json": "application/json"}


def library_file(item_uuid: str, name: str):
    """(path, content type) of one file of a downloaded item, for the Downloaded tab."""
    if not _UUID_RE.match(item_uuid or "") or name not in _LIBRARY_FILE_TYPES:
        raise MarketError("Unknown file.")
    root = library_root().resolve()
    candidate = root / item_uuid / name
    if candidate.is_symlink() or candidate.parent.is_symlink():
        raise MarketError("This file is not in your Marketplace library.")
    path = candidate.resolve()
    if path.parent.parent != root or not path.is_file():
        raise MarketError("This file is not in your Marketplace library.")
    return path, _LIBRARY_FILE_TYPES[name]

