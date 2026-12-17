"""Marketplace link of a subject: what stays tied to the online item (beta, 2026-12-09).

An atlas added to a project with "Download and add to current project"
(marketProjectImport.py) keeps a ``market_link`` record in its ``<scan>.json``. It names
the online collection and items the scan and its landmark sets came from (for the
Scientific Report's attribution and for "View on Marketplace", where the landmark
definitions live), and it fixes two things on that scan, because they are the published
ones and must stay comparable with every other download of the same atlas:

  * its threshold (the one published with the atlas, in the scan's stored grey levels);
  * its landmarks in the schemes that came with it (other subjects of the project use
    those schemes freely; only the linked atlas's own sets are fixed).

    "market_link": {
        "format": 1,
        "lab_origin": "https://...",              # where the item lives
        "collection": "<uuid>", "collection_title": "...",
        "atlas_item": "<uuid>", "atlas_title": "...", "atlas_version": 1,
        "atlas_sha256": "<sha256 of the published atlas.nii.gz>",
        "licence": "CC-BY-4.0", "licence_label": "CC BY 4.0", "doi": "10.xxxx/...",
        "uploader": {"name": "...", "institution": "..."},
        "published_at": "...", "imported_at": "...",
        "scaling_factor": 2,                      # extraction scaling chosen at import
        "landmark_shift_mm": 0.0175,              # see marketProjectImport.pooling_shift_mm
        "threshold": {"marketplace": 4034.0, "stored": 4034, "locked": true},
        "schemes": [                              # one per landmark set that came along
            {"scheme": "main" | "<id>", "name": "...", "item": "<uuid>", "title": "...",
             "version": 1, "num_landmarks": 748, "has_definitions": true,
             "source_scheme": {"id": "...", "name": "..."} | null, "locked": true}
        ]
    }

This module only reads the record. The user-facing writers ask it before they change a
threshold or a landmark set (views.OverwriteThresholdView, SaveThresholdValuesView,
ApplyThresholdView; the landmark editor save, snap, upload, random / smart landmarking and
landmark transfer). Tools that make a new edit (crop, mask, alignment, ...) are not
blocked: they carry the landmarks forward exactly as for any other scan.
"""

from __future__ import annotations

import json
import os
from typing import List, Optional

MARKET_LINK_KEY = "market_link"

THRESHOLD_LOCKED_MESSAGE = "This atlas comes from the Marketplace: its threshold is fixed."
LANDMARKS_LOCKED_MESSAGE = "This atlas comes from the Marketplace: its landmarks in this scheme are fixed."


def link_of(metadata) -> Optional[dict]:
    """The subject's Marketplace link record, or None."""
    link = metadata.get(MARKET_LINK_KEY) if isinstance(metadata, dict) else None
    return link if isinstance(link, dict) and link.get("collection") else None


def threshold_locked(metadata) -> bool:
    link = link_of(metadata)
    threshold = link.get("threshold") if link else None
    return bool(isinstance(threshold, dict) and threshold.get("locked"))


def locked_scheme_ids(metadata) -> List[str]:
    """Scheme ids (project ids, 'main' included) whose landmarks are fixed on this subject."""
    link = link_of(metadata)
    out = []
    for entry in (link.get("schemes") if link else None) or []:
        if isinstance(entry, dict) and entry.get("locked") and isinstance(entry.get("scheme"), str):
            out.append(entry["scheme"])
    return out


def landmarks_locked(metadata, scheme_id) -> bool:
    return (scheme_id or "main") in locked_scheme_ids(metadata)


def _subject_metadata(directory, subject) -> dict:
    """``extracted/<subject>/<subject>.json`` ({} when missing; the atlas folder and
    ReferenceAtlas builds are never Marketplace-linked subjects)."""
    if not directory or not subject or subject == "atlas":
        return {}
    path = os.path.join(directory, "extracted", subject, f"{subject}.json")
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def subject_threshold_lock(directory, subject) -> Optional[str]:
    """Message to show when ``subject``'s threshold may not be changed, else None."""
    return THRESHOLD_LOCKED_MESSAGE if threshold_locked(_subject_metadata(directory, subject)) else None


def subject_landmark_lock(directory, subject, scheme_id) -> Optional[str]:
    """Message to show when ``subject``'s landmarks in ``scheme_id`` may not be changed, else None."""
    return LANDMARKS_LOCKED_MESSAGE if landmarks_locked(_subject_metadata(directory, subject), scheme_id) else None


def subjects_locking_scheme(directory, scheme_id) -> List[str]:
    """Subjects of the project whose Marketplace link fixes ``scheme_id``."""
    extracted = os.path.join(directory or "", "extracted")
    if not os.path.isdir(extracted):
        return []
    out = []
    for name in sorted(os.listdir(extracted)):
        if name.startswith(".") or not os.path.isdir(os.path.join(extracted, name)):
            continue
        if landmarks_locked(_subject_metadata(directory, name), scheme_id):
            out.append(name)
    return out


def locked_response(message):
    """409 with the lock message (same shape as the other tool refusals: {'error': ...})."""
    from rest_framework import status
    from rest_framework.response import Response
    return Response({"error": message, "message": message, "code": "market_link_locked"},
                    status=status.HTTP_409_CONFLICT)


# ---------------------------------------------------------------------------
# Refusals before any transaction (crashSafety.crash_safe_view ``precheck``)
# ---------------------------------------------------------------------------
# A locked call changes nothing, so it must not open the subject's transaction either:
# otherwise the refusal is logged as "failed ... rolling back" and the subject's small
# files are rewritten with the same bytes. The views keep their own checks as well.

def threshold_lock_precheck(key="filename"):
    """``precheck`` for a threshold writer whose subject is ``request.data[key]``."""
    def check(request):
        data = getattr(request, "data", None) or {}
        message = subject_threshold_lock(data.get("directory"), data.get(key))
        return locked_response(message) if message else None
    return check


def landmark_lock_precheck(key="filename"):
    """``precheck`` for a landmark writer of the request's scheme (resolve_request_scheme)."""
    def check(request):
        from .landmarkSchemes import LandmarkSchemeError, resolve_request_scheme
        data = getattr(request, "data", None) or {}
        directory = data.get("directory")
        try:
            scheme_id = resolve_request_scheme(request, directory)
        except LandmarkSchemeError:
            return None                     # the view answers the bad scheme itself
        message = subject_landmark_lock(directory, data.get(key), scheme_id)
        return locked_response(message) if message else None
    return check


# ---------------------------------------------------------------------------
# The atlas file the import placed in the project root
# ---------------------------------------------------------------------------

def remove_placed_atlas(directory, subject, atlas_sha256) -> bool:
    """After a linked subject's extracted folder was deleted, remove the ``<subject>.nii.gz``
    that "Download and add to current project" placed in the project root, so it does not
    come back as an unlinked, unlocked scan. Only a regular file whose SHA-256 is still the
    published atlas's is removed (a file the person replaced is kept). Returns True if removed.
    """
    import hashlib
    import logging

    path = os.path.join(directory or "", f"{subject}.nii.gz")
    if not atlas_sha256 or not os.path.isfile(path) or os.path.islink(path):
        return False
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    log = logging.getLogger(__name__)
    if digest.hexdigest() != atlas_sha256:
        log.info("Marketplace atlas %s deleted; %s kept (it is not the published file)", subject, path)
        return False
    os.remove(path)
    log.info("Marketplace atlas %s deleted; removed its placed file %s", subject, path)
    print(f"Marketplace atlas {subject}: removed the placed file {os.path.basename(path)}")
    return True
