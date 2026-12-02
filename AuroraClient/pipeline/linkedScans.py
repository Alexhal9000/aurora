"""
Helpers for linked_to metadata groups used by batch filtering and edit replay.

Semantics (same as LinkScansView):
  - Main: linked_to equals its own name
  - Child: linked_to equals the main scan's name
  - Unlinked: field absent
"""
import json
import os

import nibabel as nib

from .atlas_paths import resolve_atlas_dir


def metadata_path(directory, scan_name):
    if scan_name == "atlas":
        return os.path.join(resolve_atlas_dir(directory), "atlas.json")
    return os.path.join(directory, "extracted", scan_name, f"{scan_name}.json")


def full_res_nifti_path(directory, scan_name):
    if scan_name == "atlas":
        return os.path.join(resolve_atlas_dir(directory), "atlas.nii.gz")
    return os.path.join(directory, "extracted", scan_name, f"{scan_name}.nii.gz")


def load_scan_metadata(directory, scan_name):
    path = metadata_path(directory, scan_name)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as jf:
            return json.load(jf)
    except (OSError, json.JSONDecodeError):
        return None


def is_linked_child(directory, scan_name):
    """True when linked_to is set and points at another scan (not self)."""
    metadata = load_scan_metadata(directory, scan_name)
    if not metadata:
        return False
    linked_to = metadata.get("linked_to")
    if not linked_to or not isinstance(linked_to, str):
        return False
    return linked_to != scan_name


def is_linked_main(directory, scan_name):
    metadata = load_scan_metadata(directory, scan_name)
    if not metadata:
        return False
    linked_to = metadata.get("linked_to")
    return isinstance(linked_to, str) and linked_to == scan_name


def filter_out_linked_children(directory, scan_names):
    """
    Batch discovery helper: keep unlinked scans and link mains; drop linked children.
    """
    if not directory or not scan_names:
        return list(scan_names or [])
    return [name for name in scan_names if not is_linked_child(directory, name)]


def read_full_res_dims(directory, scan_name):
    nifti_path = full_res_nifti_path(directory, scan_name)
    if not os.path.isfile(nifti_path):
        return None, f"NIfTI not found for {scan_name}"
    try:
        shape = nib.load(nifti_path).header.get_data_shape()
        return [int(v) for v in shape[:3]], None
    except Exception as e:
        return None, f"Failed to read dims for {scan_name}: {e}"


def get_link_group(directory, scan_name):
    """
    Resolve the link group for scan_name.

    Returns dict:
      {
        'main': str,
        'members': [str, ...],  # main first, then children sorted
        'children': [str, ...],
      }
    or None if the scan is unlinked / metadata missing.
    """
    metadata = load_scan_metadata(directory, scan_name)
    if not metadata:
        return None
    linked_to = metadata.get("linked_to")
    if not linked_to or not isinstance(linked_to, str):
        return None

    main = linked_to if linked_to != scan_name else scan_name
    extracted = os.path.join(directory, "extracted")
    members = set()
    if os.path.isdir(extracted):
        for name in os.listdir(extracted):
            if name == "project_settings.json" or not os.path.isdir(os.path.join(extracted, name)):
                continue
            meta = load_scan_metadata(directory, name)
            if not meta:
                continue
            lt = meta.get("linked_to")
            if lt == main:
                members.add(name)
    members.add(main)
    children = sorted(m for m in members if m != main)
    ordered = [main] + children
    if len(ordered) < 2:
        return None
    return {"main": main, "members": ordered, "children": children}


def latest_edit_stem(directory, scan_name):
    """
    Filename stem of a scan's latest edit ('<name>_edit_<n>_<suffix>'), or the scan name
    itself when it has no edits yet. Returns None when the latest edit is elastic, since
    elastic results are never part of linked replay.
    """
    import glob

    scan_dir = os.path.join(directory, "extracted", scan_name)
    edit_number = 0
    while glob.glob(os.path.join(scan_dir, f"{scan_name}_edit_{edit_number}_*.nii.gz")):
        edit_number += 1
    edit_number -= 1
    if edit_number < 0:
        return scan_name

    matches = [
        path for path in glob.glob(os.path.join(scan_dir, f"{scan_name}_edit_{edit_number}_*.nii.gz"))
        if not path.endswith(('.nii.mask.gz', '.nii.removal_mask.gz'))
        and not path.endswith(('_mask_temp.nii.gz', '_mask.nii.gz', '_inv.nii.gz', '_fwd.nii.gz'))
        and 'elastic' not in os.path.basename(path).lower()
    ]
    if not matches:
        return scan_name
    stem = os.path.basename(sorted(matches, key=lambda p: (len(os.path.basename(p)), os.path.basename(p)))[0]).replace('.nii.gz', '')
    if 'elastic' in stem.lower():
        return None
    return stem


def has_link_partners(directory, scan_name):
    """True when scan_name belongs to a link group with at least one other member."""
    try:
        return get_link_group(directory, scan_name) is not None
    except Exception:
        return False


def get_same_shape_siblings(directory, source_name, member_names=None):
    """
    Return members of the link group (excluding source) that share source's full-res dims.
    """
    group = get_link_group(directory, source_name)
    if not group:
        return [], None
    names = member_names if member_names is not None else group["members"]
    source_dims, err = read_full_res_dims(directory, source_name)
    if err:
        return [], err
    siblings = []
    for name in names:
        if name == source_name:
            continue
        dims, dim_err = read_full_res_dims(directory, name)
        if dim_err or dims != source_dims:
            continue
        siblings.append(name)
    return siblings, None


# ---------------------------------------------------------------------------
# Link channels: which member of one link group matches which member of another
# ---------------------------------------------------------------------------
#
# Tools that work across subjects channel by channel (the linked atlas channels of
# CreateAtlasView, build_linked_atlas_channels) need to know that subject A's Collagen
# scan goes with subject B's Collagen scan. That is the member's *link channel*, a short
# key that is the same for the same channel in every group:
#
#   - Children named <main><suffix> (the `_ch<k>` scans of a multichannel split) use that
#     suffix exactly, so suffix-named projects keep the keys (and the atlas channel names
#     atlas<suffix> / ReferenceAtlas<suffix>) they always had. The main has no key then.
#   - Otherwise the channel sits inside the names, as in
#     TissueMechanics_Aug26_9_Collagen_downsampled_isotropic linked to
#     TissueMechanics_Aug26_9_Nucleus_downsampled_isotropic: the names are split on '_',
#     the tokens shared by all members at the start and at the end are dropped, and what
#     is left in the middle is the key ('_Collagen', '_Nucleus'; the leading '_' keeps
#     channel names readable: atlas_Collagen, ReferenceAtlas_Collagen).
#   - No key (empty dict) when that does not give one non-empty, distinct key per member:
#     guessing a channel would average the wrong scans together.
#
# A key stored in the scan JSON (`link_channel`, written when the scans are linked by
# store_link_channels, or set by hand for names no rule can parse) always wins over the
# derived one.

LINK_CHANNEL_KEY = "link_channel"


def derive_group_channels(main, children):
    """
    {scan_name: channel key} for one link group, derived from the member names only,
    or {} when the names give no clean one-key-per-member parity (see block comment).
    """
    children = [c for c in (children or []) if isinstance(c, str) and c and c != main]
    if not main or not children:
        return {}

    # Suffix-named children (<main><suffix>): exactly the keys the atlas channels used before.
    suffix_keys = {
        child: child[len(main):]
        for child in children
        if child.startswith(main) and len(child) > len(main)
    }
    if suffix_keys:
        return suffix_keys

    # Channel inside the names: strip the '_' tokens common to every member at both ends.
    members = [main] + children
    tokens = {name: name.split("_") for name in members}
    shortest = min(len(t) for t in tokens.values())
    prefix = 0
    while prefix < shortest and len({t[prefix] for t in tokens.values()}) == 1:
        prefix += 1
    suffix = 0
    # Never let the common ending eat into the common start (both would then claim a token).
    while (prefix + suffix < shortest
           and len({t[len(t) - 1 - suffix] for t in tokens.values()}) == 1):
        suffix += 1

    keys = {}
    for name, parts in tokens.items():
        middle = parts[prefix:len(parts) - suffix]
        if not middle or not any(middle):
            return {}
        keys[name] = "_" + "_".join(middle)
    if len(set(keys.values())) != len(keys):
        return {}
    return keys


def link_channel_of(directory, scan_name, group=None):
    """
    The link channel key of a scan: its stored `link_channel` (set when linked, or by
    hand), else the key derived from its link group's names, else None (unlinked, or no
    clean parity). Pass `group` (get_link_group) when it is already at hand, to avoid
    re-reading every scan JSON of the project per member.
    """
    metadata = load_scan_metadata(directory, scan_name)
    if not metadata:
        return None
    stored = metadata.get(LINK_CHANNEL_KEY)
    if isinstance(stored, str) and stored.strip():
        return stored.strip()
    if group is None:
        group = get_link_group(directory, scan_name)
    if not group:
        return None
    return derive_group_channels(group["main"], group["children"]).get(scan_name)


def store_link_channels(directory, main):
    """
    Write the derived `link_channel` into each member JSON of `main`'s link group that has
    none yet, so the channel survives later renames and can be corrected by hand. Never
    overwrites a value that is already set. Returns the names written.

    Callers run it inside their own crash-safe transaction (LinkScansView), so the JSON
    writes are rolled back with the link if the request fails.
    """
    from .crashSafety import atomic_write_json

    group = get_link_group(directory, main)
    if not group:
        return []
    written = []
    for name, key in derive_group_channels(group["main"], group["children"]).items():
        metadata = load_scan_metadata(directory, name)
        if metadata is None:
            continue
        current = metadata.get(LINK_CHANNEL_KEY)
        if isinstance(current, str) and current.strip():
            continue  # stored or hand-set earlier: keep it
        metadata[LINK_CHANNEL_KEY] = key
        atomic_write_json(metadata_path(directory, name), metadata, indent=4)
        written.append(name)
    return written


# ---------------------------------------------------------------------------
# Linked edit provenance and sync checks (2026-11-30)
# ---------------------------------------------------------------------------
#
# Why this exists: a linked group stays correct only while every member's edit chain
# goes through the same geometry and voxel-removal steps. Replays used to target each
# sibling's *latest* edit and trusted it to match the operated scan's source edit. When
# the chains had diverged (an edit deleted on one member only, a replay that was skipped
# or failed), crop boxes, rotation geometry and rigid transforms written in the operated
# scan's voxel frame were applied to a different frame: the sibling got a silently wrong
# edit, and every later step (cleanup, elastic) built on it.
#
# Two pieces fix that:
#   1. Provenance. Every edit made by one linked operation (the operated scan's own edit
#      and each sibling's replayed edit) records the same `op_id` in its scan JSON under
#      `linked_edit_ops[<edit stem>]`. Deleting one of them can then delete the others.
#   2. A sync check before any replay: the target's working volume must have the same
#      full-resolution shape as the source's, and, when both sides carry provenance,
#      their last replayed edit must come from the same operation.
#
# Intensity-only edits (background offset, histogram match, N4, denoise, ...) are per
# channel by design and are never replayed, so they do not take part in the check.

import functools
import re
import uuid
from datetime import datetime, timezone

LINKED_EDIT_OPS_KEY = "linked_edit_ops"

# Edit kinds (the word after `_edit_<n>_`) that change geometry or remove voxels. These are
# the edits a linked group replays, so they must line up between members.
REPLAYED_EDIT_KINDS = frozenset({
    "rotated", "cropped", "sliced", "aligned", "scaled", "cleaned",
    "backremoved", "masked", "shell", "welded", "elastic",
})

_EDIT_FILE_RE = re.compile(r"_edit_(\d+)_([A-Za-z0-9]+)")
# Derived files that share an edit's number but are not the edit itself.
_NON_EDIT_SUFFIXES = (
    ".nii.mask.gz", ".nii.removal_mask.gz", "_mask_temp.nii.gz", "_mask.nii.gz",
    "_fwd.nii.gz", "_inv.nii.gz", ".backup.gz",
)


def _scan_dir(directory, scan_name):
    return os.path.join(directory, "extracted", scan_name)


def list_edit_stems(directory, scan_name):
    """
    Ordered edit stems ('<scan>_edit_<n>_<kind>') of a scan, oldest first. Volume edits
    are read from the full-resolution NIfTI names, preserved-mesh edits from PLY names.
    """
    scan_dir = _scan_dir(directory, scan_name)
    if not os.path.isdir(scan_dir):
        return []
    prefix = f"{scan_name}_edit_"
    by_number = {}
    for fname in os.listdir(scan_dir):
        if not fname.startswith(prefix):
            continue
        if fname.endswith(_NON_EDIT_SUFFIXES):
            continue
        if fname.endswith(".nii.gz"):
            stem = fname[:-len(".nii.gz")]
        elif fname.endswith(".ply"):
            stem = fname[:-len(".ply")]
        else:
            continue
        match = re.match(rf"^{re.escape(scan_name)}_edit_(\d+)_([A-Za-z0-9]+)$", stem)
        if not match:
            continue
        number = int(match.group(1))
        # Prefer the plain stem when several files share a number (e.g. landmarks variants).
        if number not in by_number or len(stem) < len(by_number[number]):
            by_number[number] = stem
    return [by_number[n] for n in sorted(by_number)]


def edit_number_and_kind(scan_name, stem):
    """(number, kind) of an edit stem; (-1, None) for the raw scan."""
    if not stem or stem == scan_name:
        return -1, None
    match = _EDIT_FILE_RE.search(stem[len(scan_name):] if stem.startswith(scan_name) else stem)
    if not match:
        return -1, None
    return int(match.group(1)), match.group(2)


def resolve_edit_stem(directory, scan_name, edit):
    """
    Normalise any way the UI or the engine names an edit to its full-resolution stem.

    Accepts None / '' / 'raw' (the raw scan), an edit number (int or digit string), or a
    file name / path / stem in lossy or full-resolution form. Returns the scan name for the
    raw scan, '<scan>_edit_<n>_<kind>' for an edit, or None when an edit number does not
    exist on disk.
    """
    if edit is None or edit == "" or edit == "raw":
        return scan_name
    if isinstance(edit, int) or (isinstance(edit, str) and edit.strip().isdigit()):
        number = int(edit)
        for stem in list_edit_stems(directory, scan_name):
            if edit_number_and_kind(scan_name, stem)[0] == number:
                return stem
        return None
    name = os.path.basename(str(edit))
    for ext in (".nii.mask.gz", ".nii.removal_mask.gz", ".nii.gz", ".ply"):
        if name.endswith(ext):
            name = name[:-len(ext)]
            break
    name = name.replace(f"{scan_name}_lossy", scan_name, 1)
    return name


def latest_edit_stem_any(directory, scan_name):
    """Newest edit stem of any kind (elastic included), or the scan name when unedited."""
    stems = list_edit_stems(directory, scan_name)
    return stems[-1] if stems else scan_name


def _volume_dims_for_stem(directory, scan_name, stem):
    """Full-resolution dims of an edit (or raw) volume, or None (mesh edit, missing, unreadable)."""
    path = os.path.join(_scan_dir(directory, scan_name), f"{stem}.nii.gz")
    if not os.path.isfile(path):
        return None
    try:
        return [int(v) for v in nib.load(path).header.get_data_shape()[:3]]
    except Exception:
        return None


def load_linked_edit_ops(metadata):
    ops = (metadata or {}).get(LINKED_EDIT_OPS_KEY)
    return ops if isinstance(ops, dict) else {}


def _last_replayed_edit(directory, scan_name, upto_stem, metadata=None):
    """
    The newest replayed-kind edit at or before `upto_stem`: (stem, op_id) or (None, None).
    op_id is None when that edit has no provenance (made before 2026-11-30).
    """
    upto_number, _ = edit_number_and_kind(scan_name, upto_stem)
    if metadata is None:
        metadata = load_scan_metadata(directory, scan_name) or {}
    ops = load_linked_edit_ops(metadata)
    for stem in reversed(list_edit_stems(directory, scan_name)):
        number, kind = edit_number_and_kind(scan_name, stem)
        if number > upto_number:
            continue
        if kind in REPLAYED_EDIT_KINDS:
            return stem, (ops.get(stem) or {}).get("op_id")
    return None, None


def _describe_stem(scan_name, stem):
    if not stem or stem == scan_name:
        return "raw scan"
    number, kind = edit_number_and_kind(scan_name, stem)
    return f"edit {number} ({kind})"


def check_linked_edit_in_sync(directory, source_name, source_edit, target_name, target_edit=None):
    """
    Can an edit made on `source_name` (working on `source_edit`) be replayed on
    `target_name` (working on `target_edit`, default its newest edit)?

    Returns None when it can, else a sentence saying why not. Checks, in order:
      - full-resolution shapes match (crop boxes, rotation centres, rigid canvases and
        removal masks are all expressed in the source's voxel grid);
      - when both scans carry provenance, their last replayed edit comes from the same
        linked operation (same shape is not proof: two crops can share a size).
    Scans without provenance (edits made before this check existed) get the shape check only.
    """
    source_stem = resolve_edit_stem(directory, source_name, source_edit)
    if target_edit is None:
        target_stem = latest_edit_stem_any(directory, target_name)
    else:
        target_stem = resolve_edit_stem(directory, target_name, target_edit)
    if source_stem is None or target_stem is None:
        return None  # nothing to compare; the view itself reports a missing edit

    hint = (f"Delete its edits back to the last step it shares with {source_name}, "
            f"then apply again.")

    source_dims = _volume_dims_for_stem(directory, source_name, source_stem)
    target_dims = _volume_dims_for_stem(directory, target_name, target_stem)
    if source_dims is not None and target_dims is not None and source_dims != target_dims:
        return (f"out of sync with {source_name}: its {_describe_stem(target_name, target_stem)} is "
                f"{'x'.join(map(str, target_dims))} voxels but {source_name} "
                f"{_describe_stem(source_name, source_stem)} is {'x'.join(map(str, source_dims))}. {hint}")

    src_replayed, src_op = _last_replayed_edit(directory, source_name, source_stem)
    tgt_replayed, tgt_op = _last_replayed_edit(directory, target_name, target_stem)
    if src_op and tgt_op and src_op != tgt_op:
        return (f"out of sync with {source_name}: its last geometry/removal step "
                f"({_describe_stem(target_name, tgt_replayed)}) did not come from the same operation as "
                f"{source_name} {_describe_stem(source_name, src_replayed)}. {hint}")
    # One side has a recorded step the other never received.
    if src_op and tgt_replayed is None:
        return (f"out of sync with {source_name}: it never received {source_name} "
                f"{_describe_stem(source_name, src_replayed)}. {hint}")
    if tgt_op and src_replayed is None:
        return (f"out of sync with {source_name}: it has {_describe_stem(target_name, tgt_replayed)} "
                f"that {source_name} does not have. {hint}")
    return None


def new_linked_op(source_name, source_edit_stem, tool):
    """Provenance record shared by every edit one linked operation writes."""
    return {
        "op_id": uuid.uuid4().hex,
        "source": source_name,
        "source_edit": source_edit_stem,
        "tool": tool,
    }


def record_linked_edit_op(directory, scan_name, edit_stem, op):
    """
    Store `op` as the provenance of `scan_name`'s edit `edit_stem` (scan JSON,
    `linked_edit_ops`). Stale entries for edits no longer on disk are dropped on the way.
    Never raises: provenance must not fail the edit it describes.
    """
    if not op or not op.get("op_id") or not edit_stem or edit_stem == scan_name:
        return False
    try:
        from .crashSafety import atomic_write_json
        path = metadata_path(directory, scan_name)
        metadata = load_scan_metadata(directory, scan_name)
        if metadata is None:
            return False
        existing = set(list_edit_stems(directory, scan_name))
        ops = {k: v for k, v in load_linked_edit_ops(metadata).items() if k in existing}
        entry = {k: op.get(k) for k in ("op_id", "source", "source_edit", "tool")}
        entry["recorded_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        ops[edit_stem] = entry
        metadata[LINKED_EDIT_OPS_KEY] = ops
        atomic_write_json(path, metadata, indent=4)
        return True
    except Exception as e:
        print(f"Warning: could not record linked edit provenance for {scan_name}/{edit_stem}: {e}")
        return False


def forget_linked_edit_op(metadata, edit_stem):
    """Drop one edit's provenance from an already-loaded metadata dict (caller saves)."""
    ops = load_linked_edit_ops(metadata)
    if edit_stem in ops:
        ops.pop(edit_stem, None)
        metadata[LINKED_EDIT_OPS_KEY] = ops
        return True
    return False


def linked_op_partners(directory, scan_name, edit_stem):
    """
    Other link-group members whose *newest* edit was written by the same linked operation
    as `scan_name`'s `edit_stem`: [(member, member_edit_stem), ...]. Only newest edits are
    returned because only the newest edit of a scan can be deleted.
    """
    metadata = load_scan_metadata(directory, scan_name) or {}
    op_id = (load_linked_edit_ops(metadata).get(edit_stem) or {}).get("op_id")
    if not op_id:
        return []
    group = get_link_group(directory, scan_name)
    if not group:
        return []
    partners = []
    for member in group["members"]:
        if member == scan_name:
            continue
        member_top = latest_edit_stem_any(directory, member)
        member_ops = load_linked_edit_ops(load_scan_metadata(directory, member) or {})
        if (member_ops.get(member_top) or {}).get("op_id") == op_id:
            partners.append((member, member_top))
    return partners


def linked_replay_view(func):
    """
    Decorator for single-scan edit views that linked replays call (crop, rotation, mesh
    slice, mask-out, ...). Place it *under* @crash_safe_view so the provenance write is
    part of the same transaction.

    Request fields (both optional, absent for unlinked scans):
      - linked_source: {"filename", "edit"}: the request replays an edit made on another
        group member. The target must be in sync with it, else 409 and nothing is written.
      - linked_op: {"op_id", "source", "source_edit", "tool"}: provenance to record on the
        edit this request creates (the operated scan sends it too).
    """
    from rest_framework import status as drf_status
    from rest_framework.response import Response

    @functools.wraps(func)
    def wrapper(self, request, *args, **kwargs):
        data = getattr(request, "data", {}) or {}
        directory = data.get("directory")
        filename = data.get("filename")
        linked_source = data.get("linked_source")
        if directory and filename and isinstance(linked_source, dict) and linked_source.get("filename"):
            reason = check_linked_edit_in_sync(
                directory, linked_source["filename"], linked_source.get("edit"),
                filename, data.get("edit"),
            )
            if reason:
                return Response({"error": reason, "linked_out_of_sync": True},
                                status=drf_status.HTTP_409_CONFLICT)
        op = data.get("linked_op")
        # Edits before the call: provenance goes only on an edit this request created (a
        # preview, or a cleanup that removed nothing, returns 200 without a new edit).
        stems_before = set(list_edit_stems(directory, filename)) if (directory and filename and isinstance(op, dict)) else set()
        response = func(self, request, *args, **kwargs)
        if (directory and filename and isinstance(op, dict)
                and getattr(response, "status_code", 500) < 400):
            new_stems = [stem for stem in list_edit_stems(directory, filename) if stem not in stems_before]
            # A masked edit inserted before an elastic renumbers the elastic too, so two
            # stems are new: take the one of the op's tool; otherwise only an unambiguous one.
            of_tool = [stem for stem in new_stems if edit_number_and_kind(filename, stem)[1] == op.get("tool")]
            chosen = of_tool[-1] if of_tool else (new_stems[0] if len(new_stems) == 1 else None)
            if chosen:
                record_linked_edit_op(directory, filename, chosen, op)
        return response

    return wrapper


def linked_op_for_edit(directory, scan_name, edit_stem, tool):
    """
    For an edit a batch tool just wrote on a link main (or any operated member):
    (op, source_stem). `op` is the edit's recorded provenance, created and recorded now
    when it has none, to be shared with the copies its siblings receive. `source_stem`
    is the edit the tool read (the one before `edit_stem`, or the raw scan), which is
    what each sibling's newest edit must match (check_linked_edit_in_sync).
    """
    stems = list_edit_stems(directory, scan_name)
    if edit_stem not in stems:
        return None, latest_edit_stem_any(directory, scan_name)
    position = stems.index(edit_stem)
    source_stem = stems[position - 1] if position > 0 else scan_name
    recorded = load_linked_edit_ops(load_scan_metadata(directory, scan_name) or {}).get(edit_stem)
    if recorded and recorded.get("op_id"):
        return recorded, source_stem
    op = new_linked_op(scan_name, edit_stem, tool)
    record_linked_edit_op(directory, scan_name, edit_stem, op)
    return op, source_stem
