import os
import json
import shutil
import threading
# Crash-safe protocol (atomic writes, read-only mask loads, subject transactions): see crashSafety.py.
from .crashSafety import (
    atomic_write_json,
    atomic_copy,
    tracked_remove,
    tracked_rename,
)

# Subject name used after promoting population atlas into extracted/ as the project reference.
REFERENCE_ATLAS_SUBJECT = "ReferenceAtlas"

# Hidden folder inside the atlas folder holding its linked channels (atlas<suffix>.*),
# built by views.build_linked_atlas_channels. Hidden so the atlas file list and the
# atlas-prefixed renames of promotion leave it alone; promote_linked_atlas_channels
# turns each channel into its own linked subject.
LINKED_ATLAS_CHANNELS_DIRNAME = ".linked_channels"


def elastic_target_reason(metadata, reference):
    """
    Why a subject's elastic warps cannot be used with the current project reference,
    or None when they can.

    A subject's `_elastic_fwd` / `_elastic_inv` warps map between the subject and the
    reference it was registered to (`elastic_to`). When the project reference changes
    (another scan chosen, or the population atlas promoted to ReferenceAtlas), the old
    warps still point at the old reference: tools that carry something from the current
    reference to the subjects through those warps (mask propagation, landmark transfer,
    smart landmarking, registered cleanup) must skip such subjects with this reason
    instead of failing obscurely or, worse, silently using the wrong frame. A legacy
    `elastic_to == 'atlas'` is the promoted atlas under its pre-promotion name, so it
    counts as ReferenceAtlas. Subjects without an elastic registration return None (the
    caller decides what "not registered" means for it).
    """
    elastic_to = (metadata or {}).get('elastic_to')
    if not elastic_to or elastic_to in ('none', 'unknown') or not reference:
        return None
    current = {reference} | ({'atlas'} if reference == REFERENCE_ATLAS_SUBJECT else set())
    if elastic_to in current:
        return None
    return f'registered to {elastic_to}, not to the current reference {reference}'


def resolve_atlas_dir(directory):
    """Filesystem path to the population atlas folder (top-level only)."""
    return os.path.join(directory, "atlas")


def atlas_sub_path(directory):
    """Relative path segment for the population atlas (not promoted reference)."""
    return "atlas"


def legacy_atlas_dir(directory):
    """Top-level atlas folder used when creating a new atlas."""
    return os.path.join(directory, "atlas")


def reference_atlas_dir(directory):
    """Filesystem path to promoted atlas living in extracted/ as a normal subject."""
    return os.path.join(directory, "extracted", REFERENCE_ATLAS_SUBJECT)


def is_reference_atlas_promoted(directory):
    return os.path.isdir(reference_atlas_dir(directory))


def atlas_filename_to_reference_atlas(filename):
    """Map atlas-prefixed filenames to ReferenceAtlas-prefixed names."""
    if filename == "atlas.json":
        return f"{REFERENCE_ATLAS_SUBJECT}.json"
    if filename.startswith("atlas_"):
        return REFERENCE_ATLAS_SUBJECT + filename[5:]
    if filename.startswith("atlas."):
        return REFERENCE_ATLAS_SUBJECT + filename[5:]
    return filename


def replace_atlas_token_in_string(value):
    """Replace atlas subject tokens inside metadata strings."""
    if not isinstance(value, str):
        return value
    if value == "atlas":
        return REFERENCE_ATLAS_SUBJECT
    if value.startswith("atlas_"):
        return REFERENCE_ATLAS_SUBJECT + value[5:]
    if value.startswith("atlas."):
        return REFERENCE_ATLAS_SUBJECT + value[5:]
    return value


def deep_replace_atlas_tokens(obj):
    if isinstance(obj, dict):
        return {k: deep_replace_atlas_tokens(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [deep_replace_atlas_tokens(v) for v in obj]
    if isinstance(obj, str):
        return replace_atlas_token_in_string(obj)
    return obj


def rename_atlas_files_in_folder(folder_path):
    """Rename atlas-prefixed files in folder to ReferenceAtlas-prefixed names."""
    renames = []
    for entry in os.listdir(folder_path):
        old_path = os.path.join(folder_path, entry)
        if not os.path.isfile(old_path):
            continue
        new_name = atlas_filename_to_reference_atlas(entry)
        if new_name == entry:
            continue
        new_path = os.path.join(folder_path, new_name)
        if os.path.exists(new_path):
            raise FileExistsError(f"Cannot rename {entry} to {new_name}: destination exists")
        renames.append((old_path, new_path))
    for old_path, new_path in renames:
        # CRASH-SAFE PROTOCOL: undoable inside the caller's transaction (rule 3).
        tracked_rename(old_path, new_path)


def read_selected_reference(directory):
    """Return selected_reference from extracted/project_settings.json, or ''."""
    project_settings_path = os.path.join(directory, "extracted", "project_settings.json")
    if not os.path.exists(project_settings_path):
        return ""
    try:
        with open(project_settings_path, "r") as f:
            settings = json.load(f)
    except (json.JSONDecodeError, OSError):
        return ""
    value = settings.get("selected_reference", "")
    return value if isinstance(value, str) else ""


# CRASH-SAFE PROTOCOL (see pipeline/crashSafety.py): every file this writes goes through
# an atomic_* helper, so a crash never leaves a half-written file. Subject data written
# here is covered by the transaction that the calling view or batch loop opens. Adding a
# new derivative file? Use an atomic_* helper and keep it inside that transaction.
def update_json_metadata_files(folder_path, previous_reference=None):
    """Rewrite JSON metadata after file renames (edits lists, name field, etc.).

    When promoting, ``previous_reference`` is the project reference that was
    active before the atlas became ReferenceAtlas (for Scientific Report).
    """
    for entry in os.listdir(folder_path):
        if not entry.endswith(".json"):
            continue
        json_path = os.path.join(folder_path, entry)
        try:
            with open(json_path, "r") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue
        data = deep_replace_atlas_tokens(data)
        if entry == f"{REFERENCE_ATLAS_SUBJECT}.json":
            data["name"] = REFERENCE_ATLAS_SUBJECT
            data["reference"] = True
            data["promoted_from_atlas"] = True
            # Record once; keep existing value on idempotent re-finalize.
            existing_previous = data.get("previous_reference")
            if (
                not existing_previous
                and previous_reference
                and previous_reference != REFERENCE_ATLAS_SUBJECT
            ):
                data["previous_reference"] = previous_reference
        atomic_write_json(json_path, data, indent=4)


def write_project_reference(directory, reference_name):
    """Persist selected_reference in extracted/project_settings.json."""
    from .coordinateFrames import load_project_settings, save_project_settings

    settings = load_project_settings(directory)
    settings["selected_reference"] = reference_name
    return save_project_settings(directory, settings)


def delete_stale_average_files(folder_path):
    """Remove intermediate atlas build artifacts (filenames containing 'average')."""
    removed = []
    for entry in os.listdir(folder_path):
        if "average" not in entry.lower():
            continue
        path = os.path.join(folder_path, entry)
        if os.path.isfile(path):
            tracked_remove(path)  # CRASH-SAFE PROTOCOL: undoable inside a transaction
            removed.append(entry)
    return removed


# CRASH-SAFE PROTOCOL (see pipeline/crashSafety.py): every file this writes goes through
# an atomic_* helper, so a crash never leaves a half-written file. Subject data written
# here is covered by the transaction that the calling view or batch loop opens. Adding a
# new derivative file? Use an atomic_* helper and keep it inside that transaction.
def copy_reference_atlas_nifti_to_project_root(directory, subject_dir=None):
    """
    Copy ReferenceAtlas.nii.gz to the project root so the file browser can pair
    root-level raw NIfTI with extracted/ReferenceAtlas/ (raw + extracted available).
    """
    subject_dir = subject_dir or reference_atlas_dir(directory)
    src = os.path.join(subject_dir, f"{REFERENCE_ATLAS_SUBJECT}.nii.gz")
    dst = os.path.join(directory, f"{REFERENCE_ATLAS_SUBJECT}.nii.gz")
    if not os.path.isfile(src):
        raise FileNotFoundError(
            f"{REFERENCE_ATLAS_SUBJECT}.nii.gz not found in {subject_dir}"
        )
    atomic_copy(src, dst)
    return dst


# CRASH-SAFE PROTOCOL (see pipeline/crashSafety.py): files are moved with tracked_rename
# and JSON written with atomic_write_json, like the rest of the promotion.
def promote_linked_atlas_channels(directory, subject_dir=None):
    """
    Turn the promoted atlas's linked channels into linked extracted subjects.

    Each ``<subject_dir>/.linked_channels/atlas<suffix>.*`` channel becomes
    ``extracted/ReferenceAtlas<suffix>/ReferenceAtlas<suffix>.*`` with
    ``linked_to = ReferenceAtlas`` (and ``promoted_from_atlas``), plus the root-level
    NIfTI the file browser pairs with it, like ReferenceAtlas itself. ReferenceAtlas
    becomes the main of that link group. Nothing happens when there are no channels,
    so re-finalizing an already promoted atlas is safe. Returns the created names.
    """
    subject_dir = subject_dir or reference_atlas_dir(directory)
    channels_dir = os.path.join(subject_dir, LINKED_ATLAS_CHANNELS_DIRNAME)
    if not os.path.isdir(channels_dir):
        return []
    entries = sorted(os.listdir(channels_dir))
    created = []
    for entry in entries:
        if not entry.endswith(".json") or not entry.startswith("atlas"):
            continue
        old_name = entry[:-len(".json")]
        suffix = old_name[len("atlas"):]
        if not suffix:
            continue
        new_name = REFERENCE_ATLAS_SUBJECT + suffix
        dst_dir = os.path.join(directory, "extracted", new_name)
        if os.path.exists(dst_dir):
            raise FileExistsError(f"Cannot promote linked atlas channel {old_name}: {new_name} already exists")
        os.makedirs(dst_dir)
        for name in entries:
            # Files of this channel only: atlas_ch1.json / .nii.gz / _lossy.nii.gz, not atlas_ch10.*
            if not name.startswith(old_name) or name[len(old_name):len(old_name) + 1] not in (".", "_"):
                continue
            tracked_rename(os.path.join(channels_dir, name), os.path.join(dst_dir, new_name + name[len(old_name):]))
        json_path = os.path.join(dst_dir, f"{new_name}.json")
        with open(json_path, "r") as f:
            data = json.load(f)
        data = deep_replace_atlas_tokens(data)
        data["name"] = new_name
        data["linked_to"] = REFERENCE_ATLAS_SUBJECT
        data["promoted_from_atlas"] = True
        atomic_write_json(json_path, data, indent=4)
        atomic_copy(os.path.join(dst_dir, f"{new_name}.nii.gz"), os.path.join(directory, f"{new_name}.nii.gz"))
        created.append(new_name)
    try:
        os.rmdir(channels_dir)
    except OSError:
        pass  # something unexpected left inside: keep it rather than delete it
    if created:
        main_json = os.path.join(subject_dir, f"{REFERENCE_ATLAS_SUBJECT}.json")
        with open(main_json, "r") as f:
            data = json.load(f)
        data["linked_to"] = REFERENCE_ATLAS_SUBJECT
        data["atlas_linked_channels"] = created
        atomic_write_json(main_json, data, indent=4)
    print(f"Promoted linked atlas channels: {created}")
    return created


def finalize_promoted_reference_atlas(directory):
    """
    Run post-move steps: rename leftovers, drop stale averages, refresh JSON,
    copy root pairing NIfTI, and persist selected_reference.

    Captures the prior selected_reference into ReferenceAtlas.json as
    ``previous_reference`` before overwriting project settings.
    """
    dst_dir = reference_atlas_dir(directory)
    if not os.path.isdir(dst_dir):
        raise FileNotFoundError(f"Promoted subject folder not found: {dst_dir}")

    previous_reference = read_selected_reference(directory)

    rename_atlas_files_in_folder(dst_dir)
    removed_averages = delete_stale_average_files(dst_dir)
    update_json_metadata_files(dst_dir, previous_reference=previous_reference)
    root_nifti_path = copy_reference_atlas_nifti_to_project_root(directory, dst_dir)
    promote_linked_atlas_channels(directory, dst_dir)
    project_settings_path = write_project_reference(directory, REFERENCE_ATLAS_SUBJECT)

    stored_previous = None
    meta_path = os.path.join(dst_dir, f"{REFERENCE_ATLAS_SUBJECT}.json")
    if os.path.isfile(meta_path):
        try:
            with open(meta_path, "r") as f:
                meta = json.load(f)
            value = meta.get("previous_reference")
            if isinstance(value, str) and value and value != REFERENCE_ATLAS_SUBJECT:
                stored_previous = value
        except (json.JSONDecodeError, OSError):
            pass

    return {
        "subject_dir": dst_dir,
        "removed_average_files": removed_averages,
        "root_nifti_path": root_nifti_path,
        "project_settings_path": project_settings_path,
        "previous_reference": stored_previous,
    }


# ---------------------------------------------------------------------------
# Deleting the promoted ReferenceAtlas: demote it back to the population atlas
# ---------------------------------------------------------------------------
# Deleting extracted/ReferenceAtlas (its RAW, once every edit is gone) undoes the
# promotion instead of losing the atlas:
#
#   * "demote" (no atlas/ folder exists): the folder goes back to <project>/atlas/ with
#     atlas-prefixed names, its linked channels back into atlas/.linked_channels/, the
#     root pairing copies (ReferenceAtlas*.nii.gz) are removed, and the project reference
#     returns to the one the promotion replaced (ReferenceAtlas.json previous_reference).
#     Deleting the atlas afterwards (its RAW) removes it for real.
#   * "delete" (a newer atlas/ already exists, e.g. Create Atlas ran again after the
#     promotion): there is no free slot to demote into, so ReferenceAtlas, its linked
#     channels and the root copies are deleted; the reference is restored the same way.
#
# Subjects registered to ReferenceAtlas keep their warps (elastic_to = ReferenceAtlas);
# once the reference changes they get the usual "registered to another reference"
# marker (elastic_target_reason), and they become current again if the atlas is
# promoted back.
#
# CRASH-SAFE PROTOCOL (see pipeline/crashSafety.py): this moves whole subject folders, so
# it runs outside any subject transaction (the calling view commits its edit deletes
# first). It writes an intent file before touching anything, then does only idempotent
# steps (atomic folder/file renames, atomic_write_json, remove_subject_folder), so
# resume_reference_atlas_removal (called on project recovery and before every new removal)
# can always finish an interrupted run. The intent file is removed last.

ATLAS_REMOVAL_INTENT = ".aurora_atlas_removal.json"
ATLAS_DEMOTION_STAGING_DIRNAME = ".aurora_atlas_demotion"

# One removal (or resume) at a time in this engine: project recovery can run on another
# request thread while a removal is in progress, and must not replay its intent alongside.
_REMOVAL_LOCK = threading.RLock()

# Keys promotion adds to the atlas JSON (update_json_metadata_files and
# promote_linked_atlas_channels), plus the link-group keys a promoted subject can gain
# afterwards (linkedScans: link_channel, linked_edit_ops, elastic_from_linked). A freshly
# built atlas carries none of them (CreateAtlasView / _build_one_linked_atlas_channel pop
# them), so neither does a demoted one.
_PROMOTION_ONLY_KEYS = ("reference", "promoted_from_atlas", "previous_reference", "linked_to",
                        "link_channel", "linked_edit_ops", "elastic_from_linked")


class ReferenceAtlasRemovalError(Exception):
    """The ReferenceAtlas cannot be removed yet; the message says why (shown to the user)."""


def reference_atlas_name_to_atlas(value):
    """Inverse of replace_atlas_token_in_string for ReferenceAtlas-prefixed tokens."""
    if not isinstance(value, str):
        return value
    if value == REFERENCE_ATLAS_SUBJECT:
        return "atlas"
    if value.startswith(REFERENCE_ATLAS_SUBJECT + "_") or value.startswith(REFERENCE_ATLAS_SUBJECT + "."):
        return "atlas" + value[len(REFERENCE_ATLAS_SUBJECT):]
    return value


def deep_replace_reference_atlas_tokens(obj):
    """Inverse of deep_replace_atlas_tokens (demotion)."""
    if isinstance(obj, dict):
        return {k: deep_replace_reference_atlas_tokens(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [deep_replace_reference_atlas_tokens(v) for v in obj]
    return reference_atlas_name_to_atlas(obj)


def _read_json_quietly(path):
    try:
        with open(path, "r") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _folder_has_edits(folder, name):
    """True when <folder> still holds edit files of <name> (<name>[_lossy]_edit_<n>_...)."""
    import re
    if not os.path.isdir(folder):
        return False
    edit_re = re.compile(rf"^{re.escape(name)}(?:_lossy)?_edit_\d+_")
    return any(edit_re.match(entry) for entry in os.listdir(folder))


def reference_atlas_channel_names(directory):
    """
    The promoted atlas's linked channel subjects (extracted/ReferenceAtlas<suffix>/ made by
    promote_linked_atlas_channels): linked to ReferenceAtlas and marked promoted_from_atlas.
    """
    extracted = os.path.join(directory, "extracted")
    if not os.path.isdir(extracted):
        return []
    names = []
    for name in sorted(os.listdir(extracted)):
        if name == REFERENCE_ATLAS_SUBJECT or not name.startswith(REFERENCE_ATLAS_SUBJECT):
            continue
        meta = _read_json_quietly(os.path.join(extracted, name, f"{name}.json"))
        if meta and meta.get("linked_to") == REFERENCE_ATLAS_SUBJECT and meta.get("promoted_from_atlas") is True:
            names.append(name)
    return names


def plan_reference_atlas_removal(directory):
    """
    What deleting the promoted ReferenceAtlas would do, without changing anything.

    Returns {'mode': 'demote' | 'delete', 'channels', 'previous_reference',
    'restore_reference', 'reference_changes', 'notes'}. Raises ReferenceAtlasRemovalError
    when it cannot run yet (edits left, a tool working on it).
    """
    from .crashSafety import is_subject_active, TXN_DIRNAME

    src_dir = reference_atlas_dir(directory)
    if not os.path.isdir(src_dir):
        raise ReferenceAtlasRemovalError(f"No {REFERENCE_ATLAS_SUBJECT} in this project.")
    channels = reference_atlas_channel_names(directory)
    for name in [REFERENCE_ATLAS_SUBJECT] + channels:
        folder = os.path.join(directory, "extracted", name)
        if _folder_has_edits(folder, name):
            raise ReferenceAtlasRemovalError(
                f"{name} still has edits. Delete them first, then the RAW scan."
            )
        if is_subject_active(folder) or os.path.isdir(os.path.join(folder, TXN_DIRNAME)):
            raise ReferenceAtlasRemovalError(
                f"{name} is being changed by another tool right now. Try again when it has finished."
            )

    meta = _read_json_quietly(os.path.join(src_dir, f"{REFERENCE_ATLAS_SUBJECT}.json")) or {}
    previous = meta.get("previous_reference")
    previous = previous if isinstance(previous, str) and previous and previous != REFERENCE_ATLAS_SUBJECT else ""
    notes = []
    current_reference = read_selected_reference(directory)
    reference_changes = current_reference == REFERENCE_ATLAS_SUBJECT
    if not reference_changes:
        # The user chose another reference after the promotion: keep their choice.
        restore = current_reference
    elif previous and os.path.isfile(os.path.join(directory, "extracted", previous, f"{previous}.json")):
        restore = previous
    else:
        restore = ""
        if previous:
            notes.append(f"The reference before the promotion ({previous}) is no longer extracted, "
                         "so the project has no reference now: choose one.")
        else:
            notes.append("The project had no reference before the promotion, so it has none now: choose one.")

    mode = "delete" if os.path.exists(resolve_atlas_dir(directory)) else "demote"
    if mode == "delete":
        notes.insert(0, "Another atlas already exists, so ReferenceAtlas was deleted instead of "
                        "returning to the atlas.")
    return {
        "mode": mode,
        "channels": channels,
        "previous_reference": previous,
        "restore_reference": restore,
        "reference_changes": reference_changes,
        "notes": notes,
    }


def remove_reference_atlas(directory):
    """
    Delete the promoted ReferenceAtlas as planned by plan_reference_atlas_removal
    (demote it back to atlas/, or delete it when atlas/ is taken) and restore the
    project reference. Returns the plan plus 'message'.
    """
    with _REMOVAL_LOCK:
        # Finish an interrupted earlier run first: its intent describes a different state.
        resume_reference_atlas_removal(directory)
        plan = plan_reference_atlas_removal(directory)
        intent = dict(plan)
        intent["version"] = 1
        atomic_write_json(os.path.join(directory, ATLAS_REMOVAL_INTENT), intent, indent=4)
        _run_reference_atlas_removal(directory, intent)

    if plan["mode"] == "demote":
        message = f"{REFERENCE_ATLAS_SUBJECT} is the atlas again"
    else:
        message = f"{REFERENCE_ATLAS_SUBJECT} deleted"
    if plan["reference_changes"] and plan["restore_reference"]:
        message += f"; the project reference is {plan['restore_reference']} again"
    message += "."
    if plan["notes"]:
        message += " " + " ".join(plan["notes"])
    plan["message"] = message
    print(f"\033[91m{message}\033[0m")
    return plan


def resume_reference_atlas_removal(directory):
    """
    Finish a ReferenceAtlas removal cut short by a crash (its intent file is still there).
    Safe to call at any time; returns True when there was one to finish.
    """
    intent_path = os.path.join(directory, ATLAS_REMOVAL_INTENT)
    if not os.path.isfile(intent_path):
        return False
    with _REMOVAL_LOCK:
        if not os.path.isfile(intent_path):
            return False
        intent = _read_json_quietly(intent_path)
        if not intent or intent.get("mode") not in ("demote", "delete"):
            print(f"[crash-safe] unreadable {intent_path}; leaving it for manual inspection")
            return False
        print(f"[crash-safe] finishing the interrupted {REFERENCE_ATLAS_SUBJECT} removal ({intent['mode']})")
        _run_reference_atlas_removal(directory, intent)
        return True


def _run_reference_atlas_removal(directory, intent):
    """Idempotent steps of a removal; every step checks what is already done."""
    from .crashSafety import remove_subject_folder, fsync_dir

    extracted = os.path.join(directory, "extracted")
    src_dir = reference_atlas_dir(directory)
    channels = [c for c in intent.get("channels") or [] if isinstance(c, str) and c.startswith(REFERENCE_ATLAS_SUBJECT)]

    if intent["mode"] == "demote":
        staging = os.path.join(directory, ATLAS_DEMOTION_STAGING_DIRNAME)
        atlas_dir = resolve_atlas_dir(directory)
        if os.path.isdir(src_dir) and not os.path.exists(staging) and os.path.exists(atlas_dir):
            # Nothing moved yet, but an atlas/ folder appeared since the plan: stop cleanly.
            os.remove(os.path.join(directory, ATLAS_REMOVAL_INTENT))
            raise ReferenceAtlasRemovalError(
                "An atlas was created meanwhile, so ReferenceAtlas cannot return to the atlas. "
                "Delete it again to remove it.")
        if os.path.isdir(staging) and os.path.exists(atlas_dir):
            raise ReferenceAtlasRemovalError(
                f"Cannot finish returning ReferenceAtlas to the atlas: both {staging} and {atlas_dir} "
                "exist. Move one of them out of the project, then reopen it.")
        # 1. extracted/ReferenceAtlas -> staging (one atomic rename). ReferenceAtlas is no
        #    longer a subject from here on.
        if os.path.isdir(src_dir) and not os.path.exists(staging) and not os.path.exists(atlas_dir):
            os.replace(src_dir, staging)
            fsync_dir(extracted)
        if os.path.isdir(staging):
            # 2. ReferenceAtlas* -> atlas* file names (top-level files only, like promotion).
            for entry in os.listdir(staging):
                path = os.path.join(staging, entry)
                new_name = reference_atlas_name_to_atlas(entry)
                if new_name == entry or not os.path.isfile(path):
                    continue
                if os.path.exists(os.path.join(staging, new_name)):
                    raise FileExistsError(f"Cannot rename {entry} back to {new_name}: destination exists")
                os.replace(path, os.path.join(staging, new_name))
            # 3. Linked channels back into .linked_channels/ under atlas<suffix> names.
            channels_dir = os.path.join(staging, LINKED_ATLAS_CHANNELS_DIRNAME)
            for name in channels:
                channel_dir = os.path.join(extracted, name)
                if os.path.isdir(channel_dir):
                    os.makedirs(channels_dir, exist_ok=True)
                    for entry in os.listdir(channel_dir):
                        # Files of this channel only: ReferenceAtlas_ch1.json / .nii.gz / _lossy.nii.gz
                        if not entry.startswith(name) or entry[len(name):len(name) + 1] not in (".", "_"):
                            continue
                        path = os.path.join(channel_dir, entry)
                        if os.path.isfile(path):
                            os.replace(path, os.path.join(channels_dir, reference_atlas_name_to_atlas(entry)))
                    # Whatever is left (caches, an empty journal folder) goes to the trash.
                    remove_subject_folder(channel_dir)
            # 4. JSON back to atlas tokens, without the promotion-only keys.
            _demote_json_files(staging, {"atlas.json"})
            if os.path.isdir(channels_dir):
                _demote_json_files(channels_dir, {reference_atlas_name_to_atlas(c) + ".json" for c in channels})
            # 5. staging -> atlas/ (one atomic rename): the atlas is back.
            if not os.path.exists(atlas_dir):
                os.replace(staging, atlas_dir)
                fsync_dir(directory)
    else:
        for name in channels:
            remove_subject_folder(os.path.join(extracted, name))
        remove_subject_folder(src_dir)

    # Root pairing copies made by promotion (copy_reference_atlas_nifti_to_project_root and
    # promote_linked_atlas_channels). Only these copies: the atlas data lives in its folder.
    for name in [REFERENCE_ATLAS_SUBJECT] + channels:
        root_copy = os.path.join(directory, f"{name}.nii.gz")
        if os.path.isfile(root_copy):
            os.remove(root_copy)

    if intent.get("reference_changes") and read_selected_reference(directory) == REFERENCE_ATLAS_SUBJECT:
        write_project_reference(directory, intent.get("restore_reference") or "")

    os.remove(os.path.join(directory, ATLAS_REMOVAL_INTENT))


def _demote_json_files(folder, metadata_names):
    """
    Rewrite every JSON in `folder` with atlas tokens (idempotent). The subject metadata
    files among them (`metadata_names`, e.g. atlas.json or atlas_ch1.json) also lose the
    promotion-only keys and get their name field back.
    """
    for entry in os.listdir(folder):
        if not entry.endswith(".json"):
            continue
        json_path = os.path.join(folder, entry)
        data = _read_json_quietly(json_path)
        if data is None:
            continue
        if entry in metadata_names:
            for key in _PROMOTION_ONLY_KEYS:
                data.pop(key, None)
        data = deep_replace_reference_atlas_tokens(data)
        if entry in metadata_names:
            data["name"] = entry[:-len(".json")]
        atomic_write_json(json_path, data, indent=4)
