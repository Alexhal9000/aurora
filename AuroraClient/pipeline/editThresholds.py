"""
Per-edit thresholds (Aurora 2.0): pure helpers for the subject JSON ``old_thresholds``.

Every edit of a subject keeps its own iso-surface threshold. The newest edit, when it
is not elastic (raw when there are no edits), reads the global ``threshold``; every
other edit reads its ``{edit, threshold}`` entry in ``old_thresholds`` (else the
global value, for projects never pinned). ``freeze_edit_thresholds`` pins every edit
right before a tool changes the global value. The UI mirror is
``resolveEditThresholdState`` in ui_src/components/aurora/editSortUtils.js.

Moved here from rigidAlignment.py (2026-11-23) unchanged, plus
``resolve_edit_threshold``, so light worker processes (gridPreviewWorker) can use them
without importing Django; rigidAlignment re-exports every name.
"""

import glob
import os
import re


def normalize_threshold_edit_stem(edit, scan_name):
    """Normalize an edit filename/stem to the landmark/old_thresholds key."""
    if edit in (None, '', 'raw', 'null', 'undefined'):
        return scan_name
    stem = os.path.basename(str(edit)).replace('_lossy', '').replace('.nii.gz', '').replace('.ply', '')
    return stem if stem else scan_name


def list_subject_threshold_edit_stems(scan_dir, scan_name):
    """
    All edit/raw stems that should have an ``old_thresholds`` entry.
    Always includes raw ``scan_name``, plus every ``_edit_N_*`` volume/mesh stem.
    """
    stems = {scan_name}
    for pattern in (
        f'{scan_name}_edit_*_*.nii.gz',
        f'{scan_name}_edit_*_*.ply',
        f'{scan_name}_lossy_edit_*_*.nii.gz',
    ):
        for path in glob.glob(os.path.join(scan_dir, pattern)):
            base = os.path.basename(path)
            if 'backup' in base or 'mask' in base:
                continue
            stem = normalize_threshold_edit_stem(base, scan_name)
            if stem and stem != scan_name:
                stems.add(stem)
    return sorted(stems)


def upsert_old_threshold(metadata, edit_stem, threshold):
    """Upsert ``{edit, threshold}`` into metadata['old_thresholds']."""
    try:
        thr = int(round(float(threshold)))
    except (TypeError, ValueError):
        return metadata
    entries = metadata.get('old_thresholds')
    if not isinstance(entries, list):
        entries = []
    updated = False
    new_entries = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        if entry.get('edit') == edit_stem:
            new_entries.append({'edit': edit_stem, 'threshold': thr})
            updated = True
        else:
            new_entries.append({
                'edit': entry.get('edit'),
                'threshold': int(round(float(entry.get('threshold', thr)))),
            })
    if not updated:
        new_entries.append({'edit': edit_stem, 'threshold': thr})
    metadata['old_thresholds'] = new_entries
    return metadata


def remove_old_threshold(metadata, edit_stem):
    """Remove any ``old_thresholds`` entry for ``edit_stem``."""
    entries = metadata.get('old_thresholds')
    if not isinstance(entries, list):
        metadata['old_thresholds'] = []
        return metadata
    metadata['old_thresholds'] = [
        entry for entry in entries
        if isinstance(entry, dict) and entry.get('edit') != edit_stem
    ]
    return metadata


def rename_old_threshold_edit(metadata, old_stem, new_stem):
    """Rename an ``old_thresholds`` edit key (e.g. elastic un-bump)."""
    if not old_stem or not new_stem or old_stem == new_stem:
        return metadata
    entries = metadata.get('old_thresholds')
    if not isinstance(entries, list):
        metadata['old_thresholds'] = []
        return metadata
    renamed = []
    saw_new = False
    moved_thr = None
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        stem = entry.get('edit')
        if stem == old_stem:
            moved_thr = entry.get('threshold')
            continue
        if stem == new_stem:
            saw_new = True
        renamed.append(entry)
    if moved_thr is not None:
        if saw_new:
            for entry in renamed:
                if entry.get('edit') == new_stem:
                    try:
                        entry['threshold'] = int(round(float(moved_thr)))
                    except (TypeError, ValueError):
                        pass
                    break
        else:
            try:
                renamed.append({
                    'edit': new_stem,
                    'threshold': int(round(float(moved_thr))),
                })
            except (TypeError, ValueError):
                pass
    metadata['old_thresholds'] = renamed
    return metadata


def find_old_threshold(metadata, edit_stem):
    """Return the stored int threshold for ``edit_stem``, or None if absent."""
    entries = metadata.get('old_thresholds')
    if not isinstance(entries, list):
        return None
    for entry in entries:
        if isinstance(entry, dict) and entry.get('edit') == edit_stem:
            try:
                return int(round(float(entry.get('threshold'))))
            except (TypeError, ValueError):
                return None
    return None


def get_old_threshold(metadata, edit_stem, default=None):
    """Return stored threshold for edit_stem, or default (global threshold if None)."""
    if default is None:
        default = metadata.get('threshold')
    found = find_old_threshold(metadata, edit_stem)
    return found if found is not None else default


def resolve_edit_threshold(metadata, scan_dir, scan_name, edit, default=None):
    """
    Threshold of one edit (raw stem, edit stem or edit filename, lossy or not).

    PER-EDIT THRESHOLDS, read side. The backend twin of the UI's
    ``resolveEditThresholdState`` (ui_src/components/aurora/editSortUtils.js), so a
    tool working on the edit the user is viewing uses the threshold the user sees:
      - the newest edit, when it is not elastic (raw when there are no edits),
        reads the global ``threshold`` (``edit_threshold_from_global``);
      - every other edit (older edits, elastic edits) reads its ``old_thresholds``
        entry, else the global value (projects never pinned).
    Tools that operate on the newest edit and then update the global value (the
    preprocessing / alignment / elastic pipelines) keep reading ``threshold``.
    Returns ``default`` (global if None) when nothing usable is stored.
    """
    global_thr = metadata.get('threshold') if default is None else metadata.get('threshold', default)
    stem = normalize_threshold_edit_stem(edit, scan_name)
    if scan_dir and edit_threshold_from_global(metadata, scan_dir, scan_name, stem):
        return global_thr
    found = find_old_threshold(metadata, stem)
    return found if found is not None else global_thr


def snapshot_previous_edit_threshold(metadata, previous_stem, threshold=None,
                                     scan_dir=None, scan_name=None):
    """
    Persist the pre-mutation threshold onto ``previous_stem`` in ``old_thresholds``.

    Used when creating threshold-changing edits so delete can restore cleanly.

    When ``scan_dir`` and ``scan_name`` are given, every other existing edit is
    first given its own entry too (``freeze_edit_thresholds``), so the global
    ``threshold`` the caller is about to change only reaches the new edit and
    edits derived from it later. The newest edit on disk is skipped there: it is
    either ``previous_stem`` (snapshotted right below) or the edit being created
    (its file can already exist), which must follow the new global value.
    """
    if threshold is None:
        threshold = metadata.get('threshold')
    if scan_dir and scan_name:
        freeze_edit_thresholds(
            metadata,
            scan_dir,
            scan_name,
            skip_stems={latest_edit_threshold_stem(scan_dir, scan_name)},
        )
    return upsert_old_threshold(metadata, previous_stem, threshold)


def restore_threshold_after_deleted_edit(metadata, previous_stem, legacy_restore=None):
    """
    Restore global ``threshold`` after deleting an edit.

    Prefers ``old_thresholds[previous_stem]``; falls back to ``legacy_restore(metadata)``
    for projects that only have shift / histogram_matched_old_threshold fields.
    """
    stored = find_old_threshold(metadata, previous_stem)
    if stored is not None:
        metadata['threshold'] = stored
        return True
    if callable(legacy_restore):
        legacy_restore(metadata)
    return False


def ensure_old_thresholds(metadata, scan_dir, scan_name):
    """
    Normalize ``old_thresholds`` to a list for load-time lookups.

    Missing per-edit entries are intentionally left absent so callers fall back
    to the global ``threshold`` (legacy projects). Entries are created by
    pipeline snapshots and by user saves on non-latest edits.
    """
    if not isinstance(metadata.get('old_thresholds'), list):
        metadata['old_thresholds'] = []
    return metadata


def edit_threshold_from_global(metadata, scan_dir, scan_name, edit_stem):
    """
    True when ``edit_stem`` reads its threshold from the global ``threshold`` field.

    That is the newest edit when it is not an elastic registration (or raw when
    the subject has no edits). Every other edit (older edits, and an elastic edit,
    including a newest one) reads its ``old_thresholds`` entry first. Mirrors
    ``resolveEditThresholdState`` in ui_src/components/aurora/editSortUtils.js.
    """
    newest = latest_edit_threshold_stem(scan_dir, scan_name)
    return (
        edit_stem == newest
        and edit_stem == latest_non_elastic_edit_threshold_stem(scan_dir, scan_name)
    )


def freeze_edit_thresholds(metadata, scan_dir, scan_name, skip_stems=()):
    """
    Give every existing edit (and raw) its own ``old_thresholds`` entry.

    PER-EDIT THRESHOLDS: an edit without an entry falls back to the global
    ``threshold``, so before this existed, any later change of the global value
    (a background offset, histogram matching, rigid alignment, elastic, or a
    manual save on the newest edit) silently changed the threshold of every
    older edit that had never been snapshotted. Calling this right before the
    global value changes pins each edit at the value it currently shows, so only
    the edit that owns the change (and edits made from it later) see the new one.

    The value written is the one the UI shows today (``resolveEditThresholdState``):
    an edit with an entry keeps it; an edit without one gets the global value;
    the edit that reads the global value directly (``edit_threshold_from_global``)
    is re-synced to it, since an older entry for it may be stale. Projects made
    before this keep working: nothing changes until the first threshold change,
    and that one writes exactly what was shown.

    ``skip_stems``: stems to leave untouched (e.g. an edit being created).
    """
    ensure_old_thresholds(metadata, scan_dir, scan_name)
    global_thr = metadata.get('threshold')
    try:
        float(global_thr)
    except (TypeError, ValueError):
        return metadata  # no usable global threshold yet: nothing to pin
    skip = set(skip_stems or ())
    for stem in list_subject_threshold_edit_stems(scan_dir, scan_name):
        if stem in skip:
            continue
        if edit_threshold_from_global(metadata, scan_dir, scan_name, stem):
            upsert_old_threshold(metadata, stem, global_thr)
        elif find_old_threshold(metadata, stem) is None:
            upsert_old_threshold(metadata, stem, global_thr)
    return metadata


def set_current_edit_threshold(metadata, scan_dir, scan_name, threshold):
    """
    Set the threshold of the newest edit without touching any older edit.

    Used by tools that rewrite the subject's current threshold in place (no new
    edit): Apply Threshold, Save Threshold Values, a manual save on the newest
    edit. Older edits are pinned first, then the global ``threshold`` and the
    newest edit's own entry are both set so they never disagree.
    """
    newest = latest_edit_threshold_stem(scan_dir, scan_name)
    freeze_edit_thresholds(metadata, scan_dir, scan_name, skip_stems={newest})
    metadata['threshold'] = threshold
    upsert_old_threshold(metadata, newest, threshold)
    return metadata


def latest_edit_threshold_stem(scan_dir, scan_name, *, exclude_elastic=False):
    """Landmark stem for the latest edit volume, or scan_name when none exist."""
    best = None
    best_num = -1
    for pattern in (
        f'{scan_name}_edit_*_*.nii.gz',
        f'{scan_name}_edit_*_*.ply',
        f'{scan_name}_lossy_edit_*_*.nii.gz',
    ):
        for path in glob.glob(os.path.join(scan_dir, pattern)):
            base = os.path.basename(path)
            if 'backup' in base or 'mask' in base:
                continue
            if exclude_elastic and 'elastic' in base:
                continue
            m = re.search(r'_edit_(\d+)_', base)
            if not m:
                continue
            num = int(m.group(1))
            stem = normalize_threshold_edit_stem(base, scan_name)
            if num > best_num:
                best_num = num
                best = stem
    return best if best is not None else scan_name


def latest_non_elastic_edit_threshold_stem(scan_dir, scan_name):
    """Latest edit stem excluding elastic registration edits (else raw)."""
    return latest_edit_threshold_stem(scan_dir, scan_name, exclude_elastic=True)
