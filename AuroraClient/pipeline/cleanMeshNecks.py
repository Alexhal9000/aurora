"""
Clean mesh: thin-connection ("neck") splitting and manual blob removal (beta, 2026-11-16).

Clean mesh normally treats each connected island of the thresholded scan as one object
and keeps / removes whole islands (CleanupMeshView.clean_mesh). Two objects joined by a
thin thread of voxels are therefore one island. This module lets the user cut such
threads, with one rule:

    Two objects are cut apart when every bridge joining them has a cross-sectional area
    smaller than the chosen neck area, the bridge is a real narrowing (thinner than both
    objects), AND both objects are big: at least the chosen min piece size (% of the
    foreground). Smaller fragments and shards always glue onto the object they touch most,
    so the area only ranks necks between big objects (a jaw, a vertebra), not shards
    inside one bone (Alejandro, 2026-11-16). Each separate bridge counts on its own:
    several thin threads do not add up to a strong joint. A thin but wide plate (skull
    vault) has a large cross-section and stays joined; bumps and ridges with no narrowing
    at their base never become pieces of their own.

The measure is area, not thickness: a first version (same day) cut by erosion depth
(thickness), which also cut thin plates of bone between thick parts (Alejandro, mouse
skull at 10 voxels). A plate is thin in one direction only; a thread is thin in all.

Everything runs on the full-resolution edit after the same blur + threshold Clean mesh
uses (label_threshold_islands), and is precomputed ONCE for every area, so the panel's
area slider is real time:

  1. depth_map: repeated binary erosions (alternating 6- and 26-neighbourhood, a close
     ball approximation). depth = 1 + number of erosions a voxel survives (0 = background).
  2. build_basin_hierarchy / _split_island: peaks of the depth map (plateaus included)
     are flooded with a watershed inside each island that has 2 or more peaks, giving
     basins whose borders sit at the narrowest points. Islands with one peak stay one
     basin (most noise islands: no watershed cost). The watershed also cuts round bodies
     at digital ripples of the depth map and gives threads and plates basins of their
     own, so first every contact that is no narrowing (see 3) is joined: the remaining
     "parts" are thick bodies with their thin pieces attached, and their basin ids are
     what the preview, the clicks and Apply use.
  3. Bridges and merge order (_island_contacts, _merge_order) between those parts. Each
     separate patch of a border (26-connected border voxels) is one bridge; its area is
     the length of its vector area (signed voxel faces per axis), which is the true
     area of a flat border at any angle and, for a cup-shaped border where a thread
     enters a rounded body, the thread's cross-section. A couple's contact is its
     largest bridge. These contacts are the hierarchy's output (the browser receives
     them). merge_order(min piece size) then merges agglomeratively, always joining the
     two parts with the largest contact; a merged part keeps the larger contact with each common
     neighbour (bridges never add up). A contact is no narrowing, and always joins,
     when its thickest point is within NECK_PROMINENCE erosions of the shallower part's
     peak, or when one side is still smaller than the min piece size. (A second guard, bridge >= pi * (peak + 0.5)^2 of the thinner part, was
     dropped the same day: it changed nothing on the synthetic shapes but kept thin
     ring-like bones such as the atlas on their large joint contacts.)
     The merges are stored in order with a non-increasing height (the contact area at
     that merge, clamped to the previous height), so for any neck area A the pieces are
     exactly the merges with height >= A: what the greedy merge would give if it
     stopped below A.
  4. merge_basins(area, min piece size) replays that prefix; removed_basins applies the existing keep
     rule (% of foreground or largest) to the pieces, or manual mode: only the pieces
     containing a clicked basin are removed. Area 0 replays every merge and gives back
     exactly the plain islands (today's behaviour).

Areas are in voxel faces (voxel_size^2 each). Borders follow the watershed, not the exact
thinnest cut, so a thread entering a body obliquely can read up to about 1.5x its true
cross-section (synthetic tests: straight 1x1, 2x2, 3x3, 5x5 threads read 1, 4, 9, 25).

Grey-level splitting (split_mode 'grey', build_grey_hierarchy, Alejandro 2026-11-16): a
cross-section does not say where a joint is (a vertebra joins the skull through broad
contacts, while shards hang on thin ones), but the grey values do: joints and sutures are
darker than the bones they join, so raising the threshold slowly separates the bones one
by one. This mode follows exactly that. The threshold is swept upward over GREY_LEVELS
levels inside each island; every object that is still at least GREY_MIN_OBJECT_PERCENT of
the foreground at some level and has no such object inside it one level higher (the top
of a branch of the threshold tree) seeds a watershed on the blurred grey values, so
every island voxel joins the object it is brightest-connected to. Two basins are
connected at threshold L exactly when a face between them has both voxels above L, so a
contact's strength is its saddle: the highest min(grey) over the shared faces, and the
pieces at split level L are the merges with saddle > L (the objects the threshold L
would separate, with the voxels between threshold and L given to them). Big means big at
that level: each basin stores how many of its voxels are above every sampled level
(basin_level_size), and the min piece rule compares the parts' sizes above the saddle,
so bright specks inside a bone never count as objects. Level = threshold gives back the
plain islands.

The browser (QuickMeshCanvas.js, "Clean mesh preview") receives the basin table and the
contacts from CleanupMeshPreviewView and repeats steps 3 (when the min piece size
changes) and 4 (when the area changes) in JavaScript; Apply calls the
same functions here, so the preview and the saved edit always agree. Basin ids are
deterministic for the same scan, blur and threshold; hierarchy_signature lets Apply refuse
clicked basins that came from a different hierarchy.

Memory (full-res volume, bytes per voxel on top of Clean mesh's own): depth 1, erosion
buffers 2, peak filter 1 + peak mask 1 + peak labels 4 (freed before the watershed), and
skimage's watershed on the bounding box of each island that splits (about 20-30 B/voxel
of that box), plus the border faces of that box (~40 B per face). The merge steps work
on the basin graph only.
"""

import bisect
import heapq
import math

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.segmentation import watershed

from .lowMemoryVolumeOps import label_sizes

# Largest erosion radius (voxels) of the depth map. Thicker parts are all "32 deep", which
# only merges their peaks (a 64-voxel-thick neck is far beyond any useful one).
MAX_NECK_RADIUS = 32

# Largest neck area (voxel faces) a request may ask for.
MAX_NECK_AREA = 1_000_000

# A watershed border whose thickest point is within this many erosions of the shallower
# basin's peak is not a narrowing (digital ripples of the depth map split one round body
# into many basins, and their borders are as thick as the ripple itself); such basins
# always stay joined. 0: any neck at least one erosion thinner than both sides can be
# cut by area. 1 also protected a ball of radius 7 on a 9-voxel neck (Alejandro wanted
# larger bridges cuttable, 2026-11-16); balls, ellipsoids and rough bodies still do not
# fragment at 0 (synthetic tests).
NECK_PROMINENCE = 0

# Threshold levels sampled between the threshold and the brightest island voxel when
# looking for the objects a rising threshold separates (build_grey_hierarchy). Integer
# scans with fewer grey values in that range use every grey value instead.
GREY_LEVELS = 40

# Smallest object the grey sweep tracks, % of the foreground: the lower end of the panel's
# min piece slider (0.01 %), so no slider setting can ask for a smaller object.
GREY_MIN_OBJECT_PERCENT = 0.01

_CROSS = ndimage.generate_binary_structure(3, 1)  # 6-neighbourhood
_CUBE = ndimage.generate_binary_structure(3, 3)   # 26-neighbourhood

# Flat-array chunk for the peak table pass (keeps index temporaries small).
_CHUNK = 1 << 24


def depth_map(islands, max_radius=MAX_NECK_RADIUS):
    """
    uint8 depth of every island voxel: 0 background, 1 + number of erosions survived.
    Erosions alternate the 6- and 26-neighbourhood structuring elements (odd passes cross,
    even passes cube), which approximates a ball far better than either alone.
    Voxels on the volume border count as touching background (binary_erosion default).
    """
    depth = islands.astype(np.uint8)
    current = islands
    for k in range(1, int(max_radius) + 1):
        structure = _CROSS if k % 2 == 1 else _CUBE
        current = ndimage.binary_erosion(current, structure=structure)
        if not current.any():
            break
        depth += current  # bool adds as 0/1, stays uint8 (k <= 32 < 255)
    return depth


def island_hierarchy(island_sizes):
    """
    The trivial hierarchy: one basin per island (basin id = island label), no contacts.
    Used when neck splitting is off, so the preview and manual clicks share one format.
    """
    num_islands = int(island_sizes.size)
    return {
        'basin_count': num_islands,
        'basin_size': np.concatenate([[0], np.asarray(island_sizes, dtype=np.int64)]).astype(np.int64),
        'basin_peak': np.zeros(num_islands + 1, dtype=np.int16),
        'basin_island': np.arange(num_islands + 1, dtype=np.int32),
        'contact_a': np.zeros(0, dtype=np.int32),
        'contact_b': np.zeros(0, dtype=np.int32),
        'contact_area': np.zeros(0, dtype=np.float64),
        'contact_saddle': np.zeros(0, dtype=np.int32),
        'total_foreground': int(np.sum(island_sizes)) if num_islands else 0,
    }


def build_basin_hierarchy(labeled_islands, island_sizes, depth):
    """
    Split islands into basins (the parts between narrowings, module docstring step 2)
    and compute their merge order (step 3).

    labeled_islands is relabelled IN PLACE into the basin label volume: an island that
    stays whole keeps its id; an island split into several basins gives the basin holding
    its first peak the island id and the others new ids after the island ids. Keeping the
    island id there keeps area-0 tie order identical to clean_mesh (lowest label wins
    equal sizes).

    Returns a dict:
      basin_count:  number of basins (ids 1..basin_count)
      basin_size:   int64 voxels per basin, index = basin id (0 = background, 0)
      basin_peak:   int16 deepest erosion count reached in the basin (depth - 1), index = id
      basin_island: int32 island id per basin, index = id
      contact_a, contact_b: int32 basin ids of every touching pair (a < b)
      contact_area: float64 cross-section of the pair's largest bridge (voxel faces)
      contact_saddle: int32 thickest point of the contact (erosion count)
    merge_order(hier, min_piece_percent) turns the contacts into a merge order.
      total_foreground: int, all island voxels
    """
    num_islands = int(island_sizes.size)
    if num_islands == 0:
        return island_hierarchy(island_sizes)

    # 1. Peaks: voxels equal to the max of their 26-neighbourhood (plateaus included).
    # Adjacent peak voxels always share one depth (a lower one would see the higher one),
    # so each 26-connected peak component has a single depth and lies in a single island.
    peaks = depth == ndimage.maximum_filter(depth, size=3)
    peaks &= depth > 0
    peak_labels, n_peaks = ndimage.label(peaks, structure=_CUBE)
    del peaks

    # Depth and island of every peak component, in chunks over the flat volume.
    peak_depth = np.zeros(n_peaks + 1, dtype=np.int16)
    peak_island = np.zeros(n_peaks + 1, dtype=np.int32)
    flat_peaks = peak_labels.reshape(-1)
    flat_depth = depth.reshape(-1)
    flat_islands = labeled_islands.reshape(-1)
    for start in range(0, flat_peaks.size, _CHUNK):
        stop = min(start + _CHUNK, flat_peaks.size)
        nz = np.flatnonzero(flat_peaks[start:stop]) + start
        if nz.size:
            comps = flat_peaks[nz]
            peak_depth[comps] = flat_depth[nz]
            peak_island[comps] = flat_islands[nz]

    # Deepest peak per island (= basin peak of islands that stay whole) and peak count.
    island_peak = np.zeros(num_islands + 1, dtype=np.int16)
    np.maximum.at(island_peak, peak_island[1:], peak_depth[1:])
    peaks_per_island = np.bincount(peak_island[1:], minlength=num_islands + 1)
    split_islands = np.flatnonzero(peaks_per_island >= 2)

    basin_peak = [island_peak]           # extended below for new basins
    basin_island = [np.arange(num_islands + 1, dtype=np.int32)]
    island_contacts = []                 # (a, b, area, saddle) in global ids, per split island
    next_id = num_islands + 1

    if split_islands.size:
        objects = ndimage.find_objects(labeled_islands)
        for island_id in split_islands:
            sl = objects[island_id - 1]
            island_crop = labeled_islands[sl] == island_id
            marker_crop = np.where(island_crop, peak_labels[sl], 0)
            parts_crop, part_peak, (ca, cb, c_area, c_saddle) = _split_island(island_crop, depth[sl], marker_crop)
            del marker_crop

            # Global ids: part 1 (holds the island's first peak) keeps the island id, the
            # rest get new ids after the island ids.
            n_parts = int(part_peak.size) - 1
            lut = np.zeros(n_parts + 1, dtype=np.int32)
            lut[1] = island_id
            lut[2:] = np.arange(next_id, next_id + n_parts - 1, dtype=np.int32)
            next_id += n_parts - 1
            labeled_islands[sl][island_crop] = lut[parts_crop[island_crop]]
            del parts_crop, island_crop

            island_peak[island_id] = part_peak[1]
            basin_peak.append(part_peak[2:].astype(np.int16))
            basin_island.append(np.full(n_parts - 1, island_id, dtype=np.int32))
            if ca.size:
                island_contacts.append((lut[ca], lut[cb], c_area, c_saddle))

    del peak_labels
    basin_count = next_id - 1
    basin_peak = np.concatenate(basin_peak).astype(np.int16)
    basin_peak[1:] -= 1  # depth -> erosion count (radius of the basin's thickest ball)
    basin_peak[0] = 0
    basin_island = np.concatenate(basin_island).astype(np.int32)
    basin_size = label_sizes(labeled_islands, basin_count).astype(np.int64)
    basin_size[0] = 0  # label_sizes counts the background in bin 0

    def joined(k, dtype):
        if not island_contacts:
            return np.zeros(0, dtype=dtype)
        return np.concatenate([c[k] for c in island_contacts]).astype(dtype)

    return {
        'basin_count': int(basin_count),
        'basin_size': basin_size,
        'basin_peak': basin_peak,
        'basin_island': basin_island,
        'contact_a': joined(0, np.int32),
        'contact_b': joined(1, np.int32),
        'contact_area': joined(2, np.float64),
        'contact_saddle': joined(3, np.int32),
        'total_foreground': int(basin_size.sum()),
    }


def grey_levels(intensity_values_max, threshold, levels=GREY_LEVELS, integer=False):
    """
    Threshold levels of the grey sweep: strictly above the threshold and below the
    brightest voxel. Integer scans use every integer level when there are at most
    `levels` of them (foreground is value > level, so integer levels are exact).
    """
    threshold = float(threshold)
    top = float(intensity_values_max)
    if top <= threshold:
        return np.zeros(0, dtype=np.float64)
    if integer:
        first = math.floor(threshold) + 1
        last = math.ceil(top) - 1
        if last - first + 1 <= levels:
            return np.arange(first, last + 1, dtype=np.float64)
    return np.linspace(threshold, top, int(levels) + 2)[1:-1].astype(np.float64)


def build_grey_hierarchy(labeled_islands, island_sizes, intensity, threshold, levels=GREY_LEVELS):
    """
    Grey-level splitting (module docstring, "Grey-level splitting"): split islands into
    basins at the levels where a rising threshold separates them. intensity is the blurred
    scan Clean mesh thresholds (islands = intensity > threshold).

    labeled_islands is relabelled IN PLACE like build_basin_hierarchy (the basin holding
    an island's first marker keeps the island id). Returns the same dict, with grey values
    instead of erosion counts, plus:
      split_mode:        'grey'
      grey_levels:       float64 sampled levels (K)
      basin_level_size:  int64 (basin_count + 1, K): voxels of the basin above each level
                         (filled for basins of split islands; 0 rows elsewhere, never read)
      basin_peak:        float64 brightest grey value per basin
      contact_area, contact_saddle: float64, both the saddle grey value (the strength)
    """
    num_islands = int(island_sizes.size)
    if num_islands == 0:
        hier = island_hierarchy(island_sizes)
        hier.update(_grey_extras(hier, np.zeros(0, dtype=np.float64)))
        return hier
    total = int(np.sum(island_sizes))
    min_object = max(1, int(math.ceil(total * GREY_MIN_OBJECT_PERCENT / 100.0)))
    # Islands that can hold two objects of min_object each.
    split_candidates = np.flatnonzero(np.asarray(island_sizes) >= 2 * min_object) + 1
    integer = np.issubdtype(intensity.dtype, np.integer)
    top = 0.0
    objects = ndimage.find_objects(labeled_islands)
    for island_id in split_candidates:
        sl = objects[island_id - 1]
        crop = intensity[sl][labeled_islands[sl] == island_id]
        top = max(top, float(crop.max()))
    level_values = grey_levels(top, threshold, levels, integer)
    n_levels = int(level_values.size)

    basin_peak = [np.zeros(num_islands + 1, dtype=np.float64)]
    basin_island = [np.arange(num_islands + 1, dtype=np.int32)]
    level_rows = []        # (global basin ids, level sizes) per split island
    island_contacts = []   # (a, b, saddle) in global ids
    next_id = num_islands + 1

    for island_id in split_candidates:
        sl = objects[island_id - 1]
        island_crop = labeled_islands[sl] == island_id
        grey_crop = intensity[sl]
        markers = _grey_markers(island_crop, grey_crop, level_values, min_object)
        n_parts = int(markers.max())
        if n_parts < 2:
            basin_peak[0][island_id] = float(grey_crop[island_crop].max())
            del markers, island_crop
            continue
        # Flood from the bright objects downhill in grey value, inside the island,
        # 6-connected like ndimage.label.
        if integer:
            flood = (np.asarray(grey_crop[island_crop].max(), dtype=grey_crop.dtype) - grey_crop)
            flood[~island_crop] = 0
        else:
            flood = -grey_crop.astype(np.float32)
        parts = watershed(flood, markers=markers, mask=island_crop, connectivity=1)
        del flood, markers
        part_peak = np.full(n_parts + 1, -np.inf, dtype=np.float64)
        np.maximum.at(part_peak, parts[island_crop], grey_crop[island_crop].astype(np.float64))
        part_peak[0] = 0.0
        # Voxels of each part above each level: count by (part, number of levels below
        # the voxel), then sum from the top down.
        below = np.searchsorted(level_values, grey_crop[island_crop], side='left')
        counts = np.bincount(
            parts[island_crop].astype(np.int64) * (n_levels + 1) + below,
            minlength=(n_parts + 1) * (n_levels + 1),
        ).reshape(n_parts + 1, n_levels + 1)
        part_level_size = np.cumsum(counts[:, :0:-1], axis=1)[:, ::-1]  # [:, k] = above level k
        del below, counts
        # Border faces give min(grey) of their two voxels as the "depth" column.
        face_a, face_b, _, face_min, _, _ = _border_faces(parts, grey_crop)
        ca, cb, saddle = _couple_saddles(face_a, face_b, face_min.astype(np.float64))
        del face_a, face_b, face_min

        lut = np.zeros(n_parts + 1, dtype=np.int32)
        lut[1] = island_id
        lut[2:] = np.arange(next_id, next_id + n_parts - 1, dtype=np.int32)
        next_id += n_parts - 1
        labeled_islands[sl][island_crop] = lut[parts[island_crop]]
        del parts, island_crop

        basin_peak[0][island_id] = part_peak[1]
        basin_peak.append(part_peak[2:])
        basin_island.append(np.full(n_parts - 1, island_id, dtype=np.int32))
        level_rows.append((lut[1:], part_level_size[1:]))
        if ca.size:
            island_contacts.append((lut[ca], lut[cb], saddle))

    basin_count = next_id - 1
    basin_peak = np.concatenate(basin_peak).astype(np.float64)
    basin_island = np.concatenate(basin_island).astype(np.int32)
    basin_size = label_sizes(labeled_islands, basin_count).astype(np.int64)
    basin_size[0] = 0  # label_sizes counts the background in bin 0
    # Islands that were not split: peak = brightest voxel (only used to order lookups).
    whole = np.ones(num_islands + 1, dtype=bool)
    whole[0] = False
    whole[split_candidates] = False
    if whole.any():
        peaks = ndimage.maximum(intensity, labeled_islands, np.flatnonzero(whole))
        basin_peak[np.flatnonzero(whole)] = np.asarray(peaks, dtype=np.float64)
    level_size = np.zeros((basin_count + 1, n_levels), dtype=np.int64)
    for ids, rows in level_rows:
        level_size[ids] = rows

    def joined(k):
        if not island_contacts:
            return np.zeros(0, dtype=np.int32 if k < 2 else np.float64)
        return np.concatenate([c[k] for c in island_contacts])

    saddles = joined(2).astype(np.float64)
    return {
        'basin_count': int(basin_count),
        'basin_size': basin_size,
        'basin_peak': basin_peak,
        'basin_island': basin_island,
        'contact_a': joined(0).astype(np.int32),
        'contact_b': joined(1).astype(np.int32),
        'contact_area': saddles,
        'contact_saddle': saddles.copy(),
        'total_foreground': int(basin_size.sum()),
        'split_mode': 'grey',
        'grey_levels': level_values,
        'basin_level_size': level_size,
    }


def _grey_extras(hier, level_values):
    """Grey-mode keys for a hierarchy without splits."""
    return {
        'split_mode': 'grey',
        'grey_levels': level_values,
        'basin_level_size': np.zeros((hier['basin_count'] + 1, level_values.size), dtype=np.int64),
        'basin_peak': hier['basin_peak'].astype(np.float64),
        'contact_area': np.zeros(0, dtype=np.float64),
        'contact_saddle': np.zeros(0, dtype=np.float64),
    }


def _grey_markers(island_crop, grey_crop, level_values, min_object):
    """
    Seeds of the grey watershed for one island: sweep the threshold up over level_values;
    an object (6-connected component above the level) of at least min_object voxels whose
    region holds no such object one level higher is the top of its branch and becomes a
    marker (all its voxels at that level). Objects at the last level are tops too.
    Markers are disjoint (different branches). Returns int32 marker ids 1..n (0 = none).
    """
    markers = np.zeros(island_crop.shape, dtype=np.int32)
    count = 0
    prev_labels = prev_big = None

    def paint(labels, chosen):
        nonlocal count
        ids = np.flatnonzero(chosen)
        if ids.size == 0:
            return
        lut = np.zeros(chosen.size, dtype=np.int32)
        lut[ids] = np.arange(count + 1, count + 1 + ids.size, dtype=np.int32)
        count += int(ids.size)
        np.maximum(markers, lut[labels], out=markers)

    for level in level_values:
        above = island_crop & (grey_crop > level)
        labels, n = ndimage.label(above)
        sizes = np.bincount(labels.reshape(-1), minlength=n + 1)
        sizes[0] = 0
        big = sizes >= min_object
        if prev_labels is not None:
            # Parent (previous-level object) of every object here: all its voxels agree.
            fg = np.flatnonzero(above)
            parent = np.zeros(n + 1, dtype=np.int64)
            parent[labels.reshape(-1)[fg]] = prev_labels.reshape(-1)[fg]
            del fg
            has_big_child = np.zeros(prev_big.size, dtype=bool)
            has_big_child[parent[np.flatnonzero(big)]] = True
            paint(prev_labels, prev_big & ~has_big_child)
        del above
        prev_labels, prev_big = labels, big
        if not big.any():
            prev_labels = None
            break
    if prev_labels is not None:
        paint(prev_labels, prev_big)
    return markers


def _couple_saddles(face_a, face_b, face_value):
    """One contact per touching couple: (a, b, saddle = highest face_value of the couple)."""
    if face_a.size == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
    base = int(face_b.max()) + 1
    keys, couple = np.unique(face_a * base + face_b, return_inverse=True)
    saddle = np.full(keys.size, -np.inf, dtype=np.float64)
    np.maximum.at(saddle, couple.reshape(-1), face_value)
    return keys // base, keys % base, saddle


def _split_island(island_crop, depth_crop, marker_crop):
    """
    Split one island (its bounding-box crop) into parts and their merge order.

    1. Watershed from the peaks (marker_crop) downhill in depth, inside the island,
       6-connected like ndimage.label, so borders fall at the narrowest points.
    2. The watershed also cuts round bodies at digital ripples of the depth map and
       leaves thin pieces (threads, plates) as basins of their own, so the contacts that
       are no narrowing (strength infinity in _merge_order) are joined first. Bridges are
       then measured between these parts, so a thread entering a body counts as one
       bridge even where several small basins of that body touched it.
    3. Contacts between the parts (_island_contacts): largest bridge area and saddle.

    Returns (parts_crop: int32 local part ids 0..n, part 1 holds the first peak;
    part_peak: depth of each part's deepest peak, index = local id; contacts (a, b, area,
    saddle) in local ids).
    """
    image = (np.uint8(depth_crop.max()) - depth_crop).astype(np.uint8)
    basins = watershed(image, markers=marker_crop, mask=island_crop, connectivity=1)
    del image
    marker_ids = np.unique(marker_crop)
    marker_ids = marker_ids[marker_ids > 0]
    lut = np.zeros(int(marker_ids.max()) + 1, dtype=np.int32)
    lut[marker_ids] = np.arange(1, marker_ids.size + 1, dtype=np.int32)
    basins = lut[basins]  # local ids 1..k in peak-label order, background 0
    n = int(marker_ids.size)
    peak = np.zeros(n + 1, dtype=np.int64)
    np.maximum.at(peak, basins[island_crop], depth_crop[island_crop].astype(np.int64))

    # Step 2: joins that are no narrowing, then compact (lowest basin id leads each part,
    # so the part holding basin 1 stays part 1).
    contacts = _island_contacts(*_border_faces(basins, depth_crop), basins.shape, split_bridges=False)
    ja, jb, _ = _merge_order(n, peak - 1, *contacts, joined_only=True)
    parent = np.arange(n + 1, dtype=np.int64)
    for a, b in zip(ja.tolist(), jb.tolist()):
        ra, rb = _find(parent, a), _find(parent, b)
        parent[max(ra, rb)] = min(ra, rb)
    roots = np.array([_find(parent, x) for x in range(n + 1)], dtype=np.int64)
    root_ids, compact = np.unique(roots, return_inverse=True)  # root 0 = background -> 0
    parts = compact.reshape(-1).astype(np.int32)[basins]
    part_peak = np.zeros(root_ids.size, dtype=np.int64)
    np.maximum.at(part_peak, compact.reshape(-1), peak)
    del basins

    # Step 3: bridges between the parts.
    if root_ids.size <= 2:
        empty = np.zeros(0, dtype=np.int64)
        return parts, part_peak, (empty, empty, np.zeros(0, dtype=np.float64), empty)
    return parts, part_peak, _island_contacts(*_border_faces(parts, depth_crop), parts.shape)


def _find(parent, x):
    """Union-find root with path halving (parent: int array, modified in place)."""
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return int(x)


def _border_faces(labels, depth_crop):
    """
    Every face shared by two different labels (6-neighbour voxel pair across a border):
    (a, b) with a < b, sign (+1 when the face points from a to b along its axis), the
    smaller depth of its two voxels, the lower voxel's (z, y, x) and the axis it crosses.
    """
    face_a, face_b, face_sign, face_depth, face_pos, face_axis = [], [], [], [], [], []
    for axis in range(3):
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[axis] = slice(None, -1)
        hi[axis] = slice(1, None)
        a = labels[tuple(lo)]
        b = labels[tuple(hi)]
        border = (a != b) & (a > 0) & (b > 0)
        if not border.any():
            continue
        aa = a[border]
        bb = b[border]
        face_a.append(np.minimum(aa, bb).astype(np.int64))
        face_b.append(np.maximum(aa, bb).astype(np.int64))
        face_sign.append(np.where(aa < bb, 1.0, -1.0))
        face_depth.append(np.minimum(depth_crop[tuple(lo)][border], depth_crop[tuple(hi)][border]))
        face_pos.append(np.stack(np.nonzero(border), axis=1))
        face_axis.append(np.full(int(aa.size), axis, dtype=np.int8))
    if not face_a:
        return (np.zeros(0, dtype=np.int64),) * 2 + (np.zeros(0),) * 2 + (
            np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.int8))
    return tuple(np.concatenate(x) for x in (face_a, face_b, face_sign, face_depth, face_pos, face_axis))


def _island_contacts(face_a, face_b, face_sign, face_depth, face_pos, face_axis, crop_shape,
                     split_bridges=True):
    """
    One contact per touching basin couple of one island, from its shared faces.

    face_a < face_b are the basin ids of each face, face_sign +1 when the face points
    from basin a to basin b along its axis (-1 the other way), face_depth the smaller
    depth of its two voxels, face_pos the lower voxel (z, y, x) in the crop and face_axis
    the axis it crosses. Returns arrays (a, b, area of the largest bridge, saddle) with
    saddle = the thickest point of the contact as an erosion count (max face_depth - 1).

    Bridge area = length of the bridge's vector area (signed face count per axis): the
    true area of a flat border at any angle (a plain face count overestimates an oblique
    one up to sqrt(3) times), and for a cup-shaped border, as where a thread enters a
    rounded body and its side faces also touch the body, the area of the cup's opening,
    i.e. the thread's cross-section. Opposite faces cancel, so the area depends only on
    the bridge's outline.

    split_bridges=False treats each couple's whole border as one bridge (much cheaper):
    enough for the first, always-joined pass of _split_island, which only asks whether
    a contact is a narrowing at all.

    A bridge is one 26-connected patch of the couple's border voxels; separate threads
    between the same two basins are separate bridges and are never added up. All couples
    are split at once: border voxels are tagged with their couple, joined to 26-neighbours
    with the same tag and to the other voxel of each face, and the graph's connected
    components are the bridges (every couple: a contact that is no narrowing between two
    basins can become one once they belong to bigger parts, see _merge_order).
    """
    if face_a.size == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, np.zeros(0, dtype=np.float64), empty
    nvox = int(np.prod(crop_shape))
    _, couple, couple_faces = np.unique(
        face_a * (int(face_b.max()) + 1) + face_b, return_inverse=True, return_counts=True
    )
    couple = couple.reshape(-1).astype(np.int64)
    n_couples = int(couple_faces.size)
    first = np.full(n_couples, face_a.size, dtype=np.int64)
    np.minimum.at(first, couple, np.arange(face_a.size, dtype=np.int64))
    saddle = np.zeros(n_couples, dtype=np.int64)
    np.maximum.at(saddle, couple, face_depth.astype(np.int64))
    saddle -= 1

    if not split_bridges:
        squared = np.zeros(n_couples, dtype=np.float64)
        for axis in range(3):
            on_axis = face_axis == axis
            squared += np.bincount(couple[on_axis], weights=face_sign[on_axis], minlength=n_couples) ** 2
        return face_a[first], face_b[first], np.sqrt(squared), saddle

    # Border voxels as (couple, voxel) keys; a voxel bordering two couples is two nodes.
    pos_b = face_pos + np.eye(3, dtype=face_pos.dtype)[face_axis]
    flat_a = np.ravel_multi_index(tuple(face_pos.T), crop_shape).astype(np.int64)
    flat_b = np.ravel_multi_index(tuple(pos_b.T), crop_shape).astype(np.int64)
    node_keys = np.unique(np.concatenate([couple * nvox + flat_a, couple * nvox + flat_b]))
    node_a = np.searchsorted(node_keys, couple * nvox + flat_a)
    node_b = np.searchsorted(node_keys, couple * nvox + flat_b)
    edges_from = [node_a]
    edges_to = [node_b]
    node_couple = node_keys // nvox
    node_pos = np.stack(np.unravel_index(node_keys % nvox, crop_shape), axis=1)
    shape = np.asarray(crop_shape)
    # 13 offsets = half of the 26-neighbourhood (each pair found once).
    for offset in np.argwhere(_CUBE).astype(np.int64) - 1:
        if tuple(offset) <= (0, 0, 0):
            continue
        nb = node_pos + offset
        inside = np.all((nb >= 0) & (nb < shape), axis=1)
        nb_keys = node_couple[inside] * nvox + np.ravel_multi_index(tuple(nb[inside].T), crop_shape)
        hit = np.searchsorted(node_keys, nb_keys)
        hit = np.minimum(hit, node_keys.size - 1)
        found = node_keys[hit] == nb_keys
        edges_from.append(np.flatnonzero(inside)[found])
        edges_to.append(hit[found])
    edges_from = np.concatenate(edges_from)
    edges_to = np.concatenate(edges_to)
    graph = coo_matrix(
        (np.ones(edges_from.size, dtype=np.int8), (edges_from, edges_to)),
        shape=(node_keys.size, node_keys.size),
    )
    _, bridge_of_node = connected_components(graph, directed=False)

    # Vector area per bridge (faces counted on their a-side node), then the largest
    # bridge per couple.
    n_bridges = int(bridge_of_node.max()) + 1
    face_bridge = bridge_of_node[node_a]
    squared = np.zeros(n_bridges, dtype=np.float64)
    for axis in range(3):
        on_axis = face_axis == axis
        squared += np.bincount(face_bridge[on_axis], weights=face_sign[on_axis], minlength=n_bridges) ** 2
    bridge_couple = np.zeros(n_bridges, dtype=np.int64)
    bridge_couple[bridge_of_node] = node_couple
    largest = np.zeros(n_couples, dtype=np.float64)
    np.maximum.at(largest, bridge_couple, np.sqrt(squared))
    return face_a[first], face_b[first], largest, saddle


def _merge_order(basin_count, basin_peak, contact_a, contact_b, contact_faces, contact_saddle,
                 joined_only=False, basin_size=None, min_size=0.0, level_size=None, levels=None):
    """
    Agglomerative merge order of the basin graph (module docstring, step 3).

    Greedy: repeatedly join the two parts with the strongest contact. A contact's strength
    is the area of its largest bridge, or infinity (always joined) when either:
      - the contact is no narrowing at all: its thickest point (saddle, erosion count) is
        within NECK_PROMINENCE of the shallower part's peak (a bump with no neck, or one
        body cut by the watershed at a digital ripple of the depth map), or
      - one side is not a big object yet: fewer than min_size voxels (basin_size given).
        Shards and fragments glue onto their neighbours, so only necks between big
        objects are ranked by area (Alejandro, 2026-11-16).
    A merged part keeps the larger bridge and the deeper saddle with each common
    neighbour (bridges never add up), the deeper peak and the sum of the sizes.
    So a strength can rise after a merge (pushed again then) or drop when a part grows
    (fixed lazily when popped). Always-joined contacts go deepest saddle first; other
    ties go to the larger saddle, then the lower (id, id) pair: deterministic.

    Returns merge_a, merge_b (int32, one basin of each part) and merge_area (float64, the
    strength at each merge clamped to be non-increasing). Stopping the greedy merge at
    the first strength below A keeps exactly the merges with merge_area >= A.
    joined_only stops at the first finite strength (the always-joined merges only).

    Grey mode (build_grey_hierarchy) passes the saddle grey value as both strength and
    saddle, and level_size / levels: the size compared with min_size is then the part's
    voxels above the contact's saddle (its size at the level where the two separate,
    read at the highest sampled level below the saddle) instead of its whole size.
    """
    peak = basin_peak.astype(np.float64).tolist()
    size = basin_size.astype(np.float64).tolist() if basin_size is not None else None
    min_size = float(min_size)
    # Grey mode: per-part voxel counts above each sampled level (rows summed on merge).
    rows = list(level_size) if (level_size is not None and size is not None) else None
    level_list = levels.tolist() if rows is not None else None

    def size_at(x, saddle):
        if rows is None:
            return size[x]
        k = bisect.bisect_left(level_list, saddle)  # sampled levels below the saddle
        return size[x] if k == 0 else float(rows[x][k - 1])
    # adjacency[x] = {neighbour part: (faces of the largest bridge, deepest saddle)};
    # None once x is merged away.
    adjacency = [None] * (basin_count + 1)
    for a, b, f, sd in zip(contact_a.tolist(), contact_b.tolist(),
                           contact_faces.tolist(), contact_saddle.tolist()):
        if adjacency[a] is None:
            adjacency[a] = {}
        if adjacency[b] is None:
            adjacency[b] = {}
        adjacency[a][b] = (f, sd)
        adjacency[b][a] = (f, sd)

    def priority(x, y):
        # (-strength, -saddle, -area): strongest first; among always-joined contacts the
        # deepest connection first, so a shallow ripple basin joins the body it is part
        # of before a thread that also touches it.
        faces, saddle = adjacency[x][y]
        if (saddle >= min(peak[x], peak[y]) - NECK_PROMINENCE
                or (size is not None and min(size_at(x, saddle), size_at(y, saddle)) < min_size)):
            return (-math.inf, -saddle, -faces)
        return (-float(faces), -saddle, -faces)

    heap = [priority(a, b) + (a, b) for a, b in zip(contact_a.tolist(), contact_b.tolist())]
    heapq.heapify(heap)

    merge_a, merge_b, merge_area = [], [], []
    height = math.inf
    while heap:
        entry = heapq.heappop(heap)
        x, y = entry[3], entry[4]
        if adjacency[x] is None or adjacency[y] is None or y not in adjacency[x]:
            continue  # stale: a part was merged away or the pair already joined
        key = priority(x, y)
        if key != entry[:3]:
            heapq.heappush(heap, key + (x, y))  # a part grew since: re-queue
            continue
        current = -key[0]
        if joined_only and current != math.inf:
            break
        height = min(height, current)
        merge_a.append(x)
        merge_b.append(y)
        merge_area.append(height)
        # Fold the part with fewer contacts into the other (few dict updates).
        keep, gone = (x, y) if len(adjacency[x]) >= len(adjacency[y]) else (y, x)
        del adjacency[keep][gone]
        moved = []
        for nb, (faces, saddle) in adjacency[gone].items():
            if nb == keep:
                continue
            del adjacency[nb][gone]
            old_faces, old_saddle = adjacency[keep].get(nb, (0, -1))
            contact = (max(old_faces, faces), max(old_saddle, saddle))
            adjacency[keep][nb] = contact
            adjacency[nb][keep] = contact
            moved.append(nb)
        adjacency[gone] = None
        peak[keep] = max(peak[keep], peak[gone])
        if size is not None:
            size[keep] += size[gone]
        if rows is not None:
            rows[keep] = rows[keep] + rows[gone]
        # Only contacts that came from `gone` changed id or may have grown: queue them.
        # The other contacts of `keep` can only weaken (keep is deeper and bigger now);
        # fixed when popped.
        for nb in moved:
            lo, hi = (keep, nb) if keep < nb else (nb, keep)
            heapq.heappush(heap, priority(lo, hi) + (lo, hi))
    return (
        np.asarray(merge_a, dtype=np.int32),
        np.asarray(merge_b, dtype=np.int32),
        np.asarray(merge_area, dtype=np.float64),
    )


def hierarchy_signature(hier):
    """Short fingerprint so Apply can refuse clicked basins from another hierarchy."""
    prefix = 'grey:' if hier.get('split_mode') == 'grey' else ''
    return f"{prefix}{hier['basin_count']}:{hier['total_foreground']}:{int(hier['contact_a'].size)}"


def min_piece_voxels(hier, min_piece_percent):
    """Big-object threshold in voxels: min_piece_percent of the foreground (0 = off)."""
    return hier['total_foreground'] * max(0.0, float(min_piece_percent or 0)) / 100.0


def merge_order(hier, min_piece_percent=0.0):
    """
    Merge order of the hierarchy's part graph for this big-object threshold (_merge_order;
    mirrored by cleanupMergeOrder in QuickMeshCanvas.js). Cached on the hierarchy.
    Returns (merge_a, merge_b, merge_area).
    """
    cache = hier.setdefault('_merge_orders', {})
    key = float(min_piece_percent or 0)
    if key not in cache:
        if hier['contact_a'].size:
            cache[key] = _merge_order(
                hier['basin_count'], hier['basin_peak'],
                hier['contact_a'], hier['contact_b'], hier['contact_area'], hier['contact_saddle'],
                basin_size=hier['basin_size'], min_size=min_piece_voxels(hier, key),
                level_size=hier.get('basin_level_size'), levels=hier.get('grey_levels'),
            )
        else:
            cache[key] = (np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float64))
    return cache[key]


def merge_basins(hier, neck_area, min_piece_percent=0.0):
    """
    Piece id (root basin id, the lowest basin id of the piece) for every basin at this
    neck area (voxel faces) and big-object threshold. Index = basin id; 0 = background.
    Replays the merges with merge_area >= neck_area (a prefix: heights are
    non-increasing). Grey mode: neck_area is the split level (grey value) and the merges
    with saddle > level are replayed (two basins stay connected above L only through a
    face whose voxels are both above L). Mirrors mergeCleanupBasins in QuickMeshCanvas.js
    line for line.
    """
    strict = hier.get('split_mode') == 'grey'
    merge_a, merge_b, merge_area = merge_order(hier, min_piece_percent)
    n = hier['basin_count']
    neck_area = float(neck_area)
    # Plain Python lists inside the loop (numpy scalar indexing is ~10x slower there);
    # only basins that touch another basin are ever visited.
    parent = list(range(n + 1))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, h in zip(merge_a.tolist(), merge_b.tolist(), merge_area.tolist()):
        if h < neck_area or (strict and h == neck_area):
            break  # every later merge is lower still
        ra, rb = find(a), find(b)
        if ra != rb:
            root, child = (ra, rb) if ra < rb else (rb, ra)
            parent[child] = root
    # Resolve every basin to its root by pointer jumping (vectorised, same roots as find).
    roots = np.asarray(parent, dtype=np.int64)
    while True:
        jumped = roots[roots]
        if np.array_equal(jumped, roots):
            break
        roots = jumped
    roots[0] = 0
    return roots


def removed_basins(hier, neck_area, use_island_volume_threshold, min_island_volume_percent,
                   manual_basins=None, min_piece_percent=0.0):
    """
    Boolean per basin id (index 0 = background, False): True where Clean mesh removes.

    Automatic (manual_basins is None): the clean_mesh keep rule on the merged pieces:
      % mode: min_voxels = max(1, int(total_foreground * pct / 100.0)), keep pieces with
              size >= min_voxels, none pass -> keep the largest;
      otherwise keep only the largest. One piece or none: nothing removed.
      Largest = biggest size, ties -> lowest root id (clean_mesh's sizes.argmax()).
    Manual (list of clicked basin ids): remove exactly the pieces containing one of them.

    Returns (removed_by_basin, piece_count).
    """
    roots = merge_basins(hier, neck_area, min_piece_percent)
    n = hier['basin_count']
    sizes = np.bincount(roots[1:], weights=hier['basin_size'][1:], minlength=n + 1)
    piece_ids = np.unique(roots[1:])
    piece_count = int(piece_ids.size)
    removed_piece = np.zeros(n + 1, dtype=bool)

    if manual_basins is not None:
        for b in manual_basins:
            b = int(b)
            if 1 <= b <= n:
                removed_piece[roots[b]] = True
    elif piece_count > 1:
        piece_sizes = sizes[piece_ids]
        # Largest first; stable on ascending ids keeps the lowest id first among ties.
        order = np.argsort(-piece_sizes, kind='stable')
        ranked_ids = piece_ids[order]
        ranked_sizes = piece_sizes[order]
        if use_island_volume_threshold:
            min_voxels = max(1, int(hier['total_foreground'] * min_island_volume_percent / 100.0))
            keep = int(np.count_nonzero(ranked_sizes >= min_voxels))
            keep = max(keep, 1)
        else:
            keep = 1
        removed_piece[ranked_ids[keep:]] = True

    removed = removed_piece[roots]
    removed[0] = False
    return removed, piece_count
