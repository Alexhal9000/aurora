"""Landmark export frame: exported landmarks overlay Download Mesh, in every subject type.

Aurora stores voxel-subject landmarks in the volume's (Z, Y, X) array order and
preserved-mesh landmarks in the mesh's (X, Y, Z) frame. Download Mesh writes voxel meshes
in (X, Y, Z) (axes 0 and 2 swapped), so every landmark export swaps voxel subjects the
same way (coordinateFrames.landmark_positions_to_export_frame) and per-subject landmark
files are swapped back on upload (ui_src/components/aurora/landmarkExportFrame.js).

These tests build a small mixed project from one chiral shape (a tripod with arms of
three different lengths: its mirror image cannot be rotated onto it) as
  • Tiff       — an image-stack subject, volume stored (Z, Y, X) like a TIFF folder,
  • Voxelized  — the same mesh voxelized by Aurora's own extraction code,
  • Mesh       — the same mesh kept as a preserved PLY,
then run the real views (SnapToMesh, Download Mesh, every landmark export, upload) and
check that
  1. each subject's exported landmarks sit on its downloaded mesh (old frame: they don't),
  2. all subjects' exports superimpose with a proper rotation (old frame: mirrored),
  3. re-uploading an exported file lands exactly where it came from,
  4. distances and preserved-mesh exports are unchanged.

Run from Aurora/AuroraClient:  python -m pytest pipeline/tests/test_landmark_export_frame.py -q
"""
import csv
import io
import json
import os
import shutil
import tempfile
import unittest
import zipfile

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "AuroraClient.settings")
import django  # noqa: E402

django.setup()

import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from rest_framework.test import APIRequestFactory  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from skimage import measure  # noqa: E402

from pipeline.coordinateFrames import (  # noqa: E402
    landmark_export_swaps_xz,
    landmark_positions_to_export_frame,
    swap_landmark_position_xz,
)
from pipeline.rigidAlignment import ExportInvertedLandmarksView  # noqa: E402
from pipeline.views import (  # noqa: E402
    ExportLandmarksBundleView,
    ExportLandmarksJsonView,
    ExportLandmarksView,
    ExtractScansView,
    PhysicallyAccurateMeshView,
    SnapToMeshView,
    UploadLandmarksView,
)

VOXEL = 0.05  # mm, a typical micro-CT spacing
PAD = ExtractScansView.MESH_VOXEL_PADDING

# Landmarks on the tripod in physical (X, Y, Z) voxel-index units: the three arm tips,
# the back face of the corner and two side points. Snapping moves them onto the surface.
# Arms are long enough that a mirrored landmark set sits ~7 voxels off the surface on
# average (the upload mismatch gate is 3 voxels).
PHYSICAL_POINTS_IDX = np.array([
    [43.5, 10.0, 10.0],
    [10.0, 25.5, 10.0],
    [10.0, 10.0, 15.5],
    [8.0, 10.0, 10.0],
    [30.0, 12.0, 10.0],
    [12.0, 20.0, 10.0],
])


def tripod_volume(n=52, origin=8, thickness=4, lengths=(36, 18, 8)):
    """uint8 volume indexed [x, y, z]: three arms of different lengths from one corner."""
    vol = np.zeros((n, n, n), dtype=np.uint8)
    o, t = origin, thickness
    vol[o:o + lengths[0], o:o + t, o:o + t] = 255
    vol[o:o + t, o:o + lengths[1], o:o + t] = 255
    vol[o:o + t, o:o + t, o:o + lengths[2]] = 255
    return vol


def file_frame_to_storage(landmark_map, preserved_mesh):
    """Python mirror of landmarkFileFrameToStorage (landmarkExportFrame.js) for uploads."""
    if preserved_mesh:
        return landmark_map
    return {
        key: {**value, 'position': swap_landmark_position_xz(value['position'])}
        for key, value in landmark_map.items()
    }


def proper_procrustes_rms(a, b):
    """RMS after the best translation + proper rotation (no reflection) of a onto b."""
    a = np.asarray(a, dtype=np.float64) - np.mean(a, axis=0)
    b = np.asarray(b, dtype=np.float64) - np.mean(b, axis=0)
    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.eye(3)
    d[2, 2] = np.sign(np.linalg.det(u @ vt))
    rotation = u @ d @ vt
    return float(np.sqrt(np.mean(np.sum((a @ rotation - b) ** 2, axis=1))))


def read_ply_vertices(data):
    mesh = trimesh.load(io.BytesIO(data), file_type='ply', process=False)
    return np.asarray(mesh.vertices, dtype=np.float64)


def landmark_rows_to_points(row, n_landmarks):
    points = []
    for i in range(n_landmarks):
        points.append([float(row[f'landmark_{i}_{axis}']) for axis in 'xyz'])
    return np.asarray(points)


class LandmarkExportFrameHelpersTest(unittest.TestCase):
    """The frame helpers themselves (no project needed)."""

    def test_voxel_subjects_swap_preserved_meshes_do_not(self):
        self.assertTrue(landmark_export_swaps_xz({'name': 'a', 'voxel_size': 0.05}))
        self.assertTrue(landmark_export_swaps_xz({'is_mesh': True, 'voxelized': True}))
        self.assertFalse(landmark_export_swaps_xz({'is_mesh': True, 'voxelized': False}))
        self.assertTrue(landmark_export_swaps_xz(None))

    def test_swap_is_a_permutation_and_its_own_inverse(self):
        pts = {'landmark_0': [1.0, 2.0, 3.0], 'semi_landmark_1': [4.0, 5.0, 6.0, 'extra']}
        out = landmark_positions_to_export_frame(pts, {})
        self.assertEqual(out['landmark_0'], [3.0, 2.0, 1.0])
        self.assertEqual(out['semi_landmark_1'], [6.0, 5.0, 4.0, 'extra'])
        self.assertEqual(landmark_positions_to_export_frame(out, {}), pts)
        self.assertEqual(pts['landmark_0'], [1.0, 2.0, 3.0])  # input not modified

    def test_preserved_mesh_and_non_points_unchanged(self):
        preserved = {'is_mesh': True, 'voxelized': False}
        pts = {'landmark_0': [1.0, 2.0, 3.0], 'odd': [1.0], 'name': 'x'}
        self.assertEqual(landmark_positions_to_export_frame(pts, preserved), pts)
        out = landmark_positions_to_export_frame(pts, {})
        self.assertEqual(out['odd'], [1.0])
        self.assertEqual(out['name'], 'x')

    def test_swap_keeps_distances(self):
        rng = np.random.default_rng(0)
        pts = rng.normal(size=(20, 3))
        swapped = pts[:, [2, 1, 0]]
        self.assertTrue(np.allclose(
            np.linalg.norm(pts[:, None] - pts[None], axis=2),
            np.linalg.norm(swapped[:, None] - swapped[None], axis=2),
        ))


class LandmarkExportFrameProjectTest(unittest.TestCase):
    """End to end on a small mixed project through the real views."""

    @classmethod
    def setUpClass(cls):
        cls.factory = APIRequestFactory()
        cls.tmp = tempfile.mkdtemp(prefix='aurora_lm_frame_')
        cls.directory = os.path.join(cls.tmp, 'MixedProject')
        os.makedirs(os.path.join(cls.directory, 'extracted'))

        physical = tripod_volume()  # [x, y, z]
        cls.physical_points = PHYSICAL_POINTS_IDX * VOXEL  # mm, (X, Y, Z)
        cls.n_landmarks = len(PHYSICAL_POINTS_IDX)

        # Preserved mesh: the tripod surface in (X, Y, Z) mm.
        verts, faces, _, _ = measure.marching_cubes(
            physical.astype(np.float32), level=127, spacing=(VOXEL, VOXEL, VOXEL)
        )
        cls.mesh = trimesh.Trimesh(verts, faces[:, ::-1], process=False)

        # 1. Tiff: image-stack storage is (Z, Y, X).
        cls._write_voxel_subject('Tiff', np.ascontiguousarray(np.swapaxes(physical, 0, 2)),
                                 threshold=127, metadata={'original_format': 'TIFF Folder'})
        tiff_rough = cls.physical_points[:, [2, 1, 0]]  # what the viewer saves (Z, Y, X)
        cls._write_landmarks('Tiff', tiff_rough)
        cls._post(SnapToMeshView, {'directory': cls.directory, 'filename': 'Tiff', 'edit': None})

        # 2. Voxelized: Aurora's own mesh voxelization (stores (Z, Y, X) with padding).
        matrix, _warning = ExtractScansView()._voxelize_mesh_to_volume(cls.mesh.copy(), VOXEL)
        cls._write_voxel_subject('Voxelized', matrix, threshold=32767,
                                 metadata={'original_format': 'PLY', 'is_mesh': True,
                                           'voxelized': True})
        grid_origin = cls.mesh.voxelized(VOXEL).transform[:3, 3]  # voxel (0,0,0) centre, mm
        vox_idx_xyz = (cls.physical_points - grid_origin) / VOXEL + PAD
        cls._write_landmarks('Voxelized', vox_idx_xyz[:, [2, 1, 0]] * VOXEL)
        cls._post(SnapToMeshView, {'directory': cls.directory, 'filename': 'Voxelized', 'edit': None})

        # 3. Mesh: preserved PLY; landmarks on its nearest vertices, (X, Y, Z).
        scan_dir = cls._scan_dir('Mesh')
        cls.mesh.export(os.path.join(scan_dir, 'Mesh.ply'))
        cls._write_metadata('Mesh', {'original_format': 'PLY', 'is_mesh': True,
                                     'voxelized': False, 'mesh_file': 'Mesh.ply',
                                     'voxel_size': VOXEL})
        on_mesh = verts[cKDTree(verts).query(cls.physical_points)[1]]
        cls._write_landmarks('Mesh', on_mesh)

        cls.stored = {name: cls._read_stored(name) for name in ('Tiff', 'Voxelized', 'Mesh')}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    # --- project helpers ----------------------------------------------------------
    @classmethod
    def _scan_dir(cls, name):
        path = os.path.join(cls.directory, 'extracted', name)
        os.makedirs(path, exist_ok=True)
        return path

    @classmethod
    def _write_metadata(cls, name, extra):
        metadata = {'name': name, 'faulty': False}
        metadata.update(extra)
        with open(os.path.join(cls._scan_dir(name), f'{name}.json'), 'w') as jf:
            json.dump(metadata, jf, indent=4)

    @classmethod
    def _write_voxel_subject(cls, name, volume, threshold, metadata):
        nib.save(nib.Nifti1Image(volume, np.diag([VOXEL, VOXEL, VOXEL, 1.0])),
                 os.path.join(cls._scan_dir(name), f'{name}.nii.gz'))
        extra = {'voxel_size': VOXEL, 'threshold': threshold}
        extra.update(metadata)
        cls._write_metadata(name, extra)

    @classmethod
    def _write_landmarks(cls, name, positions):
        entries = [{'position': [float(c) for c in p], 'landmark_type': 'main'} for p in positions]
        with open(os.path.join(cls._scan_dir(name), f'{name}_landmarks.json'), 'w') as jf:
            json.dump(entries, jf, indent=4)

    @classmethod
    def _read_stored(cls, name):
        with open(os.path.join(cls._scan_dir(name), f'{name}_landmarks.json')) as jf:
            return np.asarray([lm['position'] for lm in json.load(jf)], dtype=np.float64)

    @classmethod
    def _post(cls, view_cls, data, expect=200):
        request = cls.factory.post('/', data, format='json')
        response = view_cls.as_view()(request)
        if hasattr(response, 'render') and not getattr(response, 'streaming', False):
            response.render()
        if expect is not None and response.status_code != expect:
            body = getattr(response, 'data', None)
            raise AssertionError(f'{view_cls.__name__} -> {response.status_code}: {body}')
        return response

    @staticmethod
    def _body(response):
        if getattr(response, 'streaming', False):
            return b''.join(response.streaming_content)
        return response.content

    def _download_mesh(self, name):
        response = self._post(PhysicallyAccurateMeshView,
                              {'directory': self.directory, 'filename': name, 'edit': None})
        return read_ply_vertices(self._body(response))

    def _bundle(self):
        response = self._post(ExportLandmarksBundleView,
                              {'directory': self.directory, 'rescale': False})
        files = zipfile.ZipFile(io.BytesIO(self._body(response)))
        return {name: files.read(name).decode() for name in files.namelist()}

    def _csv_points(self, text):
        rows = {row['Subject']: row for row in csv.DictReader(io.StringIO(text))}
        return {name: landmark_rows_to_points(row, self.n_landmarks) for name, row in rows.items()}

    def _all_exports(self):
        """{export name: {subject: Nx3 points}} for every project-wide landmark export."""
        exports = {}
        bundle = self._bundle()
        coords = [name for name in bundle if name.endswith('_landmarks.csv')]
        self.assertEqual(len(coords), 1, bundle.keys())
        exports['bundle_csv'] = self._csv_points(bundle[coords[0]])
        exports['csv'] = self._csv_points(self._body(self._post(
            ExportLandmarksView, {'directory': self.directory})).decode())
        exports['pre_alignment_csv'] = self._csv_points(self._body(self._post(
            ExportInvertedLandmarksView, {'directory': self.directory})).decode())
        payload = json.loads(self._body(self._post(
            ExportLandmarksJsonView, {'directory': self.directory, 'rescale': False})))
        exports['json'] = {
            name: np.asarray([lms[f'landmark_{i}'] for i in range(self.n_landmarks)], float)
            for name, lms in payload.items()
        }
        return exports

    # --- tests -------------------------------------------------------------------
    def test_snap_kept_voxel_landmarks_in_storage_order(self):
        """Sanity check on the fixture: snapped storage is (Z, Y, X) on the unswapped surface."""
        for name, threshold in (('Tiff', 127), ('Voxelized', 32767)):
            vol = nib.load(os.path.join(self._scan_dir(name), f'{name}.nii.gz')).get_fdata()
            verts, _, _, _ = measure.marching_cubes(vol, level=threshold,
                                                    spacing=(VOXEL, VOXEL, VOXEL))
            dist = cKDTree(verts).query(self.stored[name])[0]
            self.assertLess(dist.max(), 1.0 * VOXEL, name)

    def test_every_export_sits_on_downloaded_mesh(self):
        exports = self._all_exports()
        for name in ('Tiff', 'Voxelized', 'Mesh'):
            tree = cKDTree(self._download_mesh(name))
            for export_name, points_by_subject in exports.items():
                points = points_by_subject[name]
                dist = tree.query(points)[0]
                self.assertLess(dist.max(), 0.5 * VOXEL,
                                f'{export_name}/{name}: {dist.max() / VOXEL:.2f} voxels off the mesh')
            if name != 'Mesh':
                # Before this change exports were the stored (Z, Y, X) order: far off the mesh.
                old_dist = tree.query(self.stored[name])[0]
                self.assertGreater(old_dist.max(), 5 * VOXEL, name)

    def test_exports_are_stored_values_in_export_frame(self):
        exports = self._all_exports()
        for export_name, points_by_subject in exports.items():
            np.testing.assert_allclose(points_by_subject['Tiff'], self.stored['Tiff'][:, [2, 1, 0]],
                                       err_msg=export_name)
            np.testing.assert_allclose(points_by_subject['Voxelized'],
                                       self.stored['Voxelized'][:, [2, 1, 0]], err_msg=export_name)
            np.testing.assert_allclose(points_by_subject['Mesh'], self.stored['Mesh'],
                                       err_msg=export_name)

    def test_mixed_project_exports_share_handedness(self):
        exports = self._all_exports()['bundle_csv']
        mesh = exports['Mesh']
        for name in ('Tiff', 'Voxelized'):
            rms = proper_procrustes_rms(exports[name], mesh)
            self.assertLess(rms, 1.5 * VOXEL, f'{name}: {rms / VOXEL:.2f} voxels')
            mirrored = proper_procrustes_rms(self.stored[name], mesh)
            self.assertGreater(mirrored, 2.5 * VOXEL, f'{name} old frame should be mirrored')

    def test_distances_unchanged_by_frame(self):
        bundle = self._bundle()
        surface = [name for name in bundle if name.endswith('_current_surface_distances.csv')]
        self.assertEqual(len(surface), 1, bundle.keys())
        rows = {row['Subject']: row for row in csv.DictReader(io.StringIO(bundle[surface[0]]))}
        for name in ('Tiff', 'Voxelized'):
            with open(os.path.join(self._scan_dir(name), f'{name}_landmark_distances.json')) as jf:
                stored = json.load(jf)['distances']
            exported = [float(rows[name][f'landmark_{i}']) for i in range(len(stored))]
            np.testing.assert_allclose(exported, stored, err_msg=name)

    def test_reupload_of_export_lands_where_it_came_from(self):
        payload = json.loads(self._body(self._post(
            ExportLandmarksJsonView, {'directory': self.directory, 'rescale': False})))
        for name, preserved in (('Tiff', False), ('Voxelized', False), ('Mesh', True)):
            before = self.stored[name].copy()
            file_map = {
                str(i): {'position': payload[name][f'landmark_{i}'], 'landmark_type': 'main'}
                for i in range(self.n_landmarks)
            }
            if not preserved:
                # Without the upload swap the file frame does not fit the subject's surface.
                response = self._post(UploadLandmarksView, {
                    'directory': self.directory, 'filename': name, 'edit': None,
                    'landmarks': file_map, 'action': 'validate'}, expect=None)
                self.assertEqual(response.status_code, 409, f'{name}: {getattr(response, "data", None)}')
            self._post(UploadLandmarksView, {
                'directory': self.directory, 'filename': name, 'edit': None,
                'landmarks': file_frame_to_storage(file_map, preserved), 'action': 'validate'})
            np.testing.assert_allclose(self._read_stored(name), before, atol=1e-9, err_msg=name)

    def test_landmark_files_on_disk_not_changed_by_exports(self):
        self._all_exports()
        for name in ('Tiff', 'Voxelized', 'Mesh'):
            np.testing.assert_array_equal(self._read_stored(name), self.stored[name])


if __name__ == '__main__':
    unittest.main()
