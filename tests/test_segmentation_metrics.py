"""Regression tests using synthetic labels and an independent distance calculation."""
import csv
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from scipy.spatial.distance import cdist

import segmentation_metrics as metrics

try:
    import tifffile
except ImportError:
    tifffile = None

ROOT = Path(__file__).resolve().parents[1]


def surface(volume, label, keep, mode):
    """Explicit neighbor-by-neighbor reference implementation."""
    steps = [(0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)]
    if mode == "3d":
        steps.extend([(-1, 0, 0), (1, 0, 0)])
    points = []
    for z, y, x in np.argwhere(volume == label):
        if not keep[z]:
            continue
        for dz, dy, dx in steps:
            q = z + dz, y + dy, x + dx
            if any(i < 0 or i >= size for i, size in zip(q, volume.shape)):
                points.append((z, y, x))
                break
            if keep[q[0]] and volume[q] != label:
                points.append((z, y, x))
                break
    return np.asarray(points, dtype=int).reshape(-1, 3)


def percentile(distances):
    """Sort rather than use the production partitioning/radius optimization."""
    if not len(distances):
        return None
    values = np.sort(distances)
    rank = 0.95 * (len(values) - 1)
    lower, upper = math.floor(rank), math.ceil(rank)
    if math.isinf(values[upper]):
        return math.inf
    return values[lower] + (values[upper] - values[lower]) * (rank - lower)


def directed(a, b, spacing):
    if not len(a):
        return np.empty(0)
    if not len(b):
        return np.full(len(a), np.inf)
    return cdist(a * np.asarray(spacing), b * np.asarray(spacing)).min(axis=1)


def brute_hd95(a, b, spacing, mode, depth):
    if not len(a) and not len(b):
        return (None,) * 4
    if not len(a) or not len(b):
        return (math.inf,) * 4
    if mode == "3d":
        ab = directed(a, b, spacing)
        ba = directed(b, a, spacing)
    else:
        ab = np.concatenate([
            directed(a[a[:, 0] == z, 1:], b[b[:, 0] == z, 1:], spacing[1:])
            for z in range(depth)
        ])
        ba = np.concatenate([
            directed(b[b[:, 0] == z, 1:], a[a[:, 0] == z, 1:], spacing[1:])
            for z in range(depth)
        ])
    forward, backward = percentile(ab), percentile(ba)
    return percentile(np.concatenate((ab, ba))), max(forward, backward), forward, backward


class MetricTests(unittest.TestCase):
    def same(self, observed, expected):
        if expected is None:
            self.assertIsNone(observed)
        elif math.isinf(expected):
            self.assertEqual(observed, expected)
        else:
            self.assertAlmostEqual(observed, expected, places=10)

    def compare_reference(self, gt, pred, labels, keep, mode, spacing):
        rows, confusion = metrics.evaluate_volumes(gt, pred, labels, keep, mode, spacing)
        self.assertEqual(sum(row["voxel_count"] for row in confusion), gt[keep].size)
        for row in confusion:
            ref = ((gt[keep] == row["gt_class_id"]) & (pred[keep] == row["pred_class_id"])).sum()
            self.assertEqual(row["voxel_count"], ref)
        for label_id, row in enumerate(rows, 1):
            a, b = gt[keep] == label_id, pred[keep] == label_id
            tp = int((a & b).sum())
            fp = int((~a & b).sum())
            fn = int((a & ~b).sum())
            for key, numerator, denominator in (
                ("dice", 2 * tp, 2 * tp + fp + fn),
                ("precision", tp, tp + fp),
                ("recall", tp, tp + fn),
                ("iou", tp, tp + fp + fn),
            ):
                self.same(row[key], numerator / denominator if denominator else None)
            a_surface = surface(gt, label_id, keep, mode)
            b_surface = surface(pred, label_id, keep, mode)
            self.assertEqual(row["gt_surface_voxels"], len(a_surface))
            self.assertEqual(row["pred_surface_voxels"], len(b_surface))
            for unit, sp in (("vox", (1, 1, 1)), ("um", spacing)):
                expected = brute_hd95(a_surface, b_surface, sp, mode, len(gt))
                for field, value in zip(("pooled", "max_directional", "gt_to_pred", "pred_to_gt"), expected):
                    self.same(row[f"hd95_{field}_{unit}"], value)

    def test_random_multiclass_volumes(self):
        rng = np.random.default_rng(22)
        for case in range(120):
            shape = tuple(rng.integers(1, 8, size=3))
            k = int(rng.integers(2, 5))
            gt = rng.integers(1, k + 1, size=shape, dtype=np.uint8)
            pred = gt.copy()
            changed = rng.random(shape) < rng.choice([0, 0.03, 0.15, 0.8, 1])
            pred[changed] = rng.integers(1, k + 1, size=int(changed.sum()), dtype=np.uint8)
            if rng.random() < 0.2:
                pred[pred == k] = 1
            if rng.random() < 0.2:
                gt[gt == k] = 1
            keep = rng.random(shape[0]) > 0.25
            if not keep.any():
                keep[0] = True
            for mode, spacing in itertools.product(("2d", "3d"), [(2, 2, 2), (4.2, 1.4, 0.7)]):
                with self.subTest(case=case, mode=mode, spacing=spacing):
                    self.compare_reference(gt, pred, list(map(str, range(1, k + 1))), keep, mode, spacing)

    def test_translated_objects_and_exclusion_gaps(self):
        gt = np.ones((11, 15, 16), dtype=np.uint8)
        gt[2:8, 3:9, 4:12] = 2
        pred = np.ones_like(gt)
        pred[3:9, 3:9, 5:13] = 2
        masks = [np.ones(11, dtype=bool),
                 np.array([1, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1], dtype=bool)]
        for keep, mode, spacing in itertools.product(masks, ("2d", "3d"), [(1, 1, 1), (17, 4, 3)]):
            with self.subTest(mode=mode, spacing=spacing, evaluated=int(keep.sum())):
                self.compare_reference(gt, pred, ["background", "bone", "absent"], keep, mode, spacing)

    def test_radius_escalation(self):
        rng = np.random.default_rng(42)
        shape = (300, 4, 5)
        for case in range(60):
            a = np.unique(rng.integers(0, np.prod(shape), size=100))
            b = np.unique(np.r_[a[:rng.integers(0, 100)], rng.integers(0, np.prod(shape), size=100)])
            for spacing in [(1, 1, 1), (50, 2, 0.5)]:
                with self.subTest(case=case, spacing=spacing):
                    expected = brute_hd95(np.array(np.unravel_index(a, shape)).T,
                                          np.array(np.unravel_index(b, shape)).T, spacing, "3d", shape[0])
                    for value, ref in zip(metrics.hd95_3d(a, b, shape, spacing, 1), expected):
                        self.same(value, ref)

    def test_hd95_zero_with_imperfect_overlap(self):
        gt = np.ones((30, 30, 30), dtype=np.uint8)
        gt[5:25, 5:25, 5:25] = 2
        pred = gt.copy()
        pred[5, 5:15, 5:15] = 1
        rows, _ = metrics.evaluate_volumes(gt, pred, ["background", "bone"],
                                            np.ones(30, dtype=bool), "3d", (5, 5, 5))
        self.assertLess(rows[1]["dice"], 1)
        self.assertEqual(rows[1]["hd95_pooled_vox"], 0)
        self.assertEqual(rows[1]["hd95_max_directional_vox"], 0)

    def test_missing_spacing(self):
        gt = np.ones((2, 4, 4), dtype=np.uint8)
        rows, _ = metrics.evaluate_volumes(gt, gt, ["background"], [True, True], "3d", (None, None, None))
        self.assertIsNone(rows[0]["hd95_pooled_um"])
        self.assertEqual(rows[0]["hd95_pooled_vox"], 0)

    def test_invalid_labels_and_mask(self):
        gt = np.ones((2, 4, 4), dtype=np.uint8)
        pred = gt.copy()
        pred[1, 0, 0] = 0
        # An invalid label must also be rejected on an excluded slice.
        with self.assertRaises(ValueError):
            metrics.evaluate_volumes(gt, pred, ["background"], [True, False], "2d", (1, 1, 1))
        with self.assertRaises(ValueError):
            metrics.evaluate_volumes(gt, gt, ["background"], [False, False], "3d", (1, 1, 1))

    def test_exclusion_file_and_margin(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "exclude.txt"
            path.write_text("# comment\n1, 5 7\n10 # end\n", encoding="utf-8")
            self.assertEqual(metrics.read_holdout_slices(path), [1, 5, 7, 10])
            keep = metrics.keep_mask(12, [1, 5, 7, 10], 1)
            self.assertEqual((np.flatnonzero(~keep) + 1).tolist(), [1, 2, 4, 5, 6, 7, 8, 9, 10, 11])
            for bad in ("0", "1,1", "a", ""):
                path.write_text(bad, encoding="utf-8")
                with self.assertRaises(ValueError):
                    metrics.read_holdout_slices(path)
        with self.assertRaises(ValueError):
            metrics.keep_mask(2, [3], 0)
        with self.assertRaises(ValueError):
            metrics.keep_mask(2, [1, 2], 0)

    def test_output_protection(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            metrics.prepare_output(path, False)
            (path / "metrics.csv").write_text("old", encoding="utf-8")
            with self.assertRaises(ValueError):
                metrics.prepare_output(path, False)
            metrics.prepare_output(path, True)

    def test_rgb_mock_rejected(self):
        from types import SimpleNamespace as NS
        page = NS(ndim=3, shape=(7, 8, 3), axes="YXS", dtype=np.dtype("uint8"),
                  samplesperpixel=3, tags={})
        with self.assertRaises(ValueError):
            metrics.volume_shape(NS(pages=[page], filename="rgb.tif"))


@unittest.skipIf(tifffile is None, "tifffile not installed")
class TIFFIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.data = self.folder / "scans"
        self.data.mkdir()
        self.gt = np.ones((7, 8, 9), dtype=np.uint8)
        self.gt[:, 2:6, 2:6] = 2
        self.pred = self.gt.copy()
        self.pred[2:5, :, :] = 1

    def tearDown(self):
        self.temp.cleanup()

    def save(self, filename, data, **kwargs):
        tifffile.imwrite(self.data / filename, data, **kwargs)

    def cli(self, *args):
        return subprocess.run([sys.executable, str(ROOT / "segmentation_metrics.py"),
                               "--data-dir", str(self.data), "--gt", "gt.tif",
                               "--labels", "background,bone", *map(str, args)],
                              capture_output=True, text=True, check=False)

    def test_exclusion_spacing_and_output_replacement(self):
        for filename, data in (("gt.tif", self.gt), ("pred.tif", self.pred)):
            self.save(filename, data, photometric="minisblack")
        (self.data / "exclude.txt").write_text("4\n", encoding="utf-8")
        out = self.folder / "results"
        args = ("--domain", "exclude", "--exclude-slices", "exclude.txt",
                "--exclude-margin", "1", "--hd95", "2d",
                "--spacing-um", "8", "4", "3", "--output-dir", str(out))
        p = self.cli(*args)
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        with (out / "metrics.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 2)
        self.assertEqual(float(rows[1]["dice"]), 1)
        self.assertEqual(float(rows[1]["hd95_pooled_um"]), 0)
        self.assertEqual(rows[1]["spacing_source"], "override")
        self.assertEqual(float(rows[1]["gt_z_um"]), 8)
        self.assertEqual(int(rows[1]["evaluated_slices"]), 4)
        self.assertEqual(metrics.read_holdout_slices(out / "excluded_slices.txt"), [3, 4, 5])
        meta = json.loads((out / "run_metadata.json").read_text())
        self.assertEqual(meta["excluded_slices_1_based"], [3, 4, 5])
        self.assertEqual(meta["spacing_override_zyx_um"], [8, 4, 3])
        self.assertNotEqual(self.cli(*args).returncode, 0)
        replaced = self.cli("--output-dir", out, "--overwrite")
        self.assertEqual(replaced.returncode, 0, replaced.stderr + replaced.stdout)
        self.assertFalse((out / "excluded_slices.txt").exists())

    def test_ome_calibration(self):
        self.save("gt.tif", self.gt, photometric="minisblack", ome=True,
                  metadata={"axes": "ZYX", "PhysicalSizeX": 3, "PhysicalSizeY": 4, "PhysicalSizeZ": 8,
                            "PhysicalSizeXUnit": "µm", "PhysicalSizeYUnit": "µm", "PhysicalSizeZUnit": "µm"})
        with tifffile.TiffFile(self.data / "gt.tif") as tiff:
            self.assertEqual(metrics.volume_shape(tiff), self.gt.shape)
            self.assertEqual(metrics.spacing_metadata(tiff), (8, 4, 3))

    def test_rgb_tiff_rejected(self):
        self.save("gt.tif", np.ones((8, 9, 3), dtype=np.uint8), photometric="rgb")
        self.save("pred.tif", self.pred, photometric="minisblack")
        result = self.cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("grayscale", result.stderr)

    def test_multiple_prediction_files(self):
        for filename, data in (("gt.tif", self.gt), ("pred_a.tif", self.pred), ("pred_b.tif", self.gt)):
            self.save(filename, data, photometric="minisblack")
        result = self.cli("--jobs", 2)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        with (self.data / "metrics" / "metrics.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 4)
        self.assertEqual({row["prediction"] for row in rows}, {"pred_a.tif", "pred_b.tif"})


if __name__ == "__main__":
    unittest.main()
