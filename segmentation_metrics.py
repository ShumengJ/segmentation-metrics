#!/usr/bin/env python3
"""Score labeled segmentation TIFFs.

One ground-truth TIFF is compared with every other TIFF in a folder. Each
prediction is reported on its own. Two choices control the score:

  --domain full|exclude   all slices, or slices remaining after an exclusion file
  --hd95 3d|2d            one 3D surface distance, or 2D distances pooled across slices

Excluded slices are 1-based indices in a text file. They are used only with
--domain exclude. --exclude-margin widens each listed slice by that many
neighbors on either side (0 leaves the list unchanged; 2 removes s-2 through s+2).

Every voxel must already be labeled. Label values are 1, 2, 3, ... in the same
order as --labels.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
from importlib.metadata import version
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree

__version__ = "0.1.0"
BATCH = 250_000
TIFF_SUFFIXES = {".tif", ".tiff"}
METRIC_FIELDS = (
    "dataset", "prediction", "domain", "hd95", "holdout_file", "holdout_margin",
    "class_id", "class", "dice", "precision", "recall", "iou",
    "hd95_pooled_vox", "hd95_max_directional_vox", "hd95_gt_to_pred_vox", "hd95_pred_to_gt_vox",
    "hd95_pooled_um", "hd95_max_directional_um", "hd95_gt_to_pred_um", "hd95_pred_to_gt_um",
    "gt_voxels", "pred_voxels", "true_positive_voxels", "false_positive_voxels", "false_negative_voxels",
    "gt_surface_voxels", "pred_surface_voxels", "evaluated_slices", "excluded_slices", "evaluated_voxels",
    "gt_z_um", "gt_y_um", "gt_x_um", "z_spacing_inferred", "spacing_source",
    "ground_truth",
)
CONFUSION_FIELDS = (
    "dataset", "prediction", "domain", "gt_class_id", "gt_class",
    "pred_class_id", "pred_class", "voxel_count", "ground_truth",
)


def rank95(n):
    """Index pair and remainder for a linear 95th percentile of n values."""
    lo, frac = divmod(95 * (n - 1), 100)
    return lo, lo + bool(frac), frac


def percentile95(values):
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    if n == 0:
        return None
    lo, hi, frac = rank95(n)
    if lo == hi:
        values.partition(lo)
        upper = float(values[lo])
        return upper if math.isfinite(upper) else math.inf
    values.partition((lo, hi))
    lower, upper = float(values[lo]), float(values[hi])
    if not math.isfinite(upper):
        return math.inf
    return lower + (upper - lower) * frac / 100


def values95(nonzero, n_zero, n):
    """95th percentile when `n_zero` exact matches were stored separately as zeros."""
    lo, hi, frac = rank95(n)
    if hi < n_zero:
        return 0.0
    if lo == hi:
        nonzero.partition(hi - n_zero)
    else:
        nonzero.partition((max(0, lo - n_zero), hi - n_zero))
    upper = float(nonzero[hi - n_zero])
    lower = 0.0 if lo < n_zero else float(nonzero[lo - n_zero])
    if not math.isfinite(upper):
        raise ArithmeticError("HD95 rank was not resolved")
    return lower + (upper - lower) * frac / 100


def read_holdout_slices(path):
    """Read 1-based slice indices. Commas, spaces, and newlines all separate indices."""
    path = Path(path)
    slices = []
    seen = set()
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"Could not read exclusion file {path}: {exc.strerror}") from exc
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        for token in line.replace(",", " ").split():
            if not token.isdigit():
                raise ValueError(f"{path}:{lineno}: expected a positive slice number, got {token!r}")
            value = int(token)
            if value < 1:
                raise ValueError(f"{path}:{lineno}: slice numbers start at 1, got {value}")
            if value in seen:
                raise ValueError(f"{path}:{lineno}: duplicate excluded slice {value}")
            seen.add(value)
            slices.append(value)
    if not slices:
        raise ValueError(f"{path} does not list any excluded slices")
    return slices


def keep_mask(depth, centers, margin):
    """True for slices that remain after expanding each center by `margin` on both sides."""
    if margin < 0:
        raise ValueError("--exclude-margin must be 0 or greater")
    if depth < 1:
        raise ValueError("volume has no slices")
    keep = np.ones(depth, dtype=bool)
    for center in centers:
        if not 1 <= center <= depth:
            raise ValueError(f"excluded slice {center} is outside this volume (1..{depth})")
        first = max(1, center - margin)
        last = min(depth, center + margin)
        keep[first - 1:last] = False
    if not np.any(keep):
        raise ValueError("exclusion mask removed every slice; lower the margin or list fewer slices")
    return keep


def spacing_metadata(tiff):
    """Return z, y, x spacing in µm. Missing values are None."""
    tags = tiff.pages[0].tags
    units = {2: 25400.0, 3: 10000.0}
    xy_scale = units.get(int(tags["ResolutionUnit"].value)) if "ResolutionUnit" in tags else None
    ij = tiff.imagej_metadata or {}
    lengths = {
        "um": 1.0, "µm": 1.0, "μm": 1.0, "micron": 1.0,
        "nm": 0.001, "mm": 1000.0, "cm": 10000.0, "m": 1_000_000.0,
    }
    ij_scale = lengths.get(str(ij.get("unit", "")).lower())
    z = float(ij["spacing"]) * ij_scale if ij_scale and "spacing" in ij else None
    out = [z]
    for axis in ("Y", "X"):
        tag = tags.get(f"{axis}Resolution")
        unit = xy_scale if xy_scale is not None else ij_scale
        out.append(unit * tag.value[1] / tag.value[0] if unit and tag and tag.value[0] else None)
    if tiff.ome_metadata:
        pixels = ET.fromstring(tiff.ome_metadata).find(".//{*}Pixels")
        if pixels is not None:
            for i, axis in enumerate("ZYX"):
                name = f"PhysicalSize{axis}"
                unit = lengths.get(pixels.get(f"{name}Unit", "µm"))
                if unit is not None and name in pixels.attrib:
                    out[i] = float(pixels.attrib[name]) * unit
    return tuple(v if v is not None and v > 0 and math.isfinite(v) else None for v in out)


def with_isotropic_z(spacing):
    """Fill a missing Z spacing from X when X and Y are equal and known."""
    z, y, x = spacing
    if z is None and x is not None and x == y:
        return (x, y, x), True
    return (z, y, x), False


def open_tiff(path):
    """Import the TIFF reader only when file-based scoring is requested."""
    try:
        from tifffile import TiffFile
    except ImportError as exc:
        raise ValueError("TIFF reading requires tifffile; install requirements.txt") from exc
    return TiffFile(path)


def validate_page(page, name, z, expected_shape):
    orientation = page.tags.get("Orientation")
    if (page.shape != expected_shape or page.dtype != np.uint8 or page.samplesperpixel != 1
            or (orientation is not None and int(orientation.value) != 1)):
        raise ValueError(f"{name} slice {z}: expected an upright uint8 grayscale page "
                         f"with shape {expected_shape}")


def volume_shape(tiff):
    if not len(tiff.pages):
        raise ValueError(f"{tiff.filename}: no TIFF pages")
    page = tiff.pages[0]
    if len(tiff.pages) == 1 and page.ndim == 3:
        depth, height, width = page.shape
        if page.axes != "ZYX":
            raise ValueError(f"{tiff.filename}: expected a grayscale ZYX volume; got axes {page.axes}")
        shape = (int(depth), int(height), int(width))
        validate_page(page, tiff.filename, 1, shape)
    elif page.ndim != 2:
        raise ValueError(f"{tiff.filename} slice 1: expected a 2D page or a single 3D volume")
    else:
        shape = (len(tiff.pages), int(page.shape[0]), int(page.shape[1]))
        validate_page(page, tiff.filename, 1, shape[1:])
    if tiff.ome_metadata or tiff.imagej_metadata:
        # Do not silently treat time points, channels, or unrepresented
        # metadata-only planes as additional Z slices.
        series = tiff.series
        if len(series) != 1:
            raise ValueError(f"{tiff.filename}: expected exactly one grayscale image series")
        image = series[0]
        if any(axis not in "ZYX" and size > 1 for axis, size in zip(image.axes, image.shape)):
            raise ValueError(f"{tiff.filename}: unsupported multidimensional axes {image.axes}")
        if math.prod(image.shape) != math.prod(shape):
            raise ValueError(f"{tiff.filename}: metadata shape {image.shape} differs from TIFF page volume {shape}")
    return shape


def iter_planes(tiff, shape):
    depth, height, width = shape
    if len(tiff.pages) == 1 and tiff.pages[0].ndim == 3:
        validate_page(tiff.pages[0], tiff.filename, 1, shape)
        volume = np.ascontiguousarray(tiff.pages[0].asarray())
        if volume.shape != shape or volume.dtype != np.uint8:
            raise ValueError(f"{tiff.filename}: expected uint8 shape {shape}")
        for plane in volume:
            yield plane
        return
    for z, page in enumerate(tiff.pages, 1):
        validate_page(page, tiff.filename, z, (height, width))
        yield np.ascontiguousarray(page.asarray())
    if z != depth:
        raise ValueError(f"{tiff.filename}: expected {depth} slices, read {z}")


def require_labels(plane, n_classes, name, z):
    if plane.dtype != np.uint8 or plane.ndim != 2:
        raise ValueError(f"{name} slice {z}: expected a uint8 plane")
    if plane.size and (int(plane.min()) < 1 or int(plane.max()) > n_classes):
        found = np.unique(plane).tolist()
        raise ValueError(
            f"{name} slice {z}: every voxel must be labeled from 1 to {n_classes}, found {found}"
        )


def add_confusion(dest, gt, pred, n_classes):
    pairs = ((gt.astype(np.int32) - 1) * n_classes + (pred.astype(np.int32) - 1))
    dest += np.bincount(pairs.ravel(), minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def planar_edge(labels):
    """Pixels on the slice border or touching a different label across an edge."""
    height, width = labels.shape
    edge = np.zeros((height, width), dtype=bool)
    edge[0, :] = True
    edge[-1, :] = True
    edge[:, 0] = True
    edge[:, -1] = True
    if height > 1:
        differ = labels[1:, :] != labels[:-1, :]
        edge[1:, :] |= differ
        edge[:-1, :] |= differ
    if width > 1:
        differ = labels[:, 1:] != labels[:, :-1]
        edge[:, 1:] |= differ
        edge[:, :-1] |= differ
    return edge


def surface_mask(prev, center, nxt, keep_prev, keep_next):
    """3D face boundary of each label.

    The outer faces of the full stack are boundaries. A neighbor slice that was
    held out is not: it does not open a new face on the remaining stack.
    """
    edge = planar_edge(center)
    if keep_prev:
        edge |= np.ones(center.shape, dtype=bool) if prev is None else (prev != center)
    if keep_next:
        edge |= np.ones(center.shape, dtype=bool) if nxt is None else (nxt != center)
    return edge


def class_indices(mask, plane, n_classes):
    points = np.flatnonzero(mask)
    labels = plane.ravel()[points]
    return [points[labels == label] for label in range(1, n_classes + 1)]


def flatten(chunks, area):
    """Stack per-slice indices into original-volume coordinates, keeping the real z gaps."""
    total = sum(len(chunk) for chunk in chunks if chunk is not None)
    flat = np.empty(total, dtype=np.int64)
    start = 0
    for z, chunk in enumerate(chunks):
        if chunk is None or len(chunk) == 0:
            continue
        stop = start + len(chunk)
        flat[start:stop] = np.int64(z) * area + chunk
        start = stop
    return flat


def pull_pair(gt_iter, pred_iter, shape, n_classes, z):
    gt = next(gt_iter, None)
    pred = next(pred_iter, None)
    if gt is None and pred is None:
        return None
    if gt is None or pred is None:
        raise ValueError("ground truth and prediction have different numbers of slices")
    height, width = shape[1:]
    if gt.shape != (height, width) or pred.shape != (height, width):
        raise ValueError(f"slice {z}: ground truth shape {gt.shape} and prediction shape {pred.shape} differ")
    require_labels(gt, n_classes, "ground truth", z)
    require_labels(pred, n_classes, "prediction", z)
    return gt, pred


def scan(gt_planes, pred_planes, shape, n_classes, keep, mode, progress=None):
    depth, height, width = shape
    confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
    chunks = [[[None] * depth for _ in range(n_classes)] for _ in range(2)]
    gt_iter, pred_iter = iter(gt_planes), iter(pred_planes)
    previous = None
    current = pull_pair(gt_iter, pred_iter, shape, n_classes, 1)
    following = pull_pair(gt_iter, pred_iter, shape, n_classes, 2 if current is not None else 1)
    z = 0
    while current is not None:
        if z >= depth:
            raise ValueError(f"volume has more than {depth} slices")
        if keep[z]:
            add_confusion(confusion, current[0], current[1], n_classes)
            keep_prev = z == 0 or bool(keep[z - 1])
            keep_next = z + 1 == depth or bool(keep[z + 1])
            for side in range(2):
                plane = current[side]
                if mode == "2d":
                    mask = planar_edge(plane)
                else:
                    prev = None if previous is None else previous[side]
                    nxt = None if following is None else following[side]
                    mask = surface_mask(prev, plane, nxt, keep_prev, keep_next)
                for label, indices in enumerate(class_indices(mask, plane, n_classes)):
                    chunks[side][label][z] = indices
        z += 1
        if progress and (z % 300 == 0 or z == depth):
            progress(f"scanned {z}/{depth} slices")
        previous, current = current, following
        following = pull_pair(gt_iter, pred_iter, shape, n_classes, z + 2)
    if z != depth:
        raise ValueError(f"volume ended at slice {z}, expected {depth}")
    expected = int(keep.sum()) * height * width
    if int(confusion.sum()) != expected:
        raise ValueError(f"confusion matrix covers {int(confusion.sum())} voxels, expected {expected}")
    return confusion, chunks


def coordinates(indices, shape, spacing):
    rows, xs = np.divmod(indices, shape[2])
    zs, ys = np.divmod(rows, shape[1])
    coords = np.empty((len(indices), 3), dtype=np.float64)
    coords[:, 0], coords[:, 1], coords[:, 2] = zs, ys, xs
    coords *= spacing
    return coords


def indices_missing_from(source, target):
    """Sorted `source` indices that do not occur in sorted `target`."""
    if len(source) == 0 or len(target) == 0:
        return np.array(source, dtype=np.int64, copy=True)
    pos = np.searchsorted(target, source)
    valid = pos < len(target)
    matched = np.zeros(len(source), dtype=bool)
    matched[valid] = target[pos[valid]] == source[valid]
    return source[~matched]


def _query(tree, points, bound, workers):
    kwargs = {"eps": 0, "distance_upper_bound": bound, "workers": workers}
    try:
        return tree.query(points, **kwargs)[0]
    except TypeError:
        kwargs.pop("workers")
        return tree.query(points, **kwargs)[0]


def hd95_3d(gt, pred, shape, spacing, workers):
    """Pooled and directional 95th percentiles of exact 3D surface distances."""
    if len(gt) == 0 and len(pred) == 0:
        return (None,) * 4
    if len(gt) == 0 or len(pred) == 0:
        return (math.inf,) * 4
    lengths = [len(gt), len(pred)]
    sources = (gt, pred)
    targets = (pred, gt)
    misses, distances, pending, trees = [], [], [], [None, None]
    for source, target in zip(sources, targets):
        missed = indices_missing_from(source, target)
        misses.append(missed)
        distances.append(np.full(len(missed), np.inf))
        pending.append(None)
    zeros = [n - len(m) for n, m in zip(lengths, misses)]
    found = zeros.copy()
    ranks = [rank95(n)[1] for n in lengths]
    pooled_rank = rank95(sum(lengths))[1]
    spacing = np.asarray(spacing, dtype=np.float64)
    for radius in (0, 2, 8, 24, 80, 256, math.inf):
        if all(got > rank for got, rank in zip(found, ranks)) and sum(found) > pooled_rank:
            break
        if radius == 0:
            continue
        bound = float(radius * np.min(spacing))
        for side, (missed, dist, target) in enumerate(zip(misses, distances, targets)):
            if found[side] == lengths[side]:
                continue
            if trees[side] is None:
                target_coords = np.empty((len(target), 3), dtype=np.float64)
                for start in range(0, len(target), BATCH):
                    target_coords[start:start + BATCH] = coordinates(target[start:start + BATCH], shape, spacing)
                trees[side] = cKDTree(target_coords, leafsize=32, balanced_tree=False, compact_nodes=False)
                del target_coords
            todo = pending[side]
            left = []
            size = len(missed) if todo is None else len(todo)
            for start in range(0, size, BATCH):
                chosen = slice(start, min(start + BATCH, size)) if todo is None else todo[start:start + BATCH]
                result = _query(trees[side], coordinates(missed[chosen], shape, spacing), bound, workers)
                dist[chosen] = result
                unresolved = ~np.isfinite(result)
                found[side] += len(result) - int(np.count_nonzero(unresolved))
                if np.any(unresolved):
                    local = np.flatnonzero(unresolved)
                    left.append(local + start if todo is None else chosen[local])
            pending[side] = np.concatenate(left) if left else None
            if pending[side] is None:
                trees[side] = None
    if not (all(got > rank for got, rank in zip(found, ranks)) and sum(found) > pooled_rank):
        raise ArithmeticError("HD95 ranks were not reached")
    n_zero = sum(zeros)
    pooled = 0.0 if pooled_rank < n_zero else values95(np.concatenate(distances), n_zero, sum(lengths))
    directed = [values95(dist, n_match, n) for dist, n_match, n in zip(distances, zeros, lengths)]
    return pooled, max(directed), directed[0], directed[1]


def plane_coordinates(indices, width, spacing):
    y, x = np.divmod(indices, width)
    sy, sx = spacing
    return np.column_stack((y * sy, x * sx))


def directed_distances(source, target, width, spacing, workers):
    if len(source) == 0:
        return np.empty(0, dtype=np.float64)
    if len(target) == 0:
        return np.full(len(source), np.inf)
    pos = np.searchsorted(target, source)
    valid = pos < len(target)
    matched = np.zeros(len(source), dtype=bool)
    matched[valid] = target[pos[valid]] == source[valid]
    distances = np.zeros(len(source), dtype=np.float64)
    if np.any(~matched):
        tree = cKDTree(plane_coordinates(target, width, spacing))
        distances[~matched] = _query(tree, plane_coordinates(source[~matched], width, spacing), math.inf, workers)
    return distances


def hd95_2d(gt_slices, pred_slices, width, spacing, workers):
    """Pool within-slice contour distances, then take one 95th percentile.

    A contour pixel is never matched to a pixel on a different slice.
    """
    gt_parts, pred_parts = [], []
    for gt, pred in zip(gt_slices, pred_slices):
        if gt is None and pred is None:
            continue
        gt = np.empty(0, dtype=np.int64) if gt is None else gt
        pred = np.empty(0, dtype=np.int64) if pred is None else pred
        gt_parts.append(directed_distances(gt, pred, width, spacing, workers))
        pred_parts.append(directed_distances(pred, gt, width, spacing, workers))
    gt = np.concatenate(gt_parts) if gt_parts else np.empty(0, dtype=np.float64)
    pred = np.concatenate(pred_parts) if pred_parts else np.empty(0, dtype=np.float64)
    if len(gt) == 0 and len(pred) == 0:
        return (None,) * 4
    if len(gt) == 0 or len(pred) == 0:
        return (math.inf,) * 4
    forward, backward = percentile95(gt), percentile95(pred)
    pooled = percentile95(np.concatenate((gt, pred)))
    return pooled, max(forward, backward), forward, backward


def ratio(numerator, denominator):
    if not denominator:
        return None
    return numerator / denominator


def scale_metrics(values, scale):
    return tuple(None if value is None else value * scale for value in values)


def physical_metrics(voxel_metrics, spacing, recompute):
    if any(value is None for value in spacing):
        return (None,) * 4
    if len(set(spacing)) == 1:
        return scale_metrics(voxel_metrics, spacing[0])
    return recompute()


def surface_counts(chunks):
    return sum(len(chunk) for chunk in chunks if chunk is not None)


def evaluate_volumes(gt, pred, labels, keep, mode, spacing, workers=1, progress=None):
    """Score two uint8 volumes. `spacing` is z, y, x in µm, with None where unknown."""
    if getattr(gt, "ndim", None) != 3 or gt.shape != pred.shape:
        raise ValueError(f"ground truth shape {getattr(gt, 'shape', None)} and prediction shape {getattr(pred, 'shape', None)} differ")
    keep = np.asarray(keep, dtype=bool)
    if keep.shape != (gt.shape[0],) or not np.any(keep):
        raise ValueError("evaluation mask must match the volume depth and retain at least one slice")
    if mode not in {"3d", "2d"}:
        raise ValueError("--hd95 must be 3d or 2d")
    n_classes = len(labels)
    if not 1 <= n_classes <= 64 or len(set(labels)) != n_classes:
        raise ValueError("expected 1–64 distinct class names")
    if any(size < 1 for size in gt.shape):
        raise ValueError("volume dimensions must be positive")
    if len(spacing) != 3 or any(value is not None and (not math.isfinite(value) or value <= 0)
                                for value in spacing):
        raise ValueError("spacing must contain three positive finite values or None (Z, Y, X)")
    if workers < 1:
        raise ValueError("workers must be at least 1")
    shape = tuple(int(v) for v in gt.shape)
    confusion, chunks = scan(
        (np.ascontiguousarray(plane) for plane in gt),
        (np.ascontiguousarray(plane) for plane in pred),
        shape, n_classes, keep, mode, progress,
    )
    return rows_from_scan(confusion, chunks, labels, keep, mode, spacing, shape, workers, progress)


def rows_from_scan(confusion, chunks, labels, keep, mode, spacing, shape, workers, progress=None):
    spacing, z_inferred = with_isotropic_z(spacing)
    area = shape[1] * shape[2]
    metric_rows = []
    for label_index, label in enumerate(labels):
        gt_chunks, pred_chunks = chunks[0][label_index], chunks[1][label_index]
        if mode == "3d":
            gt_flat, pred_flat = flatten(gt_chunks, area), flatten(pred_chunks, area)
            voxel = hd95_3d(gt_flat, pred_flat, shape, (1.0, 1.0, 1.0), workers)

            def recompute(gt_flat=gt_flat, pred_flat=pred_flat):
                return hd95_3d(gt_flat, pred_flat, shape, spacing, workers)

            microns = physical_metrics(voxel, spacing, recompute)
        else:
            voxel = hd95_2d(gt_chunks, pred_chunks, shape[2], (1.0, 1.0), workers)

            def recompute(gt_chunks=gt_chunks, pred_chunks=pred_chunks):
                return hd95_2d(gt_chunks, pred_chunks, shape[2], (spacing[1], spacing[2]), workers)

            microns = physical_metrics(voxel, (spacing[1], spacing[2]), recompute)
        if progress:
            progress(f"{label}: surfaces {surface_counts(gt_chunks):,}/{surface_counts(pred_chunks):,}")
        tp = int(confusion[label_index, label_index])
        n_gt = int(confusion[label_index, :].sum())
        n_pred = int(confusion[:, label_index].sum())
        metric_rows.append({
            "class_id": label_index + 1,
            "class": label,
            "dice": ratio(2 * tp, n_gt + n_pred),
            "precision": ratio(tp, n_pred),
            "recall": ratio(tp, n_gt),
            "iou": ratio(tp, n_gt + n_pred - tp),
            "hd95_pooled_vox": voxel[0],
            "hd95_max_directional_vox": voxel[1],
            "hd95_gt_to_pred_vox": voxel[2],
            "hd95_pred_to_gt_vox": voxel[3],
            "hd95_pooled_um": microns[0],
            "hd95_max_directional_um": microns[1],
            "hd95_gt_to_pred_um": microns[2],
            "hd95_pred_to_gt_um": microns[3],
            "gt_voxels": n_gt,
            "pred_voxels": n_pred,
            "true_positive_voxels": tp,
            "false_positive_voxels": n_pred - tp,
            "false_negative_voxels": n_gt - tp,
            "gt_surface_voxels": surface_counts(gt_chunks),
            "pred_surface_voxels": surface_counts(pred_chunks),
            "gt_z_um": spacing[0],
            "gt_y_um": spacing[1],
            "gt_x_um": spacing[2],
            "z_spacing_inferred": "true" if z_inferred else "false",
        })
        chunks[0][label_index] = None
        chunks[1][label_index] = None
    confusion_rows = [
        {
            "gt_class_id": gt_index + 1,
            "gt_class": gt_label,
            "pred_class_id": pred_index + 1,
            "pred_class": pred_label,
            "voxel_count": int(confusion[gt_index, pred_index]),
        }
        for gt_index, gt_label in enumerate(labels)
        for pred_index, pred_label in enumerate(labels)
    ]
    return metric_rows, confusion_rows


def prediction_paths(data_dir, gt_path):
    gt_resolved = gt_path.resolve()
    found = []
    for path in sorted(data_dir.iterdir(), key=lambda item: item.name.casefold()):
        if path.is_file() and path.suffix.lower() in TIFF_SUFFIXES and path.resolve() != gt_resolved:
            found.append(path)
    if not found:
        raise ValueError(f"no prediction TIFFs in {data_dir}")
    return found


def locate_gt(data_dir, gt_arg):
    candidate = Path(gt_arg).expanduser()
    if candidate.is_file():
        return candidate.resolve()
    inside = data_dir / gt_arg
    if inside.is_file():
        return inside.resolve()
    raise ValueError(f"ground-truth TIFF not found: {gt_arg}")


def score_tiff(task):
    name = Path(task["prediction"]).name
    try:
        return _score_tiff(task)
    except (ValueError, OSError, ArithmeticError) as exc:
        raise ValueError(f"{name}: {exc}") from exc


def _score_tiff(task):
    gt_path, pred_path = Path(task["gt"]), Path(task["prediction"])
    labels = task["labels"]
    keep = np.asarray(task["keep"], dtype=bool)

    def report(message, name=pred_path.name):
        print(f"{name}: {message}", flush=True)

    with open_tiff(gt_path) as gt_tiff, open_tiff(pred_path) as pred_tiff:
        shape = volume_shape(gt_tiff)
        pred_shape = volume_shape(pred_tiff)
        if pred_shape != shape:
            raise ValueError(f"shape {pred_shape} differs from ground truth {shape}")
        if task["spacing_um"] is not None:
            spacing = tuple(task["spacing_um"])
            spacing_source = "override"
        else:
            spacing = spacing_metadata(gt_tiff)
            pred_spacing = spacing_metadata(pred_tiff)
            spacing_source = "metadata" if any(v is not None for v in spacing) else "unknown"
            if pred_spacing != spacing:
                print(
                    f"{pred_path.name}: prediction spacing {pred_spacing} differs from ground truth {spacing}; "
                    "physical distances use the ground truth",
                    flush=True,
                )
        if task["spacing_um"] is not None:
            print(
                f"{pred_path.name}: using explicit ZYX spacing {spacing} µm",
                flush=True,
            )
        if len(keep) != shape[0]:
            raise ValueError("exclusion mask does not match the volume depth")
        scanned = scan(
            iter_planes(gt_tiff, shape), iter_planes(pred_tiff, shape),
            shape, len(labels), keep, task["mode"], report,
        )
    metrics, confusion = rows_from_scan(
        *scanned, labels, keep, task["mode"], spacing, shape, task["workers"], report,
    )
    evaluated = int(keep.sum())
    shared = {
        "dataset": task["dataset"],
        "prediction": pred_path.name,
        "ground_truth": gt_path.name,
        "domain": task["domain"],
    }
    for row in metrics:
        row.update(shared)
        row.update({
            "hd95": task["mode"],
            "spacing_source": "metadata+inferred_z" if row["z_spacing_inferred"] == "true" else spacing_source,
            "holdout_file": task["holdout_file"],
            "holdout_margin": task["holdout_margin"],
            "evaluated_slices": evaluated,
            "excluded_slices": shape[0] - evaluated,
            "evaluated_voxels": evaluated * shape[1] * shape[2],
        })
    for row in confusion:
        row.update(shared)
    print(f"{pred_path.name}: complete", flush=True)
    return metrics, confusion


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: "" if row.get(key) is None else row[key] for key in fieldnames
            })
    temporary.replace(path)


def write_excluded_slices(path, keep, source, margin):
    removed = (np.flatnonzero(~keep) + 1).tolist()
    lines = [
        f"# Slices removed from scoring, 1-based, after exclusion margin {margin}.",
        f"# Source file: {source}",
        *(str(slice_index) for slice_index in removed),
        "",
    ]
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(path)


def prepare_output(output_dir, overwrite):
    """Reject a previous run unless the user explicitly requests replacement."""
    names = ("metrics.csv", "confusion.csv", "excluded_slices.txt", "run_metadata.json")
    existing = [name for name in names if (output_dir / name).exists()]
    if existing and not overwrite:
        raise ValueError(f"output already exists in {output_dir}: {', '.join(existing)}. "
                         "Choose a new --output-dir or use --overwrite.")


def write_run_metadata(path, args, gt_path, predictions, labels, spacing, keep, holdout_file):
    metadata = {
        "version": __version__,
        "python": platform.python_version(),
        "dependencies": {name: version(name) for name in ("numpy", "scipy", "tifffile")},
        "dataset": args.dataset or Path(args.data_dir).resolve().name,
        "ground_truth": gt_path.name,
        "predictions": [item.name for item in predictions],
        "labels": {i: label for i, label in enumerate(labels, 1)},
        "domain": args.domain,
        "hd95": args.hd95,
        "spacing_override_zyx_um": spacing,
        "exclude_slices_file": Path(holdout_file).name if holdout_file else None,
        "exclude_margin": args.holdout_margin if args.domain == "exclude" else None,
        "excluded_slices_1_based": (np.flatnonzero(~keep) + 1).tolist(),
        "evaluated_slices": int(keep.sum()),
        "jobs": args.jobs,
        "workers": args.workers,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def run(args):
    data_dir = Path(args.data_dir).expanduser().resolve()
    if not data_dir.is_dir():
        raise ValueError(f"data directory not found: {data_dir}")
    if args.jobs < 1 or args.workers < 1:
        raise ValueError("--jobs and --workers must be at least 1")
    if args.holdout_margin < 0:
        raise ValueError("--exclude-margin must be 0 or greater")
    spacing = None if args.spacing_um is None else tuple(args.spacing_um)
    if spacing is not None and any(not math.isfinite(v) or v <= 0 for v in spacing):
        raise ValueError("--spacing-um needs three positive finite values in Z Y X order")
    labels = [part.strip() for part in args.labels.split(",")]
    if not labels or any(not part for part in labels):
        raise ValueError("--labels needs at least one class name, in label-value order starting at 1")
    if len(labels) > 64:
        raise ValueError("--labels supports at most 64 classes")
    if len(set(labels)) != len(labels):
        raise ValueError("--labels requires distinct class names")
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else data_dir / "metrics"
    prepare_output(output_dir, args.overwrite)
    gt_path = locate_gt(data_dir, args.gt)
    predictions = prediction_paths(data_dir, gt_path)
    with open_tiff(gt_path) as gt_tiff:
        depth = volume_shape(gt_tiff)[0]
    holdout_file = ""
    margin = ""
    if args.domain == "exclude":
        if args.holdout is None:
            raise ValueError("--domain exclude needs --exclude-slices, a text file of 1-based slice numbers")
        holdout_path = Path(args.holdout).expanduser()
        if not holdout_path.is_file():
            inside = data_dir / args.holdout
            holdout_path = inside if inside.is_file() else holdout_path
        centers = read_holdout_slices(holdout_path)
        keep = keep_mask(depth, centers, args.holdout_margin)
        holdout_file = str(holdout_path)
        margin = args.holdout_margin
        print(
            f"Excluding {int((~keep).sum())} of {depth} slices "
            f"(margin {args.holdout_margin}) from {holdout_path.name}",
            flush=True,
        )
    else:
        if args.holdout is not None:
            print("Full volume selected; the exclusion file is not applied.", flush=True)
        keep = np.ones(depth, dtype=bool)
    dataset = args.dataset or data_dir.name
    tasks = [
        {
            "dataset": dataset,
            "gt": str(gt_path),
            "prediction": str(path),
            "labels": labels,
            "keep": keep,
            "mode": args.hd95,
            "domain": args.domain,
            "holdout_file": holdout_file,
            "holdout_margin": margin,
            "workers": args.workers,
            "spacing_um": spacing,
        }
        for path in predictions
    ]
    if args.jobs == 1:
        results = [score_tiff(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(score_tiff, tasks))
    metrics = [row for metric_rows, _ in results for row in metric_rows]
    confusion = [row for _, confusion_rows in results for row in confusion_rows]
    write_csv(output_dir / "metrics.csv", metrics, METRIC_FIELDS)
    write_csv(output_dir / "confusion.csv", confusion, CONFUSION_FIELDS)
    if args.domain == "exclude":
        write_excluded_slices(output_dir / "excluded_slices.txt", keep, holdout_file, margin)
    elif args.overwrite:
        (output_dir / "excluded_slices.txt").unlink(missing_ok=True)
    write_run_metadata(output_dir / "run_metadata.json", args, gt_path, predictions, labels,
                       spacing, keep, holdout_file)
    print(f"{output_dir / 'metrics.csv'}: {len(metrics)} data rows", flush=True)
    print(f"{output_dir / 'confusion.csv'}: {len(confusion)} data rows", flush=True)
    return output_dir


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Score one ground-truth TIFF against each prediction TIFF in a folder.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Excluded slices are read from a text file of 1-based indices.
The file is applied only with --domain exclude. See the README.

examples:
  python segmentation_metrics.py --data-dir scans --gt gt.tiff \\
      --labels background,bone --domain full --hd95 3d
  python segmentation_metrics.py --data-dir scans --gt gt.tiff \\
      --labels enamel,dentin,bone,background --domain exclude \\
      --exclude-slices excluded_slices.txt --exclude-margin 2 --hd95 2d
""",
    )
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="Folder containing the ground truth and one TIFF per prediction")
    parser.add_argument("--gt", required=True,
                        help="Ground-truth TIFF path, or its filename inside the data folder")
    parser.add_argument("--labels", required=True,
                        help="Comma-separated class names for label values 1, 2, 3, ...")
    parser.add_argument("--domain", choices=("full", "exclude"), default="full",
                        help="Score the full stack, or drop slices listed in the exclusion file (default: full)")
    parser.add_argument("--exclude-slices", "--holdout", dest="holdout", type=Path, metavar="FILE",
                        help="Text file of 1-based slices to remove from scoring. Required with --domain exclude")
    parser.add_argument("--exclude-margin", "--holdout-margin", dest="holdout_margin", type=int, default=0, metavar="N",
                        help="Also drop this many slices on either side of each listed slice (default: 0)")
    parser.add_argument("--hd95", choices=("3d", "2d"), default="3d",
                        help="3D volume surfaces, or 2D slice contours pooled across slices (default: 3d)")
    parser.add_argument("--output-dir", type=Path,
                        help="Where to write metrics.csv and confusion.csv (default: DATA_DIR/metrics)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Allow replacement of output files from a previous run")
    parser.add_argument("--spacing-um", type=float, nargs=3, metavar=("Z", "Y", "X"),
                        help="Override TIFF metadata with voxel spacing in micrometers (Z, Y, X)")
    parser.add_argument("--dataset", help="Name stored in the CSV. Defaults to the data folder name")
    parser.add_argument("--jobs", type=int, default=1, help="Prediction TIFFs to score at the same time")
    parser.add_argument("--workers", type=int, default=1, help="Threads used by each Hausdorff search")
    parser.add_argument("--version", action="version", version=__version__)
    return parser.parse_args(argv)


def main(argv=None):
    try:
        run(parse_args(argv))
    except (ValueError, OSError, ArithmeticError) as exc:
        raise SystemExit(f"error: {exc}") from exc


if __name__ == "__main__":
    main()
