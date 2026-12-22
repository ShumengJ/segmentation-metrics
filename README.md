# Segmentation metrics for labeled TIFF volumes

A command-line tool for evaluating multiclass 2D and 3D segmentations stored as labeled TIFF images. Each prediction is compared with a reference segmentation (ground truth), and Dice, precision, recall, intersection over union (IoU), and the 95th-percentile Hausdorff distance (HD95) are reported separately for each class.

The tool supports full-volume evaluation and evaluation after excluding annotated training slices. It can calculate HD95 either on 3D surfaces or on 2D contours within individual slices.

## Installation

Python 3.10 or newer is required. Install the dependencies in a virtual environment:

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Use `python segmentation_metrics.py --help` to see all options.

## Input format

Place the reference segmentation and each predicted segmentation in a folder:

```text
scans/
    specimen_gt.tiff
    prediction_1.tiff
    prediction_2.tiff
    exclude_slices.txt
```

- One prediction per TIFF; the script evaluates every other TIFF in the folder. The search is not recursive. Do not place raw grayscale scans or unrelated TIFFs in this folder.
- Use an upright, **uint8 grayscale label volume** with every voxel assigned a class ID from 1 through the number of classes. Background must have its own class ID and is evaluated like any other class. Zero-based, RGB, and multichannel segmentations must be converted beforehand.
- Reference and prediction volumes must have identical dimensions and be spatially aligned. The script cannot verify registration.
- The recommended format for large volumes is a multipage TIFF with one grayscale XY plane per Z slice. For 3D evaluation, consecutive TIFF pages must represent consecutive spatial Z slices, not time points or channels. A single grayscale volumetric ZYX TIFF page is also supported. For 2D evaluation, nonconsecutive annotated slices may be stored in a TIFF stack in matching order across the reference and predictions. Time series and multichannel OME/ImageJ inputs are not supported.
- The order in `--labels` corresponds to integer label IDs 1, 2, 3, etc. For example, use `--labels background,bone` when background = 1 and bone = 2.

The script validates all input slices, including those excluded from evaluation.

## Usage

**Use `--hd95 3d` for spatially continuous 3D volumes and `--hd95 2d` for individual 2D images or sets of nonconsecutive annotated slices.** Overlap metrics are accumulated across all evaluated pixels or voxels regardless of the selected HD95 mode.

### Full-volume evaluation

```bash
python segmentation_metrics.py \
  --data-dir scans \
  --gt specimen_gt.tiff \
  --labels background,bone \
  --domain full \
  --hd95 3d \
  --output-dir results/full_3d
```

### Exclude annotated training slices and their neighbors

Create a text file containing the **1-based indices of slices to exclude from evaluation**, for example:

```text
# Annotated training slices to remove from scoring
50, 100, 150, 200
```

See [examples/exclude_slices.txt](examples/exclude_slices.txt). Commas, spaces, and newlines are separators; text after `#` is ignored.

```bash
python segmentation_metrics.py \
  --data-dir scans \
  --gt specimen_gt.tiff \
  --labels enamel,dentin,bone,background \
  --domain exclude \
  --exclude-slices exclude_slices.txt \
  --exclude-margin 2 \
  --hd95 2d \
  --output-dir results/excluded_2d
```

- `--exclude-margin 0` (default) removes exactly the listed slices.
- `--exclude-margin 2` removes each listed slice and its two neighbors on either side (a five-slice window). Overlapping windows are merged and windows at the volume edges are clipped.
- Slices outside the volume, duplicate slice indices, and exclusion of every slice are errors.
- The remaining slices retain their original Z coordinates.

**This mode evaluates the complement of the exclusion list, not the listed slices themselves.** To evaluate only a fixed set of separate annotated test slices, supply TIFF stacks containing just those test slices in the same order and use `--domain full --hd95 2d`. Do not use 3D HD95 on artificially concatenated nonconsecutive slices.

The original option names `--holdout` and `--holdout-margin` remain supported as aliases.

### Explicit calibrated voxel spacing

Add `--spacing-um Z Y X` to specify the physical voxel spacing in micrometers. For an isotropic 5.2 µm volume, for example:

```bash
python segmentation_metrics.py \
  --data-dir scans \
  --gt specimen_gt.tiff \
  --labels background,bone \
  --spacing-um 5.2 5.2 5.2 \
  --output-dir results/calibrated
```

## Metric definitions

Metrics are calculated independently for each class against all other labels. True positive (TP), false positive (FP), and false negative (FN) voxel counts are accumulated across the evaluated domain before calculating the ratios. Results are not averages of per-slice scores.

### 3D HD95

A class voxel belongs to the surface if one of its six face-connected neighbors is a different class, or if the voxel touches an outer face of the original volume. A deleted slice does not create a new surface at the exclusion boundary. The algorithm calculates exact nearest-neighbor Euclidean distances between class surface-voxel centers in both directions, retaining original Z positions across excluded bands.

### 2D HD95

On each evaluated slice, a class pixel belongs to the contour if one of its four edge-connected neighbors is a different class, or if it touches the slice border. Nearest-neighbor contour distances are calculated within the same slice only. Distances from all evaluated slices are then pooled, separately for each direction.

This is a percentile over contour-point distances, not a mean of slice-level HD95 values. It is appropriate for nonconsecutive labeled test slices without imposing artificial 3D continuity.

### Percentile conventions

The 95th percentile is linearly interpolated at rank 0.95 × (n − 1), using zero-based ranks.

| Output | Definition |
|---|---|
| `hd95_pooled_*` | 95th percentile of both directions combined |
| `hd95_max_directional_*` | Larger of the two directional 95th percentiles |
| `hd95_gt_to_pred_*` | 95th percentile of reference-to-prediction distances |
| `hd95_pred_to_gt_*` | 95th percentile of prediction-to-reference distances |

These are surface-voxel-center distances, with one equally weighted sample per surface voxel or contour pixel; they are not surface-area-weighted distances. The pooled and maximum-directional definitions can yield different values and should not be treated as interchangeable.

If both surfaces are absent across the evaluated domain, HD95 is blank. If one surface is absent and the other exists, HD95 is `inf`. In 2D mode, contours absent on individual slices contribute infinite distances from the nonempty side; a percentile can remain finite if sufficiently few samples have infinite distances.

A zero HD95 does not necessarily imply a perfect segmentation: a sufficiently large fraction of the relevant surface samples can have zero nearest-neighbor distance even if some voxels differ.

### Physical units and calibration

Output is reported in voxel coordinate units (`*_vox`) and, when the required spacing is available, micrometers (`*_um`). The explicit `--spacing-um` setting overrides TIFF metadata. Otherwise, spacing is read from ground-truth ImageJ/OME metadata or TIFF resolution tags. If Z spacing is missing and the known X and Y spacings are equal, the script assumes isotropic spacing and records `z_spacing_inferred=true`. Supply explicit calibrated spacing if this assumption is inappropriate.

The `spacing_source` field records whether spacing was explicitly specified, obtained from metadata, inferred from metadata, or unavailable. Physical distances are calculated using the original spacing; anisotropic volumes require a separate search in physical coordinates. 2D calculations use only the in-plane spacing. Unknown needed spacing leaves the micrometer fields blank.

Always verify TIFF calibration against the acquisition parameters.

## Outputs

By default, outputs are saved to `DATA_DIR/metrics`. Specify a separate `--output-dir` for each evaluation configuration. Existing results are protected from accidental replacement; `--overwrite` explicitly permits replacement.

- `metrics.csv`: one row per prediction and class, including overlap scores, HD95 values, voxel/surface counts, effective spacing, and evaluation settings.
- `confusion.csv`: voxel counts for each ground-truth and predicted class pair.
- `excluded_slices.txt`: exact one-based indices removed after applying the margin; generated in exclusion mode only.
- `run_metadata.json`: program and dependency versions, label mapping, input filenames, evaluation settings, and excluded indices.

For compatibility with earlier outputs, the CSV columns `holdout_file` and `holdout_margin` retain their names; they describe the slices **excluded from scoring**.

## Performance and limitations

The recommended multipage format is read slice by slice. Surface indices and nearest-neighbor trees are held in memory, so very large volumes or highly fragmented segmentations may still require substantial RAM, especially for 3D HD95. Single-page volumetric TIFFs are loaded in full. Compressed TIFFs may require an additional compatible TIFF codec (e.g., `imagecodecs`).

`--jobs` controls parallel prediction files and `--workers` controls nearest-neighbor search threads. Both default to 1. Increase them cautiously on memory-constrained systems.

## Example: Mouse mandible

The [mouse mandible example](examples/mouse_mandible) contains five nonconsecutive annotated slices from a mouse mandible specimen used in the manuscript cited below. The three TIFFs contain the reference (GT) segmentation and the predictions from the naïve and wizard models. All three have matching dimensions of 5 × 475 × 209 (Z × Y × X).

- [Reference segmentation (GT)](examples/mouse_mandible/mouse%20mandible%205%20slices%20GT.tiff)
- [Naïve model prediction](examples/mouse_mandible/mouse%20mandible%205%20slices%20Naive%20pred.tiff)
- [Wizard model prediction](examples/mouse_mandible/mouse%20mandible%205%20slices%20Wizard%20pred.tiff)

The label IDs are 1 = background, 2 = bone, 3 = dentin, and 4 = enamel. Run the following from the repository root to compare both predictions against the reference segmentation:

```bash
python segmentation_metrics.py \
  --data-dir examples/mouse_mandible \
  --gt "mouse mandible 5 slices GT.tiff" \
  --labels background,bone,dentin,enamel \
  --domain full --hd95 2d \
  --output-dir results/mouse_mandible
```

The five slices are treated independently for HD95, with overlap metrics accumulated across all five slices. The repository's automated workflow runs this example and verifies the output on Python 3.10 and 3.12.

## Citation

If you use this material, please cite the article:

> Jia, S., Taïeb, H. M., Xiao, J., Tuvshinbayar, T., Asadi, P., Benchetrite, A., Hosseinitabatabaei, S., Buss, D. J., Plylar, H. B., dos Santos, C. S., Frazer, L., Balanta Melo, J., McKee, M. D., Barak, M. M., Piché, N., Provencher, B., & Reznikov, N. *Pretrained segmentation wizards for a practical deep learning-assisted segmentation workflow of bones and teeth*. Manuscript in review at *Bone*: BONE-D-26-00773


## License

The software is distributed under the [MIT License](LICENSE).
