# SBRT-LongiSeg

Code for "Interactive longitudinal neural networks accurately detect and contour lung tumours for SBRT", built on
[LongiSeg](https://github.com/MIC-DKFZ/LongiSeg). Each scan of a patient is segmented together with a baseline
scan, which carries the prompt: one click per tumour for the prompted model (point prompts), the contours of all
tumours for the primed model (segmentation prompts).

## Installation

It is recommended to install this package with [uv](https://docs.astral.sh/uv/). Alternatively, install it with pip
into a conda environment or virtual environment (Python >= 3.12).

```bash
git clone https://github.com/MIC-DKFZ/SBRT-LongiSeg.git
cd SBRT-LongiSeg
uv sync            # recommended
# or
pip install -e .
```

The commands below assume an activated environment. With uv, either run `source .venv/bin/activate` first or prefix
each command with `uv run` (e.g. `uv run sbrt_predict ...`).

## Pretrained models for interactive 4D SBRT segmentation

Our pretrained models are available on Hugging Face: https://huggingface.co/ykirchhoff/SBRT-LongiModels
Download them using `sbrt_download`:

```bash
sbrt_download -m MODEL [-t TYPE]
```

| Option | Values |
| --- | --- |
| `-m` | `prompted` or `primed` |
| `-t` | `default` (default): `fold_0` – `fold_4`, for the default mode of `sbrt_predict`<br>`fast`: `fold_all`, for the fast mode (`sbrt_predict ... -f all --disable_tta`)<br>`full`: both |

The models are saved to `SBRT-LongiSeg_models/` (change with `-o`).

## Data

### Images

Images are named `<scan>_0000.nii.gz`. A `patients.json` lists the scans of each patient. **The first scan is the
baseline** (in our setup the planning CT), all other scans (e.g. the breathing phases of a 4D-CT) are segmented with its
help:

```json
{
    "patient_01": [
        "patient_01_baseline",
        "patient_01_scan_1",
        "patient_01_scan_2",
        "..."
    ],
    "patient_02": [
        "..."
    ]
}
```

Reference contours (`<scan>.nii.gz`) are optional and only needed for evaluation, training or to simulate clicks.

### Prompts

Prompts are only given on the baseline scan of each patient.

#### Point prompts (prompted model)

The prompted model needs one click per tumour. Clicks can be provided either

* in a json file with the physical coordinates in mm (x, y, z as in SimpleITK/ITK, i.e. LPS) of the clicks on each
  baseline scan:

  ```json
  {
      "patient_01_baseline": [[-81.2, 23.5, -310.0]],
      "patient_02_baseline": [[45.0, -12.7, -295.5], [52.3, 4.1, -330.0]]
  }
  ```

* or as NIfTI label files (`<baseline scan>.nii.gz`, on the grid of the baseline scan). A click can consist of several
  voxels (e.g. a brush stroke): every connected component is one click. The label files are converted to points (the
  centroid of every component) in such a json file with `sbrt_convert_clicks`.

Clicks can also be simulated from reference contours with `sbrt_make_centroids`, see
[Usage](#1-prepare-the-clicks).

#### Segmentation prompts (primed model)

The primed model needs the contours of all tumours on the baseline scan, as a NIfTI label file
(`<baseline scan>.nii.gz`). If the reference contours include the baseline scan, they can be used directly.

### Folder structure

```
raw/
├── images/
│   ├── patient_01_baseline_0000.nii.gz
│   ├── patient_01_scan_1_0000.nii.gz
│   └── ...
├── labels/              # optional, reference contours
│   ├── patient_01_baseline.nii.gz
│   └── ...
├── click_masks/         # optional, point prompts as NIfTI label files, converted with sbrt_convert_clicks
│   ├── patient_01_baseline.nii.gz
│   └── ...
├── prompts/             # optional, segmentation prompts for the primed model
│   ├── patient_01_baseline.nii.gz
│   └── ...
├── clicks.json          # point prompts for the prompted model (given or created)
└── patients.json
```

## Usage

Arguments in square brackets are optional.

### 1. Prepare the clicks

The prompted model needs the click json. If you already have it, skip this step. Otherwise create it either

* from clicks given as NIfTI label files, e.g. exported from the planning system:

  ```bash
  sbrt_convert_clicks -i raw/click_masks -o raw/clicks.json [-pat raw/patients.json]
  ```

* or simulated from reference contours (one click at the centroid of every tumour):

  ```bash
  sbrt_make_centroids -i raw/labels -o raw/clicks.json [-pat raw/patients.json]
  ```

| Option | Description |
| --- | --- |
| `-i` | Folder with the click masks or reference contours (`<scan>.nii.gz`). |
| `-o` | Output click json. |
| `-pat` | `patients.json`. If given, clicks are only created for the baseline scans, which is all inference needs. |

### 2. Align

Align all scans of each patient to a common grid.

```bash
sbrt_align -i raw/images -pat raw/patients.json -o aligned [-l raw/labels] [-c raw/clicks.json] [-p raw/prompts]
```

| Option | Description |
| --- | --- |
| `-i` | Folder with the images. |
| `-pat` | `patients.json`, baseline scan first. |
| `-o` | Output folder. Gets `images/` and `patients.json`, plus `labels/`, `clicks.json` and `prompts/` if `-l`, `-c` and `-p` are given. |
| `-l` | Folder with the reference contours. Needed for evaluation and training. |
| `-c` | Click json (point prompts), moved along with the scans. Needed for the prompted model. |
| `-p` | Folder with the segmentation prompts. Needed for the primed model if the reference contours (`-l`) do not include the baseline scans. |
| `--align` | How the scans are aligned, see below. Default: `default`. |
| `-np` | Number of patients aligned in parallel (about 4 GB RAM each). Default: `1`. |

| `--align` | |
| --- | --- |
| `default` | all scans except the baseline (e.g. the breathing phases of a 4D-CT) are resampled to their smallest common spacing and cropped to their common region, the baseline is registered to them (translation) |
| `crop` | all scans are resampled and cropped |
| `translation` | all scans are registered to the baseline (translation) |

Contours are binarised and transformed with nearest-neighbour interpolation, clicks are transformed as physical
points.

### 3. Predict

```bash
# prompted
sbrt_predict -i aligned/images -pat aligned/patients.json -o predictions/prompted \
    -m SBRT-LongiSeg_models/LongiSegTrainerPrompted__nnUNetPlans__3d_fullres \
    -prompt aligned/clicks.json

# primed
sbrt_predict -i aligned/images -pat aligned/patients.json -o predictions/primed \
    -m SBRT-LongiSeg_models/LongiSegTrainerPrimed__nnUNetPlans__3d_fullres \
    -prompt aligned/prompts
```

Every scan is processed together with the baseline scan, and only the prompt of the baseline scan is used.

| Option | Description |
| --- | --- |
| `-i` | Folder with the aligned images. |
| `-pat` | `patients.json`, baseline scan first. |
| `-o` | Output folder for the predicted contours. |
| `-m` | Model folder (with `dataset.json`, `plans.json` and `fold_X/`), e.g. from `sbrt_download`. |
| `-prompt` | Prompted model: aligned click json. Primed model: folder with the aligned segmentation prompts (`aligned/prompts`, or `aligned/labels` if the reference contours include the baseline scans). |
| `-f` | Folds to use, see the modes below. Default: `0 1 2 3 4`. |
| `--disable_tta` | Disable mirroring test-time augmentation (about 8x faster). |
| `-device` | `cuda`, `cpu` or `mps`. Default: `cuda`. CPU inference works but is slow. |

| Mode | Options |
| --- | --- |
| default: five-fold ensemble with test-time augmentation | none |
| fast: model trained on all training data, no test-time augmentation | `-f all --disable_tta` |

### 4. Evaluate

```bash
sbrt_evaluate -ref aligned/labels -pred predictions/prompted -pat aligned/patients.json
```

This computes DSC, HD95 and further metrics (per-patient medians, then median and IQR over patients) and the
detection rate (fraction of all scans with DSC > 0).

| Option | Description |
| --- | --- |
| `-ref` | Folder with the reference contours. |
| `-pred` | Folder with the predictions. |
| `-pat` | `patients.json`, baseline scan first. |
| `-o` | Output CSV with the per-scan metrics. A CSV with the per-patient medians and a JSON summary are written next to it. Default: `<pred>/evaluation.csv`. |
| `--exclude_baseline` | Skip the baseline scan. |

## Training

Set the environment variables `LongiSeg_raw`, `LongiSeg_preprocessed` and `LongiSeg_results` and create a
[LongiSeg dataset](https://github.com/MIC-DKFZ/LongiSeg/blob/v1.0.1/documentation/how_to_use_longiseg.md#dataset-format)
`LongiSeg_raw/DatasetXXX_<name>` from the aligned data (every scan needs a reference contour):

| Aligned data | LongiSeg dataset |
| --- | --- |
| `aligned/images/` | `imagesTr/` |
| `aligned/labels/` | `labelsTr/` |
| `aligned/patients.json` | `patientsTr.json` (baseline scan first) |
| | `dataset.json` (see the LongiSeg documentation) |

No prompts are needed for training: the primed and prompted trainers derive them from the reference contours. Then
plan, preprocess and train:

```bash
LongiSeg_plan_and_preprocess -d XXX -c 3d_fullres --verify_dataset_integrity
sbrt_train XXX 3d_fullres FOLD -tr nnUNetTrainerNoLongi      # nnU-Net
sbrt_train XXX 3d_fullres FOLD -tr LongiSegTrainer           # LongiSeg
sbrt_train XXX 3d_fullres FOLD -tr LongiSegTrainerPrimed     # primed LongiSeg
sbrt_train XXX 3d_fullres FOLD -tr LongiSegTrainerPrompted   # prompted LongiSeg
```

`LongiSeg_plan_and_preprocess` is LongiSeg's command, see its documentation. `sbrt_train` is `LongiSeg_train` with
the prompted trainer added:

| Argument | Description |
| --- | --- |
| `XXX` | Dataset ID (number), e.g. `101` for `Dataset101_<name>`. |
| `3d_fullres` | Configuration. |
| `FOLD` | `0` – `4` for a cross-validation fold, `all` to train on all training data. |
| `-tr` | Trainer, see the commands above. Default: `LongiSegTrainer`. |
| `--c` | Continue from the latest checkpoint. |
| `--val` | Only run the final validation (training must be finished). |

The trained model is saved in `$LongiSeg_results/DatasetXXX_<name>/<trainer>__nnUNetPlans__3d_fullres` and can be
passed to `sbrt_predict -m` (with `-f all` if only the fold `all` was trained).

## Citation

Please cite the following works when using SBRT-LongiSeg in your research:

```bibtex
tbd: Interactive longitudinal neural networks accurately detect and contour lung tumours for SBRT

@inproceedings{kirchhoff2026exploiting,
  title={Exploiting Longitudinal Context in Clinician-Verified Interactive Lesion Tracking},
  author={Kirchhoff, Yannick and Rokuss, Maximilian and Mertens, Daniel Philipp and F{\"u}ller, David and Hamm, Benjamin and Schreyer, Andreas and Ritter, Oliver and Maier-Hein, Klaus},
  booktitle={International Conference on Medical Image Computing and Computer-Assisted Intervention},
  pages={259--269},
  year={2026},
  organization={Springer}
}
@inproceedings{rokuss2024longitudinal,
  title={Longitudinal segmentation of MS lesions via temporal Difference Weighting},
  author={Rokuss, Maximilian R and Kirchhoff, Yannick and Roy, Saikat and Kovacs, Balint and Ulrich, Constantin and Wald, Tassilo and Zenk, Maximilian and Denner, Stefan and Isensee, Fabian and Vollmuth, Philipp and Kleesiek, Jens and Maier-Hein, Klaus},
  booktitle={International Conference on Medical Image Computing and Computer-Assisted Intervention},
  pages={64--74},
  year={2024},
  organization={Springer}
}
```

## License

Apache License 2.0, see [LICENSE](LICENSE).
