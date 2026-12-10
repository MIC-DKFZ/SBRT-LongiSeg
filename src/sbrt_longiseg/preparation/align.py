from __future__ import annotations

import argparse
import json
import shutil
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import SimpleITK as sitk
from tqdm import tqdm

from sbrt_longiseg.prompts import load_clicks, save_clicks


IMAGE_PAD_VALUE = -1000.0
def image_file(folder: Path, scan: str) -> Path:
    return folder / f"{scan}_0000.nii.gz"


def mask_file(folder: Path, scan: str) -> Path:
    return folder / f"{scan}.nii.gz"


def resample_to_spacing(image: sitk.Image, new_spacing: Sequence[float], is_label: bool = False) -> sitk.Image:
    if tuple(image.GetSpacing()) == tuple(new_spacing):
        return image
    new_size = [int(round(osz * ospc / nspc))
                for osz, ospc, nspc in zip(image.GetSize(), image.GetSpacing(), new_spacing)]
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(tuple(new_spacing))
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetTransform(sitk.Transform())
    resampler.SetInterpolator(sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear)
    return resampler.Execute(image)


def translation_registration(fixed: sitk.Image, moving: sitk.Image, seed: Optional[int] = 42) -> sitk.Transform:
    registration = sitk.ImageRegistrationMethod()
    registration.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    registration.SetMetricSamplingStrategy(registration.RANDOM)
    if seed is None:
        registration.SetMetricSamplingPercentage(0.1)
    else:
        registration.SetMetricSamplingPercentage(0.1, seed)
    registration.SetShrinkFactorsPerLevel([4, 2, 1])
    registration.SetSmoothingSigmasPerLevel([2, 1, 0])
    registration.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    registration.SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=1e-6, numberOfIterations=100,
                                                          gradientMagnitudeTolerance=1e-6)
    registration.SetInitialTransform(sitk.TranslationTransform(3), inPlace=False)
    registration.SetInterpolator(sitk.sitkLinear)
    return registration.Execute(sitk.Cast(fixed, sitk.sitkFloat32), sitk.Cast(moving, sitk.sitkFloat32))


def _read_masks(scan: str, mask_folders: Dict[str, Path]) -> Dict[str, sitk.Image]:
    masks = {}
    for kind, folder in mask_folders.items():
        f = mask_file(folder, scan)
        if f.exists():
            masks[kind] = sitk.Cast(sitk.ReadImage(str(f)) > 0, sitk.sitkUInt8)  # binarise
    return masks


def _crop_region(image: sitk.Image, bbox_min, bbox_max):
    min_index = image.TransformPhysicalPointToIndex(bbox_min)
    max_index = image.TransformPhysicalPointToIndex(bbox_max)
    return min_index, [max_index[i] - min_index[i] for i in range(3)]


def _crop_and_pad(image: sitk.Image, region, target_size, pad_value) -> sitk.Image:
    min_index, size = region
    image = sitk.RegionOfInterest(image, size, min_index)
    pad_lower = [int(max((t - s) // 2, 0)) for s, t in zip(size, target_size)]
    pad_upper = [int(max(t - s - pl, 0)) for s, t, pl in zip(size, target_size, pad_lower)]
    return sitk.ConstantPad(image, pad_lower, pad_upper, constant=pad_value)


def _write(image: sitk.Image, path: Path, is_label: bool):
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(sitk.Cast(image, sitk.sitkUInt8 if is_label else sitk.sitkInt16), str(path))


ALIGN_MODES = ("default", "translation", "crop")


def align_patient_crop(scans: List[str], phase_scans: List[str], input_images: Path, output_images: Path,
                       mask_folders: Dict[str, Path], output_mask_folders: Dict[str, Path],
                       seed: Optional[int] = 42) -> Dict[str, sitk.Transform]:
    # phase_scans are resampled and cropped, all other scans are registered to the first of them.
    # Returns the registration transform of every registered scan (cropping and resampling keep physical positions).
    other_scans = [s for s in scans if s not in phase_scans]

    phases = {s: sitk.Cast(sitk.ReadImage(str(image_file(input_images, s))), sitk.sitkFloat32) for s in phase_scans}
    target_spacing = tuple(min(img.GetSpacing()[i] for img in phases.values()) for i in range(3))

    # resample and determine the physical region covered by all of them
    bbox_min = [-np.inf] * 3
    bbox_max = [np.inf] * 3
    phase_masks = {}
    for s in phase_scans:
        img = resample_to_spacing(phases[s], target_spacing)
        phases[s] = img
        lower = img.TransformIndexToPhysicalPoint((0, 0, 0))
        upper = img.TransformIndexToPhysicalPoint(img.GetSize())
        bbox_min = [max(b, p) for b, p in zip(bbox_min, lower)]
        bbox_max = [min(b, p) for b, p in zip(bbox_max, upper)]
        phase_masks[s] = {k: resample_to_spacing(m, target_spacing, is_label=True)
                          for k, m in _read_masks(s, mask_folders).items()}

    # common size after cropping
    sizes = []
    for img in phases.values():
        lo = img.TransformPhysicalPointToIndex(bbox_min)
        hi = img.TransformPhysicalPointToIndex(bbox_max)
        sizes.append([hi[i] - lo[i] for i in range(3)])
    target_size = np.max(sizes, axis=0)

    for s in phase_scans:
        region = _crop_region(phases[s], bbox_min, bbox_max)
        _write(_crop_and_pad(phases[s], region, target_size, IMAGE_PAD_VALUE), image_file(output_images, s),
               is_label=False)
        for kind, m in phase_masks[s].items():
            _write(_crop_and_pad(m, region, target_size, 0), mask_file(output_mask_folders[kind], s), is_label=True)

    # register all other scans to the first cropped scan
    reference = phases[phase_scans[0]]
    region = _crop_region(reference, bbox_min, bbox_max)
    transforms = {}
    for s in other_scans:
        moving = sitk.Cast(sitk.ReadImage(str(image_file(input_images, s))), sitk.sitkFloat32)
        moving = resample_to_spacing(moving, target_spacing)
        transform = translation_registration(reference, moving, seed)
        transforms[s] = transform
        registered = sitk.Resample(moving, reference, transform, sitk.sitkLinear, IMAGE_PAD_VALUE)
        _write(_crop_and_pad(registered, region, target_size, IMAGE_PAD_VALUE), image_file(output_images, s),
               is_label=False)
        for kind, m in _read_masks(s, mask_folders).items():
            m = sitk.Cast(resample_to_spacing(m, target_spacing, is_label=True), sitk.sitkUInt8)
            m = sitk.Resample(m, reference, transform, sitk.sitkNearestNeighbor, 0)
            _write(_crop_and_pad(m, region, target_size, 0), mask_file(output_mask_folders[kind], s), is_label=True)
    return transforms


def align_patient_translation(scans: List[str], input_images: Path, output_images: Path, mask_folders: Dict[str, Path],
                        output_mask_folders: Dict[str, Path], seed: Optional[int] = 42) -> Dict[str, sitk.Transform]:
    # the first scan is the reference and is copied unchanged, returns the transforms of all other scans
    shutil.copy(image_file(input_images, scans[0]), image_file(output_images, scans[0]))
    for kind, m in _read_masks(scans[0], mask_folders).items():
        _write(m, mask_file(output_mask_folders[kind], scans[0]), is_label=True)
    reference = sitk.Cast(sitk.ReadImage(str(image_file(input_images, scans[0]))), sitk.sitkFloat32)

    transforms = {}
    for s in scans[1:]:
        moving = sitk.Cast(sitk.ReadImage(str(image_file(input_images, s))), sitk.sitkFloat32)
        transform = translation_registration(reference, moving, seed)
        transforms[s] = transform
        _write(sitk.Resample(moving, reference, transform, sitk.sitkLinear, IMAGE_PAD_VALUE),
               image_file(output_images, s), is_label=False)
        for kind, m in _read_masks(s, mask_folders).items():
            m = sitk.Resample(sitk.Cast(m, sitk.sitkUInt8), reference, transform, sitk.sitkNearestNeighbor, 0)
            _write(m, mask_file(output_mask_folders[kind], s), is_label=True)
    return transforms


def align_clicks(clicks: Dict[str, List[List[float]]], transforms: Dict[str, sitk.Transform],
                 output_images: Path) -> Dict[str, List[List[float]]]:
    """Move clicks (physical coordinates) along with their scan. Registration resamples the moving scan at
    transform(p) for every output point p, so a click q on the moving scan ends up at inverse_transform(q)."""
    aligned = {}
    for s, points in clicks.items():
        if s in transforms:
            inverse = transforms[s].GetInverse()
            points = [list(inverse.TransformPoint([float(x) for x in p])) for p in points]
        aligned[s] = [list(map(float, p)) for p in points]
        image = sitk.ReadImage(str(image_file(output_images, s)))
        size = np.array(image.GetSize())
        for p in aligned[s]:
            index = np.array(image.TransformPhysicalPointToContinuousIndex(p))
            if np.any(index < -0.5) or np.any(index > size - 0.5):
                warnings.warn(f"Click {p} of scan {s} lies outside the aligned image.")
    return aligned


def align_patient(patient: str, scans: List[str], input_images: Path, output_images: Path,
                  mask_folders: Dict[str, Path], output_mask_folders: Dict[str, Path], mode: str = "default",
                  seed: Optional[int] = 42,
                  clicks: Optional[Dict[str, List[List[float]]]] = None) -> Dict[str, List[List[float]]]:
    """Aligns all scans of a patient and returns the aligned clicks of its scans (if given)."""
    clicks = {s: p for s, p in (clicks or {}).items() if s in scans}
    missing = [s for s in scans if not image_file(input_images, s).exists()]
    if missing:
        raise FileNotFoundError(f"Patient {patient}: images not found for {missing}")

    if len(scans) == 1:
        shutil.copy(image_file(input_images, scans[0]), image_file(output_images, scans[0]))
        for kind, m in _read_masks(scans[0], mask_folders).items():
            _write(m, mask_file(output_mask_folders[kind], scans[0]), is_label=True)
        return align_clicks(clicks, {}, output_images)

    if mode == "default":
        transforms = align_patient_crop(scans, scans[1:], input_images, output_images, mask_folders,
                                        output_mask_folders, seed)
    elif mode == "crop":
        transforms = align_patient_crop(scans, scans, input_images, output_images, mask_folders, output_mask_folders,
                                        seed)
    elif mode == "translation":
        transforms = align_patient_translation(scans, input_images, output_images, mask_folders, output_mask_folders, seed)
    else:
        raise ValueError(f"Unknown align mode {mode}. Use one of {ALIGN_MODES}.")

    shapes = {sitk.ReadImage(str(image_file(output_images, s))).GetSize() for s in scans}
    if len(shapes) != 1:
        raise RuntimeError(f"Patient {patient}: aligned scans have different shapes {shapes}")
    return align_clicks(clicks, transforms, output_images)


def _align_patient_star(kwargs):
    return align_patient(**kwargs)


def align_entry_point():
    parser = argparse.ArgumentParser(
        description="Align all scans of each patient onto a common grid. Input files are named "
                    "<scan>_0000.nii.gz (images) and <scan>.nii.gz (labels, prompts). Labels and prompts are "
                    "binarised (> 0 -> 1).")
    parser.add_argument("-i", type=Path, required=True, help="Folder with the unaligned images.")
    parser.add_argument("-o", type=Path, required=True,
                        help="Output folder. Creates images/ (and labels/, prompts/, clicks.json if given) and "
                             "patients.json.")
    parser.add_argument("-pat", type=Path, required=True,
                        help="patients.json: patient ID -> list of scan identifiers. The first scan is the baseline.")
    parser.add_argument("-l", "--labels", type=Path, default=None, help="Folder with unaligned labels (optional).")
    parser.add_argument("-p", "--prompts", type=Path, default=None,
                        help="Folder with the segmentation prompts (contours of the baseline scans) for the primed "
                             "model (optional).")
    parser.add_argument("-c", "--clicks", type=Path, default=None,
                        help="Click json (see sbrt_make_centroids / sbrt_convert_clicks), moved along with the scans "
                             "and written to <output>/clicks.json (optional).")
    parser.add_argument("--align", type=str, default="default", choices=ALIGN_MODES,
                        help="default: all scans except the baseline are resampled to their smallest common spacing "
                             "and cropped to their common region (e.g. the breathing phases of a 4D-CT), the baseline "
                             "is registered to them (translation). crop: resample and crop all scans. translation: "
                             "register all scans to the baseline (translation). Default: default")
    parser.add_argument("-np", type=int, default=1,
                        help="Number of patients processed in parallel (about 4 GB RAM each). Default: 1")
    args = parser.parse_args()

    patients = json.loads(args.pat.read_text())
    clicks = load_clicks(args.clicks) if args.clicks is not None else None
    mask_folders = {k: v for k, v in (("labels", args.labels), ("prompts", args.prompts)) if v is not None}
    output_mask_folders = {k: args.o / k for k in mask_folders}
    output_images = args.o / "images"
    for folder in [output_images, *output_mask_folders.values()]:
        folder.mkdir(parents=True, exist_ok=True)

    jobs = [dict(patient=p, scans=s, input_images=args.i, output_images=output_images, mask_folders=mask_folders,
                 output_mask_folders=output_mask_folders, mode=args.align, clicks=clicks)
            for p, s in patients.items() if len(s) > 0]
    if args.np > 1:
        with ProcessPoolExecutor(args.np) as executor:
            aligned_clicks = list(tqdm(executor.map(_align_patient_star, jobs), total=len(jobs),
                                       desc="Aligning patients"))
    else:
        aligned_clicks = [_align_patient_star(job) for job in tqdm(jobs, desc="Aligning patients")]
    if clicks is not None:
        aligned_clicks = {s: p for c in aligned_clicks for s, p in c.items()}
        missing = [s for s in clicks if s not in aligned_clicks]
        if missing:
            warnings.warn(f"Clicks of {missing} were dropped, these scans are not in {args.pat}.")
        save_clicks(aligned_clicks, args.o / "clicks.json")

    (args.o / "patients.json").write_text(json.dumps({p: s for p, s in patients.items() if len(s) > 0}, indent=4))


if __name__ == "__main__":
    align_entry_point()
