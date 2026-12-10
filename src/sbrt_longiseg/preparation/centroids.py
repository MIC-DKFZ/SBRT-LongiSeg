"""Click files: one json with the clicks (physical coordinates in mm, x, y, z as in SimpleITK) per scan.

``sbrt_make_centroids`` simulates clicks from reference contours, ``sbrt_convert_clicks`` converts clicks given as
masks. Both take the centroid of every connected component, in the mask's own voxel grid (before any resampling).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import SimpleITK as sitk
from tqdm import tqdm

from sbrt_longiseg.prompts import physical_centroids, save_clicks


def masks_to_clicks(mask_folder: Path, output_file: Path, patients_file: Optional[Path] = None) -> Dict[str, List[List[float]]]:
    if patients_file is not None:
        scans = [s[0] for s in json.loads(Path(patients_file).read_text()).values() if len(s) > 0]
    else:
        scans = sorted(f.name[:-len(".nii.gz")] for f in Path(mask_folder).glob("*.nii.gz"))

    clicks = {}
    for scan in tqdm(scans, desc="Creating clicks"):
        f = Path(mask_folder) / f"{scan}.nii.gz"
        if not f.exists():
            print(f"{f} not found, skipping.")
            continue
        clicks[scan] = physical_centroids(sitk.ReadImage(str(f)))
        if len(clicks[scan]) == 0:
            print(f"{f} is empty, no clicks for {scan}.")
    save_clicks(clicks, output_file)
    return clicks


def _parser(description: str, mask_help: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("-i", type=Path, required=True, help=mask_help)
    parser.add_argument("-o", type=Path, required=True, help="Output json with the clicks of every scan.")
    parser.add_argument("-pat", type=Path, default=None,
                        help="patients.json. If given, clicks are only created for the baseline scans.")
    return parser


def make_centroids_entry_point():
    parser = _parser("Simulate clicks from reference contours: one click at the centroid of every connected "
                     "component. Only the clicks on the baseline scans are needed for inference.",
                     "Folder with the reference contours (<scan>.nii.gz).")
    args = parser.parse_args()
    masks_to_clicks(args.i, args.o, args.pat)


def convert_clicks_entry_point():
    parser = _parser("Convert clicks given as masks (one or a few voxels per tumour) into a click json. Every "
                     "connected component is one click, placed at its centroid.",
                     "Folder with the click masks (<scan>.nii.gz).")
    args = parser.parse_args()
    masks_to_clicks(args.i, args.o, args.pat)


if __name__ == "__main__":
    make_centroids_entry_point()
