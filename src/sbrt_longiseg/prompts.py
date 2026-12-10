from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence, Union

import cc3d
import numpy as np
import SimpleITK as sitk
from skimage.morphology import ball


PROMPT_RADIUS = 5


def draw_balls(shape: Sequence[int], centers: np.ndarray, radius: int = PROMPT_RADIUS,
               dtype=np.uint8) -> np.ndarray:
    """Ball of the given radius (in voxels) around every center (voxel indices), drawn as during training: the
    bounding box of a later ball overwrites earlier ones."""
    prompt_mask = np.zeros(shape, dtype=dtype)
    b = ball(radius)
    for c in np.asarray(centers, dtype=int).reshape(-1, 3):
        seg_min = np.maximum(0, c - radius)
        seg_max = np.minimum(shape, c + radius + 1)
        if np.any(seg_min >= seg_max):
            continue
        ball_min = radius - (c - seg_min)
        ball_max = radius + (seg_max - c)
        prompt_mask[seg_min[0]:seg_max[0], seg_min[1]:seg_max[1], seg_min[2]:seg_max[2]] = \
            b[ball_min[0]:ball_max[0], ball_min[1]:ball_max[1], ball_min[2]:ball_max[2]]
    return prompt_mask


def get_point_prompts(seg: np.ndarray, radius: int = PROMPT_RADIUS) -> np.ndarray:
    """Training prompt: ball at the centroid of every connected component of a (preprocessed) segmentation."""
    seg[seg < 0] = 0
    l_out = cc3d.connected_components(seg[0], return_N=False)
    stats = cc3d.statistics(l_out)
    centroids = stats["centroids"][1:]
    # cc3d returns NaN centroids for labels that do not exist
    centroids = centroids[~np.isnan(centroids).any(axis=1)].astype(int)
    return draw_balls(seg.shape[1:], centroids, radius, seg.dtype)[None]


def physical_centroids(mask: sitk.Image) -> List[List[float]]:
    """Physical coordinates (mm, x, y, z as in SimpleITK) of the centroid of every connected component of a mask."""
    components = cc3d.connected_components(sitk.GetArrayViewFromImage(mask) > 0, return_N=False)
    centroids = cc3d.statistics(components)["centroids"][1:]  # array order z, y, x
    centroids = centroids[~np.isnan(centroids).any(axis=1)]
    return [list(mask.TransformContinuousIndexToPhysicalPoint([float(i) for i in c[::-1]])) for c in centroids]


def load_clicks(path: Union[str, Path]) -> Dict[str, List[List[float]]]:
    """Click file: scan identifier -> list of clicks in physical coordinates (mm, x, y, z as in SimpleITK)."""
    clicks = json.loads(Path(path).read_text())
    for scan, points in clicks.items():
        points = np.asarray(points, dtype=float)
        if points.size > 0 and (points.ndim != 2 or points.shape[1] != 3):
            raise ValueError(f"Clicks of {scan} in {path} must be a list of [x, y, z] coordinates.")
    return clicks


def save_clicks(clicks: Dict[str, List[List[float]]], path: Union[str, Path]):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({k: [[float(x) for x in p] for p in v] for k, v in clicks.items()}, indent=4))


def clicks_to_preprocessed_indices(points: Sequence[Sequence[float]], properties: dict,
                                   transpose_forward: Sequence[int], preprocessed_shape: Sequence[int]) -> np.ndarray:
    """Map physical click coordinates to voxel indices of the preprocessed image (transpose -> crop -> resample).

    ``properties`` are the properties LongiSeg's preprocessor returns for the image the clicks belong to.
    """
    if "sitk_stuff" not in properties:
        raise NotImplementedError("Clicks are only supported for images read with SimpleITK (SimpleITKIO).")
    if len(points) == 0:
        return np.zeros((0, 3), dtype=int)
    geometry = properties["sitk_stuff"]
    direction = np.asarray(geometry["direction"], dtype=float).reshape(3, 3)
    scale = direction @ np.diag(geometry["spacing"])
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    index = np.linalg.solve(scale, (points - np.asarray(geometry["origin"])).T).T[:, ::-1]  # array order z, y, x
    index = index[:, list(transpose_forward)]
    offset = np.array([0 if b[0] is None else b[0] for b in properties["bbox_used_for_cropping"]])
    index = index - offset
    old_shape = np.asarray(properties["shape_after_cropping_and_before_resampling"], dtype=float)
    new_shape = np.asarray(preprocessed_shape, dtype=float)
    # voxel centres as in skimage/scipy (grid_mode) and torch (align_corners=False) resampling
    index = (index + 0.5) * new_shape / old_shape - 0.5
    # truncated like the centroids during training; rounding first removes floating point errors (45.9999 -> 46)
    return np.floor(np.round(index, 4)).astype(int)
