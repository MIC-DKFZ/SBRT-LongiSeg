from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from tqdm import tqdm

from longiseg.evaluation.metrics.detection_metrics import compute_detection_metrics
from longiseg.evaluation.metrics.distance_metrics import SSD
from longiseg.evaluation.metrics.surface_metrics import NSD
from longiseg.evaluation.metrics.volumetric_metrics import compute_volumetric_metrics


def relative_absolute_volume_difference(gt: np.ndarray, pred: np.ndarray) -> float:
    gt_vol = np.sum(gt.astype(np.float32))
    pred_vol = np.sum(pred.astype(np.float32))
    if gt_vol == 0:
        return 1.0 if pred_vol > 0 else 0.0
    return float(abs(gt_vol - pred_vol) / gt_vol)


def evaluate_scan(args):
    patient, scan, gt_file, pred_file = args
    gt_img = sitk.ReadImage(str(gt_file))
    pred_img = sitk.ReadImage(str(pred_file))
    spacing = gt_img.GetSpacing()[::-1]
    gt = (sitk.GetArrayFromImage(gt_img) > 0).astype(np.uint8)  # binarise
    pred = (sitk.GetArrayFromImage(pred_img) > 0).astype(np.uint8)
    if gt.shape != pred.shape:
        raise RuntimeError(f"Shape mismatch for {scan}: reference {gt.shape}, prediction {pred.shape}")

    dice, iou, recall, precision, tp, fp, fn, _ = compute_volumetric_metrics(gt, pred, None)
    nsd = NSD(gt, pred, spacing, 1, None)
    assd, hd95 = SSD(gt, pred, spacing, None)
    if (gt.sum() == 0) != (pred.sum() == 0):
        assd, hd95 = np.nan, np.nan  # distances are undefined if exactly one of reference and prediction is empty
    f1, inst_recall, inst_precision, *_ = compute_detection_metrics(gt, pred, spacing=spacing, ignore_mask=None)
    return patient, scan, {
        "dice": float(dice),
        "hd95": float(hd95),
        "detected": 1.0 if iou > 0 else 0.0,
        "iou": float(iou),
        "recall": float(recall),
        "precision": float(precision),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "ravd": relative_absolute_volume_difference(gt, pred),
        "nsd": float(nsd),
        "assd": float(assd),
        "inst_F1": float(f1),
        "inst_recall": float(inst_recall),
        "inst_precision": float(inst_precision),
    }


def evaluate(gt_folder: Path, pred_folder: Path, patients_file: Path, output_file: Path,
             exclude_baseline: bool = False, num_processes: int = 4) -> dict:
    patients = json.loads(Path(patients_file).read_text())
    tasks, missing = [], []
    for patient, scans in patients.items():
        for scan in (scans[1:] if exclude_baseline else scans):
            gt_file = Path(gt_folder) / f"{scan}.nii.gz"
            pred_file = Path(pred_folder) / f"{scan}.nii.gz"
            if not gt_file.exists():
                continue  # no reference contour for this scan
            if not pred_file.exists():
                missing.append(scan)
                continue
            tasks.append((patient, scan, gt_file, pred_file))
    if missing:
        print(f"WARNING: {len(missing)} scans with reference contour have no prediction, e.g. {missing[:3]}")
    if not tasks:
        raise RuntimeError("No scans to evaluate.")

    with Pool(num_processes) as pool:
        results = list(tqdm(pool.imap_unordered(evaluate_scan, tasks), total=len(tasks), desc="Evaluating"))

    rows = [{"patient": p, "scan": s, **m} for p, s, m in results]
    df = pd.DataFrame(rows).sort_values(["patient", "scan"])
    metric_names = [c for c in df.columns if c not in ("patient", "scan")]
    # undefined distances (NaN) are ignored in the medians
    per_patient = df.groupby("patient")[metric_names].median()
    summary = {
        "num_patients": int(per_patient.shape[0]),
        "num_scans": int(df.shape[0]),
        "detection_rate": float(df["detected"].mean()),
        "median": per_patient.median().to_dict(),
        "iqr": (per_patient.quantile(0.75) - per_patient.quantile(0.25)).to_dict(),
    }

    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_file, index=False)
    per_patient.to_csv(output_file.with_name(output_file.stem + "_per_patient.csv"))
    # undefined values (NaN) are written as null to keep the json valid
    summary = json.loads(json.dumps(summary).replace("NaN", "null"))
    output_file.with_suffix(".json").write_text(json.dumps(summary, indent=4))
    return summary


def evaluate_entry_point():
    parser = argparse.ArgumentParser(description="Evaluate SBRT-LongiSeg predictions against reference contours.")
    parser.add_argument("-ref", type=Path, required=True, help="Folder with the reference contours.")
    parser.add_argument("-pred", type=Path, required=True, help="Folder with the predictions.")
    parser.add_argument("-pat", type=Path, required=True, help="patients.json (baseline first).")
    parser.add_argument("-o", type=Path, default=None,
                        help="Output csv with per-scan metrics. Default: <pred>/evaluation.csv. A csv with the "
                             "per-patient medians and a json summary are written next to it.")
    parser.add_argument("--exclude_baseline", action="store_true",
                        help="Do not evaluate the baseline scan.")
    parser.add_argument("-np", type=int, default=4, help="Number of processes. Default: 4")
    args = parser.parse_args()

    summary = evaluate(args.ref, args.pred, args.pat, args.o or args.pred / "evaluation.csv",
                       args.exclude_baseline, args.np)
    print(f"{summary['num_patients']} patients, {summary['num_scans']} scans")
    def fmt(value):
        return "n/a" if value is None else f"{value:.3f}"  # undefined, e.g. HD95 if every prediction is empty

    for metric in ("dice", "hd95"):
        print(f"{metric:>5}: median {fmt(summary['median'][metric])}, IQR {fmt(summary['iqr'][metric])} "
              f"(per-patient medians)")
    print(f"detection rate: {summary['detection_rate']:.3f} (scans with DSC > 0)")


if __name__ == "__main__":
    evaluate_entry_point()
