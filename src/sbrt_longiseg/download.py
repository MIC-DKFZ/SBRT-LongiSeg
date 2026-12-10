from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


HF_REPO_ID = "ykirchhoff/SBRT-LongiModels"

MODELS = {
    "prompted": "LongiSegTrainerPrompted__nnUNetPlans__3d_fullres",
    "primed": "LongiSegTrainerPrimed__nnUNetPlans__3d_fullres",
}
FOLDS = {
    "fast": ["fold_all"],
    "default": [f"fold_{i}" for i in range(5)],
    "full": [f"fold_{i}" for i in range(5)] + ["fold_all"],
}


def download_model(model: str, mode: str, output_folder: Path) -> Path:
    model_dir = MODELS[model]
    patterns = [f"{model_dir}/plans.json", f"{model_dir}/dataset.json"]
    patterns += [f"{model_dir}/{fold}/checkpoint_final.pth" for fold in FOLDS[mode]]
    snapshot_download(repo_id=HF_REPO_ID, allow_patterns=patterns, local_dir=output_folder)
    return Path(output_folder) / model_dir


def download_entry_point():
    parser = argparse.ArgumentParser(description="Download a pretrained SBRT-LongiSeg model from Hugging Face.")
    parser.add_argument("-m", type=str, required=True, choices=sorted(MODELS),
                        help="prompted (click on the baseline scan) or primed (full contour on the baseline scan).")
    parser.add_argument("-t", type=str, default="default", choices=list(FOLDS),
                        help="fast: the model trained on all training data (fold_all), for inference with "
                             "'-f all --disable_tta'. default: the five cross-validation models (fold_0 - fold_4), "
                             "for inference with '-f 0 1 2 3 4'. full: both. Default: default")
    parser.add_argument("-o", type=Path, default=Path("SBRT-LongiSeg_models"),
                        help="Output folder. Default: SBRT-LongiSeg_models")
    args = parser.parse_args()

    model_folder = download_model(args.m, args.t, args.o)
    print(f"Model downloaded to {model_folder}. Pass this folder to sbrt_predict with -m.")


if __name__ == "__main__":
    download_entry_point()
