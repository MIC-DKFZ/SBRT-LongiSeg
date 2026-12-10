from __future__ import annotations

import argparse

import torch
from batchgenerators.utilities.file_and_folder_operations import maybe_mkdir_p

from sbrt_longiseg.inference.predictor import SBRTLongiSegPredictor


def get_device(device: str) -> torch.device:
    assert device in ("cpu", "cuda", "mps"), f"-device must be cpu, cuda or mps, got {device}"
    if device == "cpu":
        import multiprocessing
        torch.set_num_threads(multiprocessing.cpu_count())
    elif device == "cuda":
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    return torch.device(device)


def predict_entry_point():
    parser = argparse.ArgumentParser(
        description="Contour lung tumours on all scans of SBRT patients with (prompted) LongiSeg. Every scan is "
                    "processed together with the baseline scan, which must be the first scan of each patient in the "
                    "patients json.")
    parser.add_argument("-i", type=str, required=True,
                        help="Folder with the aligned images (output of sbrt_align), named <scan>_0000.nii.gz.")
    parser.add_argument("-o", type=str, required=True, help="Output folder for the predicted segmentations.")
    parser.add_argument("-pat", type=str, required=True,
                        help="patients.json: patient ID -> list of scan identifiers, baseline first.")
    parser.add_argument("-m", type=str, required=True,
                        help="Trained model folder (containing dataset.json, plans.json and fold_X subfolders).")
    parser.add_argument("-prompt", type=str, default=None,
                        help="Prompt on the baseline scans. Prompted model: click json (see sbrt_make_centroids and "
                             "sbrt_convert_clicks). Primed model: folder with the segmentation prompts (<baseline>.nii.gz).")
    parser.add_argument("-f", nargs="+", type=str, default=["0", "1", "2", "3", "4"],
                        help="Folds to use. Default: 0 1 2 3 4 (the five-fold ensemble). Use all for the model "
                             "trained on all training data.")
    parser.add_argument("--disable_tta", action="store_true",
                        help="Disable mirroring test-time augmentation (about 8x faster).")
    parser.add_argument("-step_size", type=float, default=0.5, help="Sliding window step size. Default: 0.5")
    parser.add_argument("-chk", type=str, default="checkpoint_final.pth", help="Checkpoint name.")
    parser.add_argument("-npp", type=int, default=2, help="Processes for preprocessing. Default: 2")
    parser.add_argument("-nps", type=int, default=2, help="Processes for segmentation export. Default: 2")
    parser.add_argument("-device", type=str, default="cuda", help="cuda, cpu or mps. Default: cuda")
    parser.add_argument("--save_probabilities", action="store_true", help="Also export softmax probabilities.")
    parser.add_argument("--continue_prediction", "--c", action="store_true",
                        help="Do not overwrite existing predictions.")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--disable_progress_bar", action="store_true")
    args = parser.parse_args()

    folds = [f if f == "all" else int(f) for f in args.f]
    maybe_mkdir_p(args.o)
    predictor = SBRTLongiSegPredictor(tile_step_size=args.step_size,
                                      use_gaussian=True,
                                      use_mirroring=not args.disable_tta,
                                      perform_everything_on_device=True,
                                      device=get_device(args.device),
                                      verbose=args.verbose,
                                      verbose_preprocessing=args.verbose,
                                      allow_tqdm=not args.disable_progress_bar)
    predictor.initialize_from_trained_model_folder(args.m, folds, args.chk)
    predictor.predict_patients(args.i, args.o, args.pat, args.prompt,
                               save_probabilities=args.save_probabilities,
                               overwrite=not args.continue_prediction,
                               num_processes_preprocessing=args.npp,
                               num_processes_segmentation_export=args.nps)


if __name__ == "__main__":
    predict_entry_point()
