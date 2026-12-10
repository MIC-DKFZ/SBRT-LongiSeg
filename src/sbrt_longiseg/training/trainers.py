from __future__ import annotations

import multiprocessing
import warnings
from time import sleep

import numpy as np
import torch
from batchgenerators.utilities.file_and_folder_operations import join, maybe_mkdir_p
from torch import distributed as dist

from longiseg.configuration import default_num_processes
from longiseg.evaluation.evaluate_predictions import compute_metrics_on_folder
from longiseg.inference.export_prediction import export_prediction_from_logits
from longiseg.inference.predict_from_raw_data_longi import LongiSegPredictor
from longiseg.inference.sliding_window_prediction import compute_gaussian
from longiseg.training.LongiSegTrainer.variants.longitudinal.LongiSegTrainerPrimed import LongiSegTrainerPrimed
from longiseg.utilities.file_path_utilities import check_workers_alive_and_busy
from longiseg.utilities.label_handling.label_handling import convert_labelmap_to_one_hot

from sbrt_longiseg.prompts import get_point_prompts


class _PromptOnCrop:

    def __init__(self, seg):
        self.seg = seg

    @property
    def shape(self):
        return self.seg.shape

    def __getitem__(self, item):
        return get_point_prompts(np.array(self.seg[item]))


class _PromptedDataset:

    def __init__(self, dataset):
        self._dataset = dataset

    def __getattr__(self, name):
        if name == "_dataset":
            raise AttributeError(name)
        return getattr(self._dataset, name)

    def __len__(self):
        return len(self._dataset)

    def load_case(self, patient):
        data_current, seg_current, data_prior, seg_prior, seg_prev, properties = self._dataset.load_case(patient)
        return data_current, seg_current, data_prior, _PromptOnCrop(seg_prior), seg_prev, properties


class LongiSegTrainerPrompted(LongiSegTrainerPrimed):

    def get_tr_and_val_datasets(self):
        dataset_tr, dataset_val = super().get_tr_and_val_datasets()
        return _PromptedDataset(dataset_tr), _PromptedDataset(dataset_val)

    def perform_actual_validation(self, save_probabilities: bool = False):
        self.set_deep_supervision_enabled(False)
        self.network.eval()

        predictor = LongiSegPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
                                      perform_everything_on_device=True, device=self.device, verbose=False,
                                      verbose_preprocessing=False, allow_tqdm=False)
        predictor.manual_initialization(self.network, self.plans_manager, self.configuration_manager, None,
                                        self.dataset_json, self.__class__.__name__,
                                        self.inference_allowed_mirroring_axes)

        with multiprocessing.get_context("spawn").Pool(default_num_processes) as segmentation_export_pool:
            worker_list = [i for i in segmentation_export_pool._pool]
            validation_output_folder = join(self.output_folder, 'validation')
            maybe_mkdir_p(validation_output_folder)

            _, val_keys = self.do_split()
            if self.is_ddp:
                last_barrier_at_idx = len(val_keys) // dist.get_world_size() - 1
                val_keys = val_keys[self.local_rank:: dist.get_world_size()]

            dataset_val = self.dataset_class(self.preprocessed_dataset_folder, val_keys,
                                             folder_with_segs_from_previous_stage=self.folder_with_segs_from_previous_stage)

            if self.configuration_manager.next_stage_names is not None or self.is_cascaded:
                raise NotImplementedError("Cascaded is not implemented for longitudinal segmentation")

            results = []
            for i, p in enumerate(dataset_val.patients):
                scans = dataset_val.patients[p]
                for k_c, k_p in zip(scans, scans[:1] + scans[:-1]):
                    proceed = not check_workers_alive_and_busy(segmentation_export_pool, worker_list, results,
                                                               allowed_num_queued=2)
                    while not proceed:
                        sleep(0.1)
                        proceed = not check_workers_alive_and_busy(segmentation_export_pool, worker_list, results,
                                                                   allowed_num_queued=2)

                    self.print_to_log_file(f"predicting {k_c}")
                    data_current, _, _, properties = dataset_val.load_single_scan(k_c)
                    data_prior, seg_prior, _, _ = dataset_val.load_single_scan(k_p)

                    prompt = get_point_prompts(np.array(seg_prior[:]))
                    data = np.vstack((data_current[:], data_prior[:], convert_labelmap_to_one_hot(
                        prompt, self.label_manager.foreground_labels, output_dtype=data_current.dtype).squeeze(1)))
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        data = torch.from_numpy(data[:])

                    output_filename_truncated = join(validation_output_folder, k_c)
                    prediction = predictor.predict_sliding_window_return_logits(data).cpu()

                    results.append(
                        segmentation_export_pool.starmap_async(
                            export_prediction_from_logits, (
                                (prediction, properties, self.configuration_manager, self.plans_manager,
                                 self.dataset_json, output_filename_truncated, save_probabilities),
                            )
                        )
                    )

                if self.is_ddp and i < last_barrier_at_idx and (i + 1) % 4 == 0:
                    dist.barrier()

            _ = [r.get() for r in results]

        if self.is_ddp:
            dist.barrier()

        if self.local_rank == 0:
            metrics = compute_metrics_on_folder(join(self.preprocessed_dataset_folder_base, 'gt_segmentations'),
                                                validation_output_folder,
                                                join(validation_output_folder, 'summary.json'),
                                                self.plans_manager.image_reader_writer_class(),
                                                self.dataset_json["file_ending"],
                                                self.label_manager.foreground_regions if self.label_manager.has_regions
                                                else self.label_manager.foreground_labels,
                                                self.label_manager.ignore_label, chill=True,
                                                num_processes=default_num_processes * dist.get_world_size() if
                                                self.is_ddp else default_num_processes)
            self.print_to_log_file("Validation complete", also_print_to_console=True)
            self.print_to_log_file("Mean Validation Dice: ", (metrics['foreground_mean']["Dice"]),
                                   also_print_to_console=True)

        self.set_deep_supervision_enabled(True)
        compute_gaussian.cache_clear()
