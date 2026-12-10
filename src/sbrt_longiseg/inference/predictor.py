from __future__ import annotations

import inspect
import os
import shutil
import warnings
from copy import deepcopy
from typing import List, Optional, Tuple, Union

from batchgenerators.utilities.file_and_folder_operations import isfile, join, load_json, maybe_mkdir_p, save_json

import longiseg
from longiseg.configuration import default_num_processes
from longiseg.inference.predict_from_raw_data_longi import LongiSegPredictor
from longiseg.training.LongiSegTrainer.variants.longitudinal.LongiSegTrainerPrimed import LongiSegTrainerPrimed
from longiseg.utilities.json_export import recursive_fix_for_json_export
from longiseg.utilities.utils import create_paths_fn, get_identifiers_from_splitted_dataset_folder

from sbrt_longiseg.inference.data_iterators import preprocessing_iterator_fromfiles
from sbrt_longiseg.prompts import load_clicks
from sbrt_longiseg.trainer_lookup import find_trainer_class, register
from sbrt_longiseg.training.trainers import LongiSegTrainerPrompted


register()


def get_prompt_type(trainer_name: str) -> Optional[str]:
    """Prompt on the baseline scan: clicks (json, see sbrt_make_centroids) for the prompted model and its subclasses,
    the full contour (folder with masks) for the primed model and its subclasses, None otherwise."""
    trainer_class = find_trainer_class(join(longiseg.__path__[0], "training", "LongiSegTrainer"), trainer_name,
                                       "longiseg.training.LongiSegTrainer")
    if trainer_class is None:
        return None
    if issubclass(trainer_class, LongiSegTrainerPrompted):
        return "clicks"
    if issubclass(trainer_class, LongiSegTrainerPrimed):
        return "contour"
    return None


def create_baseline_lists(folder: str, file_ending: str, patients: dict, prompt: Optional[str] = None,
                          prompt_type: Optional[str] = None) -> Tuple[List[List], List[str]]:
    clicks = load_clicks(prompt) if prompt_type == "clicks" else None
    identifiers = set(get_identifiers_from_splitted_dataset_folder(folder, file_ending))
    files = sorted(f for f in os.listdir(folder) if f.endswith(file_ending))
    cases, case_ids = [], []
    for patient, scans in patients.items():
        if len(scans) == 0:
            continue
        missing = [s for s in scans if s not in identifiers]
        if scans[0] in missing:
            warnings.warn(f"Baseline scan {scans[0]} of patient {patient} not found in {folder}, skipping patient.")
            continue
        if missing:
            warnings.warn(f"Patient {patient}: scans {missing} not found in {folder}, skipping them.")
        baseline = create_paths_fn(folder, files, file_ending, scans[0])
        baseline_prompt = None
        if clicks is not None:
            if scans[0] not in clicks:
                raise FileNotFoundError(f"No clicks for baseline scan {scans[0]} of patient {patient} in {prompt}.")
            baseline_prompt = clicks[scans[0]]
        elif prompt is not None:
            baseline_prompt = join(prompt, scans[0] + file_ending)
            if not isfile(baseline_prompt):
                raise FileNotFoundError(f"Contour {baseline_prompt} of baseline scan {scans[0]} of patient {patient} "
                                        f"does not exist.")
        for scan in scans:
            if scan in missing:
                continue
            current = create_paths_fn(folder, files, file_ending, scan)
            cases.append([current, baseline] if baseline_prompt is None else [current, baseline, baseline_prompt])
            case_ids.append(scan)
    return cases, case_ids


class SBRTLongiSegPredictor(LongiSegPredictor):

    @property
    def prompt_type(self) -> Optional[str]:
        return get_prompt_type(self.trainer_name)

    def predict_patients(self,
                         source_folder: str,
                         output_folder: str,
                         patient_file: str,
                         prompt: Optional[str] = None,
                         save_probabilities: bool = False,
                         overwrite: bool = True,
                         num_processes_preprocessing: int = default_num_processes,
                         num_processes_segmentation_export: int = default_num_processes,
                         num_parts: int = 1,
                         part_id: int = 0):
        assert part_id < num_parts, "part_id must be smaller than num_parts (we start counting at 0)"
        if self.prompt_type is None and prompt is not None:
            warnings.warn(f"{self.trainer_name} does not use prompts, ignoring {prompt}.")
            prompt = None
        elif self.prompt_type == "clicks" and (prompt is None or not isfile(prompt) or not prompt.endswith(".json")):
            raise ValueError(f"{self.trainer_name} needs the clicks on the baseline scans as json file (see "
                             f"sbrt_make_centroids and sbrt_convert_clicks), got {prompt}.")
        elif self.prompt_type == "contour" and (prompt is None or not os.path.isdir(prompt)):
            raise ValueError(f"{self.trainer_name} needs a folder with the segmentation prompts (contours of the baseline scans), got "
                             f"{prompt}.")

        my_init_kwargs = {k: locals()[k] for k in inspect.signature(self.predict_patients).parameters.keys()}
        my_init_kwargs = deepcopy(my_init_kwargs)
        recursive_fix_for_json_export(my_init_kwargs)
        maybe_mkdir_p(output_folder)
        save_json(my_init_kwargs, join(output_folder, 'predict_from_raw_data_args.json'))
        save_json(self.dataset_json, join(output_folder, 'dataset.json'), sort_keys=False)
        save_json(self.plans_manager.plans, join(output_folder, 'plans.json'), sort_keys=False)

        if self.configuration_manager.previous_stage_name is not None:
            raise NotImplementedError("Cascaded is not implemented for longitudinal segmentation")

        patients = load_json(patient_file)
        if not os.path.exists(join(output_folder, 'patients.json')) or \
                not os.path.samefile(patient_file, join(output_folder, 'patients.json')):
            shutil.copy(patient_file, join(output_folder, 'patients.json'))

        file_ending = self.dataset_json['file_ending']
        cases, case_ids = create_baseline_lists(source_folder, file_ending, patients, prompt, self.prompt_type)
        print(f'There are {len(cases)} scans to predict')
        cases, case_ids = cases[part_id::num_parts], case_ids[part_id::num_parts]
        output_files = [join(output_folder, i) for i in case_ids]

        if not overwrite:
            keep = [i for i, o in enumerate(output_files)
                    if not (isfile(o + file_ending) and (not save_probabilities or isfile(o + '.npz')))]
            cases = [cases[i] for i in keep]
            output_files = [output_files[i] for i in keep]
            print(f'overwrite is disabled, only predicting the {len(cases)} scans without existing prediction.')
        if len(cases) == 0:
            return

        data_iterator = preprocessing_iterator_fromfiles(cases, output_files, self.plans_manager, self.dataset_json,
                                                         self.configuration_manager, self.is_longitudinal,
                                                         num_processes_preprocessing,
                                                         self.device.type == 'cuda', self.verbose_preprocessing)
        return self.predict_from_data_iterator(data_iterator, save_probabilities, num_processes_segmentation_export)
