from __future__ import annotations

from os.path import dirname

import longiseg.inference.predict_from_raw_data_longi as _predict_module
import longiseg.run.run_training as _training_module
from longiseg.utilities.find_class_by_name import recursive_find_python_class as _longiseg_find_class

import sbrt_longiseg.training as _sbrt_training


SBRT_TRAINER_FOLDER = dirname(_sbrt_training.__file__)
SBRT_TRAINER_MODULE = "sbrt_longiseg.training"


def find_trainer_class(folder: str, class_name: str, current_module: str):
    if current_module.startswith("longiseg.training.LongiSegTrainer"):
        cls = _longiseg_find_class(SBRT_TRAINER_FOLDER, class_name, SBRT_TRAINER_MODULE)
        if cls is not None:
            return cls
    return _longiseg_find_class(folder, class_name, current_module)


def register() -> None:
    _predict_module.recursive_find_python_class = find_trainer_class
    _training_module.recursive_find_python_class = find_trainer_class


__all__ = ["find_trainer_class", "register"]
