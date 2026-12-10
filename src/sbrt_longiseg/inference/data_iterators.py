from __future__ import annotations

import multiprocessing
import queue
import warnings
from multiprocessing import Event, Manager, Queue
from time import sleep
from typing import List, Optional, Union

import numpy as np
import torch

from longiseg.utilities.plans_handling.plans_handler import ConfigurationManager, PlansManager

from sbrt_longiseg.prompts import clicks_to_preprocessed_indices, draw_balls


def _preprocess_case(preprocessor, case: List, plans_manager: PlansManager, configuration_manager: ConfigurationManager,
                     dataset_json: dict, is_longitudinal: bool):
    """case: [current image files, baseline image files] plus either the clicks on the baseline scan (list of physical
    coordinates, prompted model) or the file of the baseline contour (primed model)."""
    no_crop = [[None, None], [None, None], [None, None]]
    data_c, _, properties = preprocessor.run_case(case[0], None, plans_manager, configuration_manager, dataset_json,
                                                  bbox=no_crop)
    if not is_longitudinal:
        return data_c, properties

    prompt = case[2] if len(case) > 2 else None
    if prompt is None:
        data_p, _, _ = preprocessor.run_case(case[1], None, plans_manager, configuration_manager, dataset_json,
                                             bbox=no_crop)
        return np.vstack((data_c, data_p)), properties

    if isinstance(prompt, list):
        # clicks: ball around every click, drawn directly in the preprocessed voxel grid of the baseline scan
        data_p, _, properties_p = preprocessor.run_case(case[1], None, plans_manager, configuration_manager,
                                                        dataset_json, bbox=no_crop)
        centers = clicks_to_preprocessed_indices(prompt, properties_p, plans_manager.transpose_forward,
                                                 data_p.shape[1:])
        inside = np.all((centers >= 0) & (centers < np.array(data_p.shape[1:])), axis=1)
        if not np.all(inside):
            warnings.warn(f"{np.sum(~inside)} of {len(centers)} clicks lie outside the baseline scan {case[1][0]}, "
                          f"only the part of their ball inside the scan is used.")
        prompt = draw_balls(data_p.shape[1:], centers)[None]
        if not prompt.any():
            warnings.warn(f"No click on the baseline scan {case[1][0]}, predicting {case[0][0]} without prompt.")
    else:
        # contour of the baseline scan
        data_p, prompt, _ = preprocessor.run_case(case[1], prompt, plans_manager, configuration_manager, dataset_json,
                                                  bbox=no_crop)
        prompt = (np.array(prompt) > 0).astype(np.uint8)  # binarise, also removes nnU-Net's "outside nonzero" label -1
    return np.vstack((data_c, data_p, prompt.astype(data_c.dtype))), properties


def _preprocess_to_queue(list_of_lists, output_filenames_truncated, plans_manager, dataset_json,
                         configuration_manager, is_longitudinal, target_queue: Queue, done_event: Event,
                         abort_event: Event, verbose: bool = False):
    try:
        preprocessor = configuration_manager.preprocessor_class(verbose=verbose)
        for idx, case in enumerate(list_of_lists):
            data, properties = _preprocess_case(preprocessor, case, plans_manager, configuration_manager,
                                                dataset_json, is_longitudinal)
            data = torch.from_numpy(data).to(dtype=torch.float32, memory_format=torch.contiguous_format)
            item = {'data': data, 'data_properties': properties,
                    'ofile': output_filenames_truncated[idx] if output_filenames_truncated is not None else None}
            success = False
            while not success:
                try:
                    if abort_event.is_set():
                        return
                    target_queue.put(item, timeout=0.01)
                    success = True
                except queue.Full:
                    pass
        done_event.set()
    except Exception as e:
        abort_event.set()
        raise e


def preprocessing_iterator_fromfiles(list_of_lists: List[List],
                                     output_filenames_truncated: Union[None, List[str]],
                                     plans_manager: PlansManager,
                                     dataset_json: dict,
                                     configuration_manager: ConfigurationManager,
                                     is_longitudinal: bool,
                                     num_processes: int,
                                     pin_memory: bool = False,
                                     verbose: bool = False):
    context = multiprocessing.get_context('spawn')
    manager = Manager()
    num_processes = max(1, min(len(list_of_lists), num_processes))
    processes, done_events, target_queues = [], [], []
    abort_event = manager.Event()
    for i in range(num_processes):
        event = manager.Event()
        q = manager.Queue(maxsize=1)
        pr = context.Process(target=_preprocess_to_queue,
                             args=(list_of_lists[i::num_processes],
                                   output_filenames_truncated[i::num_processes]
                                   if output_filenames_truncated is not None else None,
                                   plans_manager, dataset_json, configuration_manager, is_longitudinal,
                                   q, event, abort_event, verbose),
                             daemon=True)
        pr.start()
        target_queues.append(q)
        done_events.append(event)
        processes.append(pr)

    worker_ctr = 0
    while (not done_events[worker_ctr].is_set()) or (not target_queues[worker_ctr].empty()):
        if not target_queues[worker_ctr].empty():
            item = target_queues[worker_ctr].get()
            worker_ctr = (worker_ctr + 1) % num_processes
        else:
            all_ok = all(i.is_alive() or j.is_set() for i, j in zip(processes, done_events)) \
                and not abort_event.is_set()
            if not all_ok:
                raise RuntimeError('Background workers died. Look for the error message further up! If there is '
                                   'none then your RAM was full and the worker was killed by the OS. Use fewer '
                                   'workers or get more RAM in that case!')
            sleep(0.01)
            continue
        if pin_memory:
            [i.pin_memory() for i in item.values() if isinstance(i, torch.Tensor)]
        yield item
    [p.join() for p in processes]
