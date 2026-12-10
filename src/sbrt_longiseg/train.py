from __future__ import annotations

import longiseg.run.run_training as _longiseg_run_training

from sbrt_longiseg.trainer_lookup import register


register()

_longiseg_run_ddp = _longiseg_run_training.run_ddp


def run_ddp(*args, **kwargs):
    # Multi-GPU training spawns new processes which import this module (and thereby register the trainers of this
    # package) before running LongiSeg's DDP worker.
    return _longiseg_run_ddp(*args, **kwargs)


_longiseg_run_training.run_ddp = run_ddp
run_training = _longiseg_run_training.run_training


def run_training_entry():
    _longiseg_run_training.run_training_longi_entry()


if __name__ == "__main__":
    run_training_entry()
