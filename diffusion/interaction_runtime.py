from __future__ import annotations
import atexit
import datetime
import faulthandler
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist

def configure_control_group(accelerator, timeout_seconds: int) -> None:
    accelerator.interaction_control_group = dist.new_group(backend='gloo', timeout=datetime.timedelta(seconds=timeout_seconds)) if accelerator.num_processes > 1 else None

def wait_for_all_ranks(accelerator) -> None:
    group = getattr(accelerator, 'interaction_control_group', None)
    if group is not None:
        dist.barrier(group=group)
    else:
        accelerator.wait_for_everyone()

def sum_metrics(accelerator, values: torch.Tensor) -> torch.Tensor:
    group = getattr(accelerator, 'interaction_control_group', None)
    if group is not None:
        values = values.cpu()
        dist.all_reduce(values, op=dist.ReduceOp.SUM, group=group)
        return values
    return accelerator.reduce(values.to(accelerator.device), reduction='sum')

def max_metrics(accelerator, values: torch.Tensor) -> torch.Tensor:
    group = getattr(accelerator, 'interaction_control_group', None)
    if group is not None:
        values = values.cpu()
        dist.all_reduce(values, op=dist.ReduceOp.MAX, group=group)
        return values
    gathered = accelerator.gather(values.to(accelerator.device))
    return gathered.reshape(-1, values.numel()).max(dim=0).values

def capture_rng_state() -> dict:
    numpy_state = np.random.get_state()
    return {'python': random.getstate(), 'numpy': (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]), 'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state() if torch.cuda.is_available() else None}

def restore_rng_state(state: dict) -> None:
    random.setstate(state['python'])
    numpy_state = state['numpy']
    np.random.set_state((numpy_state[0], np.asarray(numpy_state[1], dtype=np.uint32), *numpy_state[2:]))
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(state['cuda'].cpu())

def gather_rng_states(accelerator) -> list[dict]:
    state = capture_rng_state()
    group = getattr(accelerator, 'interaction_control_group', None)
    if group is None:
        return [state]
    states = [None] * accelerator.num_processes
    dist.all_gather_object(states, state, group=group)
    return states

class RankDiagnostics:

    def __init__(self, directory: Path, rank: int, stall_seconds: int):
        directory.mkdir(parents=True, exist_ok=True)
        self.progress = (directory / f'rank{rank}_progress.jsonl').open('a', buffering=1)
        self.stacks = (directory / f'rank{rank}_stacks.log').open('a', buffering=1)
        self.rank = rank
        self.stall_seconds = stall_seconds
        self.previous = time.perf_counter()
        self.closed = False
        faulthandler.enable(file=self.stacks, all_threads=True)
        atexit.register(self.close)

    def mark(self, phase: str, *, epoch: int | None=None, step: int | None=None):
        now = time.perf_counter()
        record = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'rank': self.rank, 'phase': phase, 'epoch': epoch, 'step': step, 'previous_phase_seconds': now - self.previous}
        self.progress.write(json.dumps(record) + '\n')
        self.previous = now
        faulthandler.cancel_dump_traceback_later()
        if self.stall_seconds > 0:
            faulthandler.dump_traceback_later(self.stall_seconds, repeat=True, file=self.stacks)

    def close(self):
        if self.closed:
            return
        self.closed = True
        faulthandler.cancel_dump_traceback_later()
        faulthandler.disable()
        self.progress.close()
        self.stacks.close()

def mark(diagnostics, phase: str, **context) -> None:
    if diagnostics is not None:
        diagnostics.mark(phase, **context)
