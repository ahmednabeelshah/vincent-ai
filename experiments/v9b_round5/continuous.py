"""Bounded, restartable native sessions. Only validated generations are committed."""
from contextlib import ExitStack
from dataclasses import dataclass, asdict
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time

import torch

from experiments.v9b_engine.checkpoint import Journal, identity, sha, sync
from experiments.v9b_engine.resources import require, MIB, memory
from experiments.v9b_engine.train import Policy
from experiments.v9b_engine.workload import tensors, digest
from .curriculum import Stage, stage_at
from .diagnostics import evaluate, paired
from .hardware import session, admit
from .learning import ARMS, update


@dataclass(frozen=True)
class Run:
    stages: tuple
    arm: str
    interval: int
    seed: int = 261220
    counts: tuple = (1, 1)
    budget: int = 64
    adaptive: bool = True
    max_ce_rise: float = .1
    workstation: bool = False

    def __post_init__(self):
        require(self.stages and all(isinstance(s, Stage) for s in self.stages)
                and self.total < 10**12 and self.arm in ARMS
                and tuple(sorted(self.stages, key=lambda s:s.difficulty)) == self.stages
                and type(self.interval) is int and 1 <= self.interval <= self.total
                and len(self.counts) == 2 and all(type(n) is int and 1 <= n <= 256 for n in self.counts)
                and 1 <= self.budget <= 128 and 0 <= self.max_ce_rise <= 1, 'training contract')

    @property
    def total(self):
        return sum(s.steps for s in self.stages)


def private_dir(path):
    path = Path(path).absolute()
    repo = Path(__file__).resolve().parents[2]
    require(not path.is_symlink() and not path.resolve().is_relative_to(repo), 'private run outside checkout')
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    require(path.is_dir() and not path.stat().st_mode & 0o077 and path.stat().st_uid == os.getuid(),
            'owner-only output required')
    return path


def write_json(path, data):
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as handle:
        json.dump(data, handle, sort_keys=True, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(handle.name, path)
    sync(path.parent)


def telemetry(root, event):
    path = root/'events.jsonl'
    if path.exists() and path.stat().st_size >= 8*MIB:
        os.replace(path, root/'previous.jsonl')
    fd = os.open(path, os.O_APPEND|os.O_CREAT|os.O_WRONLY|os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'a') as out:
        print(json.dumps(event, sort_keys=True, allow_nan=False), file=out)


def inspect(m, tok, data, cfg, check, decoder):
    scores = {}
    for name in ('dev', 'retention'):
        rows = getattr(data, name)
        options = {} if decoder is None else {'decode':decoder}
        scores[name] = evaluate(m, tok, rows, cfg.budget, check, **options)
        if not math.isfinite(scores[name]['token_ce']):
            raise FloatingPointError('invalid evaluation')
    return scores


def regress(previous, latest, tolerance):
    for group in ('retention', 'dev'):
        a, b = previous[group], latest[group]
        if paired(a, b)['losses'] or b['token_ce'] > a['token_ce'] + tolerance:
            return group
    return None


class Regression(Exception):
    pass


def source_digest():
    pkg = Path(__file__).parent
    files = list(pkg.glob('*.py'))
    root = pkg.parents[1]
    files.extend(root/'vincent/neural_fusion'/f for f in (
        'paired_checkpoint_eval.py', 'vincent_native/pilot_acceptance.py',
        'vincent_native/tokenizer.py', 'vincent_native/training_and_datasets.py'))
    return digest({str(p.relative_to(root)):sha(p) for p in files})


@torch.no_grad()
def baseline_file(tr, stream, restore=False):
    """Transient, unlinked rollback for step zero. No replica of the frozen banks."""
    stream.seek(0)
    for p in tr.params.values():
        raw = memoryview(p.detach().numpy()).cast('B')
        n = stream.readinto(raw) if restore else stream.write(raw)
        require(n == len(raw), 'short initial snapshot')
    stream.flush()


def drive(m, tok, data, cfg, root, *, policy=Policy('native',(0,1,2),'paged',micro=1),
          seconds=240, until=None, decoder=None, decoding='reference', admission='fixture'):
    """Start with a disposable, independently verified parent on every invocation.

    Changing until/seconds only pauses the trajectory. An unvalidated suffix is
    discarded, including interruption during evaluation. Never publish it.
    """
    root = private_dir(root)
    until = cfg.total if until is None else until
    require(0 < seconds <= 604800 and 0 < until <= cfg.total
            and ((decoder is None) == (decoding == 'reference')), 'execution limits or decoder')
    started = time.monotonic()
    width = max(len(row.ids) for pool in (data.current,data.replay,data.dev,data.retention) for row in pool)
    require(width <= m.max_seq_len and all(r.prompt+cfg.budget <= m.max_seq_len
            for r in data.dev+data.retention), 'untruncated context required')
    require(all(data.groups['current', s.difficulty] for s in cfg.stages), 'empty declared stage')
    frozen = tensors(m.named_buffers())
    parent = tensors(m.named_parameters())
    data_hash = digest([data.fingerprint(), asdict(cfg), source_digest(), decoding, admission])
    torch.manual_seed(cfg.seed)
    rng = torch.random.get_rng_state()
    stats = {}
    boundaries, n = set(), 0
    for stage in cfg.stages:
        n += stage.steps
        boundaries.add(n)

    def check():
        if time.monotonic() - started >= seconds:
            raise TimeoutError
        if memory()['virtual'] + 48*MIB > limit or shutil.disk_usage(root).free < 64*MIB:
            raise MemoryError('headroom floor')

    def trainer():
        return session(m, policy, root, cfg.workstation)

    with ExitStack() as state:
        runtime = state.enter_context(ExitStack())
        tr = runtime.enter_context(trainer())
        limit = tr.check()
        stats['admission'] = admit(tr, width, root)
        binding = identity(tr, data_hash, cfg.seed, tok.sha256())
        journal = state.enter_context(Journal(root/'journal', binding))
        require(not (root/'STOP.json').exists(), 'previous rollback, inspect STOP.json')
        metadata = journal.restore(tr)
        resume = tr.completed
        previous = metadata['scores'] if metadata else None
        stream = None
        if not resume:
            stream = state.enter_context(tempfile.TemporaryFile(dir=root))
            baseline_file(tr, stream)
        attempted = resume
        require(resume <= until, 'cannot rewind')
        stats.update(identity=binding, resumed=resume, skipped_corrupt=journal.fallbacks,
                     source=source_digest(), kind=admission, arm=cfg.arm, status='paused')
        try:
            check()
            if not previous:
                previous = inspect(m, tok, data, cfg, check, decoder)
                telemetry(root, dict(event='baseline', scores=previous))
            while tr.completed < until:
                check()
                stage, level, rate = stage_at(cfg.stages, tr.completed)
                risks = ({'current':previous['dev']['weak'], 'replay':previous['retention']['weak']}
                         if cfg.adaptive else {})
                current, replay = data.sample(cfg.seed, tr.completed, level, cfg.counts, risks)
                t = time.monotonic()
                attempted = tr.completed + 1
                detail = update(tr, current, replay, ARMS[cfg.arm], rate)
                telemetry(root, dict(event='step', stage=stage, seconds=time.monotonic()-t,
                                     sample=digest([r.key for r in current+replay]),
                                     rss=memory()['rss'], **detail))
                if tr.completed % cfg.interval and tr.completed not in boundaries:
                    continue
                check()
                require(tensors(m.named_buffers()) == frozen, 'immutable buffer drift')
                if not all(torch.isfinite(p).all() for p in tr.params.values()):
                    raise FloatingPointError('invalid parameter')
                latest = inspect(m, tok, data, cfg, check, decoder)
                reason = regress(previous, latest, cfg.max_ce_rise)
                stats['last_pairs'] = {k:paired(previous[k],latest[k]) for k in latest}
                telemetry(root, dict(event='evaluation', step=tr.completed, scores=latest,
                                     paired=stats['last_pairs'], regression=reason))
                if reason:
                    raise Regression(reason)
                check()
                journal.save(tr, {'scores':latest, 'stage':stage})
                previous = latest
                if stream is not None:
                    stream.close()
                    stream = None
                write_json(root/'progress.json', dict(identity=binding, step=tr.completed,
                           scores=latest, weights=tensors(tr.params.items()), memory=memory()))
            stats['status'] = 'completed' if tr.completed == cfg.total else 'paused'
        except (Regression, FloatingPointError, MemoryError, TimeoutError, ValueError, RuntimeError) as exc:
            if isinstance(exc, TimeoutError):
                stats['status'] = 'time_limit'
            else:
                stats.update(status='rolled_back', reason=str(exc) if isinstance(exc, Regression)
                             else type(exc).__name__)
                write_json(root/'STOP.json', dict(identity=binding, attempted=attempted, **{
                           'reason':stats['reason'], 'last_valid':journal.latest}))
        finally:
            # Reopen from disk after an interrupted, rejected or partial step.
            if tr.bad or tr.completed != journal.latest or stats['status'] == 'rolled_back':
                runtime.close()
                if journal.latest:
                    tr = state.enter_context(trainer())
                    previous = journal.restore(tr)['scores']
                else:
                    baseline_file(tr, stream, restore=True)
                    torch.random.set_rng_state(rng)
                    require(tensors(m.named_parameters()) == parent, 'parent rollback mismatch')
            require(tensors(m.named_buffers()) == frozen, 'discard worker: frozen state drift')
        stats.update(completed=journal.latest, attempted=attempted, seconds=time.monotonic()-started,
                     memory=memory(), weights=tensors(m.named_parameters()), frozen=frozen,
                     scores=previous, promoted=False)
        write_json(root/'receipt.json', stats)
        return stats
