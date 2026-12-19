"""Bridge a fixed, pre-registered Unified mode schedule into native Journal.

The native DurableJournal subclass consumes the same trainer contract, but
private publication is not authorized by this module and must be separately
admitted. No legacy checkpoint is modified. A different curriculum, topology,
scope, code, seed or schedule requires a new journal identity.
"""
from types import SimpleNamespace
import re
import torch
from experiments.v9b_engine.workload import digest, tensors
from experiments.vincent_b.stream import check


class JournalTrainer:
    def __init__(self, engine, schedule):
        engine.ready()
        check(not engine.steps and not engine.opt.count, "fresh candidate required")
        self.engine = engine
        self.params, self.opt = engine.opt.params, engine.opt
        self.m = engine.model
        self.schedule = tuple((mode, tuple(selected)) for mode, selected in schedule)
        check(0 < len(self.schedule) <= 64, "bounded fixed schedule")
        groups = []
        for mode, selected in self.schedule:
            engine.switch(mode, selected)
            groups.append(tuple(engine.active))
        self.groups = tuple(groups)
        self.policy = SimpleNamespace(schedule="cyclic")
        self._bad = False
        self._select(0)

    def _select(self, index):
        mode, selected = self.schedule[index % len(self.schedule)]
        self.engine.switch(mode, selected)
        check(tuple(self.engine.active) == self.groups[index % len(self.groups)], "scope drift")

    @property
    def completed(self):
        return self.engine.steps

    @completed.setter
    def completed(self, count):
        self.engine.steps = count
        self._select(count)

    @property
    def ready(self):
        self.engine.ready()
        return not self._bad

    @property
    def bad(self):
        return self._bad or self.engine.busy or self.opt.failed

    @bad.setter
    def bad(self, value):
        self._bad = bool(value)

    def binding(self, *, parent, curriculum, source, seed):
        check(not self.completed and not self.opt.count and self.ready, "fresh binding")
        check(all(re.fullmatch("[a-f0-9]{64}", s) for s in (parent, curriculum))
              and re.fullmatch("[a-f0-9]{40}", source) and type(seed) is int, "identity")
        return digest(dict(schema="unified-native-latent-journal-v1", parent=parent,
            curriculum=curriculum, source=source, seed=seed,
            config=self.m.config, peer_ids=list(self.m.peer_ids), fast=sorted(self.engine.fast),
            groups=self.groups, schedule=self.schedule, lr=self.opt.lr,
            initial=tensors(self.m.state_dict().items()), torch=str(torch.__version__),
            threads=torch.get_num_threads(), cpu=torch.backends.cpu.get_cpu_capability()))

    def update(self, objective, **kwargs):
        check(not self.bad, "discard failed trainer")
        self._select(self.completed)
        try:
            result = self.engine.update(objective, **kwargs)
        except BaseException:
            self.bad = True
            raise
        # The native journal verifies clocks against this fixed cyclic schedule.
        return result

    def save(self, journal, metadata, **kwargs):
        check(self.ready and not self.bad, "cannot save failed candidate")
        return journal.save(self, metadata, **kwargs)

    def restore(self, journal):
        check(not self.completed and not self.opt.count, "restore requires fresh trainer")
        result = journal.restore(self)
        self._select(self.completed)
        return result
