"""One verified in-process source, independent tensors per disposable trial."""
from copy import deepcopy
from itertools import chain
from experiments.v9b_engine.resources import require
from experiments.v9b_engine.workload import digest,tensors


def identity(m,tok):
    # All named buffers include nonpersistent RoPE tables absent from state_dict.
    return digest(['vincent-runtime-v2',tensors(m.named_parameters()),
                   tensors(m.named_buffers()),tok.sha256(),m.config])


def addresses(m):
    return {x.untyped_storage().data_ptr() for x in chain(m.parameters(),m.buffers()) if x.numel()}


class Parent:
    def __init__(self,m,tok):
        self.model,self.tok = m,tok
        self.pin = identity(m,tok)
        self.addresses = addresses(m)

    def verify(self):
        require(self.pin==identity(self.model,self.tok),'parent changed')

    def copy(self):
        m,tok = deepcopy(self.model),deepcopy(self.tok)
        require(self.addresses.isdisjoint(addresses(m)),'shared parent storage')
        require(self.pin==identity(m,tok),'copy drift')
        return m,tok
