"""One verified in-process source, independent tensors per disposable trial."""
from copy import deepcopy
from experiments.v9b_engine.resources import require
from experiments.v9b_engine.workload import digest,tensors


def identity(m,tok):
    return digest([tensors(m.state_dict().items()),tok.sha256(),m.config])


class Parent:
    def __init__(self,m,tok):
        self.model,self.tok = m,tok
        self.pin = identity(m,tok)
        self.addresses = {x.untyped_storage().data_ptr() for x in m.state_dict().values() if x.numel()}

    def verify(self):
        require(self.pin==identity(self.model,self.tok),'parent changed')

    def copy(self):
        m,tok = deepcopy(self.model),deepcopy(self.tok)
        require(not any(x.numel() and x.untyped_storage().data_ptr() in self.addresses
                        for x in m.state_dict().values()),'shared parent storage')
        require(self.pin==identity(m,tok),'copy drift')
        return m,tok
