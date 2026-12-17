"""Opt-in adapter for an independently admitted Round 7 A binding experiment."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from types import FunctionType

from experiments.v9b_engine.resources import require
from experiments.v9b_round5.learning import layers as native_layers
from .stream import streaming


@contextmanager
def balanced_stream(engine):
    """Isolate one objective function and retain the caller's native optimizer.

    Call the yielded function and backward inside this context. No change to
    the imported reference function or its globals. Caller owns the proof.
    """
    from experiments.v9b_round7_binding import binding
    from experiments.v9b_round7_foundation import design
    for module,pin in ((binding,'d19ad55c17e3cbfba0366fc2e3fbabcd479f7b5f4c15868784408202f109a93c'),(design,'4b3773d4e578fe2647617e4a9c10b64eaf40ab003580854719b56ef5ce546c1f')):
        p = Path(module.__file__)
        require(not p.is_symlink() and sha256(p.read_bytes()).hexdigest()==pin,'objective identity')
    original = binding.objective
    require(original.__globals__['layers'] is native_layers and not original.__closure__
            and binding.partition is design.partition,'unrecognized objective')

    def dense(model,x,cuts,reference):
        require(model is engine.model and cuts==(0,1,2) and reference is True,'unexpected layer call')
        return native_layers(model,x,(),False)

    trial = FunctionType(original.__code__,dict(original.__globals__,layers=dense),
                         original.__name__,original.__defaults__)
    active = False
    def call(row,tok,foil):
        engine.check()
        require(active and engine.model.training and foil is not None,'inactive or missing foil')
        return trial(engine.model,row,tok,'balanced',foil)
    with streaming(engine,uncut=True) as slab:
        try:
            active = True
            yield call
            require(len(slab.checked)==len(slab.stamps),'incomplete streaming coverage')
        finally:
            active = False
