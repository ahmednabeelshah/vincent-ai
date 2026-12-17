"""Optional local build in an admitted CPU job. No binary downloads."""
import ctypes as c
from contextlib import contextmanager
from pathlib import Path
import subprocess
import tempfile
import time
import torch


@contextmanager
def compiled(*, scratch_elements=0):
    """Optional scratch aliases the next result. Only for immediate synchronous consumption."""
    if type(scratch_elements) is not int or not 0<=scratch_elements<=64*1024**2:
        raise ValueError("scratch limit")
    with tempfile.TemporaryDirectory() as tmp:
        start = time.perf_counter()
        path = str(Path(tmp)/'kernel.so')
        subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared','-fno-fast-math',
                        '-ffp-contract=off',str(Path(__file__).with_name('dequant.cpp')),
                        '-o',path], check=True, timeout=45)
        lib = c.CDLL(path)
        lib.decode.argtypes = [c.c_void_p]*3 + [c.c_size_t]*2 + [c.c_int]
        lib.decode.restype = None
        lib.lanes.argtypes = []
        lib.lanes.restype = c.c_int
        width = lib.lanes()
        scratch = torch.empty(scratch_elements,dtype=torch.float32,device="cpu") if scratch_elements else None

        def run(q, s, lanes=width):
            if not (q.dtype == torch.int8 and s.dtype == torch.float32 and q.ndim == 2
                    and s.shape == (q.shape[0],) and q.device.type == s.device.type == 'cpu'
                    and q.is_contiguous() and s.is_contiguous() and not s.requires_grad
                    and not q.is_neg() and not s.is_neg() and q.numel()):
                raise ValueError('frozen contiguous nonempty CPU weights required')
            if scratch is not None:
                if q.numel()>scratch_elements or torch.is_grad_enabled():
                    raise ValueError("unsafe scratch access")
                out = scratch[:q.numel()].view_as(q)
            else:
                out = torch.empty(q.shape, dtype=torch.float32, device="cpu")
            lib.decode(q.data_ptr(), s.data_ptr(), out.data_ptr(), *q.shape, lanes)
            return out
        yield run, width, time.perf_counter()-start
