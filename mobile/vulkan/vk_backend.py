"""Experimental Vulkan matrix backend. Only FP32 rank-2 inputs are accepted."""
import ctypes as C
from pathlib import Path
import threading

F32 = C.c_float
PTR = C.POINTER(F32)
U32 = C.c_uint32

class Vulkan:
    def __init__(self, build, *, allow_software=False):
        build = Path(build).resolve()
        self.lib = C.CDLL(str(build / "libvincent_vk.so"))
        l = self.lib
        l.vincent_vk_error.restype = C.c_char_p
        l.vincent_vk_open.argtypes = [C.c_char_p, C.c_int]
        l.vincent_vk_open.restype = C.c_void_p
        l.vincent_vk_device.argtypes = [C.c_void_p]
        l.vincent_vk_device.restype = C.c_char_p
        l.vincent_vk_device_type.argtypes = [C.c_void_p]
        l.vincent_vk_device_type.restype = C.c_int
        l.vincent_vk_close.argtypes = [C.c_void_p]
        l.vincent_vk_close.restype = None
        l.vincent_vk_gemm.argtypes = [C.c_void_p, PTR, PTR, PTR] + [U32]*5
        l.vincent_vk_gemm.restype = C.c_int
        for name in ('cache_hits','cache_misses','cached_bytes'):
            fun = getattr(l, 'vincent_vk_'+name)
            fun.argtypes = [C.c_void_p]
            fun.restype = C.c_uint64
        self.lock = threading.RLock()
        self.handle = l.vincent_vk_open(str(build / "matmul.spv").encode(), int(allow_software))
        if not self.handle:
            raise RuntimeError(self.error())
        self.device = l.vincent_vk_device(self.handle).decode()
        self.device_type = l.vincent_vk_device_type(self.handle)
        self.dispatches = 0

    def cache_stats(self):
        with self.lock:
            if not self.handle:
                raise RuntimeError('Vulkan context closed')
            return {name: getattr(self.lib,'vincent_vk_'+name)(self.handle)
                    for name in ('cache_hits','cache_misses','cached_bytes')}

    def error(self):
        return self.lib.vincent_vk_error().decode(errors="replace")

    def close(self):
        with self.lock:
            if self.handle:
                self.lib.vincent_vk_close(self.handle)
                self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def gemm(self, a, b, m, n, k, ta=False, tb=False):
        if any(type(d) is not int or not 1 <= d <= 4096 for d in (m,n,k)):
            raise ValueError("Invalid shape")
        if type(ta) is not bool or type(tb) is not bool:
            raise ValueError("Invalid transpose")
        if 4*(m*k+k*n+m*n)>64*1024**2:
            raise ValueError("Resource cap exceeded")
        if len(a)!=m*k or len(b)!=k*n:
            raise ValueError("Input length mismatch")
        x = (F32 * len(a))(*a)
        y = (F32 * len(b))(*b)
        out = (F32 * (m*n))()
        self._dispatch(x,y,out,m,n,k,ta,tb)
        return list(out)

    def _dispatch(self,a,b,out,m,n,k,ta,tb):
        with self.lock:
            if not self.handle:
                raise RuntimeError("Vulkan context closed")
            if self.lib.vincent_vk_gemm(self.handle,a,b,out,m,n,k,int(ta),int(tb)):
                raise RuntimeError(self.error())
            self.dispatches += 1

def torch_matmul(backend, a, b):
    """Explicit PyTorch CPU-tensor bridge with Vulkan forward and first-order backward.
    CPU tensor storage and other operations stay on CPU. No implicit device fallback.
    """
    import torch
    from torch.autograd.function import once_differentiable
    def raw(x,y,ta=False,tb=False):
        if any(t.device.type!="cpu" or t.dtype!=torch.float32 or t.ndim!=2 for t in (x,y)):
            raise ValueError("Only rank-2 CPU FP32 storage is supported")
        if ta: x=x.t()
        if tb: y=y.t()
        m,k=x.shape
        kb,n=y.shape
        if k!=kb or not all(d>0 for d in (m,n,k)):
            raise ValueError("Invalid GEMM")
        # Keep the existing shader/resource cap. Split oversized matrices exactly
        # into FP32 partial products; only their accumulation is host-side.
        def dispatch(a,b):
            mm,kk=a.shape
            nn=b.shape[1]
            at=not a.is_contiguous() and a.t().is_contiguous()
            bt=not b.is_contiguous() and b.t().is_contiguous()
            aa=a.t().contiguous() if at else a.contiguous()
            bb=b.t().contiguous() if bt else b.contiguous()
            out=torch.empty((mm,nn),dtype=torch.float32,device="cpu")
            backend._dispatch(C.cast(aa.data_ptr(),PTR),C.cast(bb.data_ptr(),PTR),
                              C.cast(out.data_ptr(),PTR),mm,nn,kk,at,bt)
            return out
        if max(m,n,k)<=4096 and 4*(m*k+k*n+m*n)<=64*1024**2:
            return dispatch(x,y)
        if max(m,n,k)>65536 or 4*m*n>128*1024**2:
            raise ValueError("Host output resource cap exceeded")
        out=torch.empty((m,n),dtype=torch.float32,device="cpu")
        block=1024
        for i in range(0,m,block):
            for j in range(0,n,block):
                acc=None
                for t in range(0,k,block):
                    part=dispatch(x[i:i+block,t:t+block],y[t:t+block,j:j+block])
                    if acc is None: acc=part
                    else: acc.add_(part)
                out[i:i+block,j:j+block].copy_(acc)
        return out
    class Matmul(torch.autograd.Function):
        @staticmethod
        def forward(ctx,x,y):
            ctx.save_for_backward(x,y)
            return raw(x,y)
        @staticmethod
        @once_differentiable
        def backward(ctx,g):
            x,y=ctx.saved_tensors
            return (raw(g,y,tb=True) if ctx.needs_input_grad[0] else None,
                    raw(x,g,ta=True) if ctx.needs_input_grad[1] else None)
    return Matmul.apply(a,b)
