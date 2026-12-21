"""Disposable Unified CPU graph. No source download or private publication.

A step can partially mutate scratch before an integrity error. Such an engine
is permanently invalid. Roll back by restoring a separate clean instance.
"""
from contextlib import contextmanager
import hashlib
import math
from time import perf_counter

import torch
from torch import nn

from experiments.v9b_engine.optimizer import Adam
from experiments.v9b_engine.workload import tensors, digest as config_digest
from experiments.vincent_b.block_adam import read_chunk, write_chunk
from experiments.vincent_b.convert import promote_disposable
from experiments.vincent_b.stream import GradientSpool, check, digest, view
from .mode_contract import Tensor, scope
from .growth_architecture import architecture, spec, estimate
from .native_growth_modules import attach
from vincent.neural_fusion.vincent_native.global_width import expand_global_hidden, architecture_descriptor


class Active:
    def __init__(self, params):
        self.params = params

    def named_parameters(self, **kwargs):
        return self.params.items()


class Resident:
    """Explicitly bounded whole-gradient alternative. Never mixes with a spool."""
    def __init__(self, active, limit):
        self.params = active
        self.size = sum(p.nbytes for p in active.values())
        check(0 < self.size <= limit, "resident budget")
        self.hashes, self.norms, self.nonzero = {}, {}, {}
        self.data = {}
        self.writing = False

    @contextmanager
    def capture(self):
        check(not self.data and not self.writing, "single capture")
        self.writing = True
        yield
        for n, p in self.params.items():
            g = p.grad
            check(g is not None and g.shape == p.shape and torch.isfinite(g).all(), "gradient")
            self.data[n] = g
            self.hashes[n] = digest(g)
            self.norms[n] = torch.linalg.vector_norm(g, 2)
            self.nonzero[n] = bool(torch.count_nonzero(g))
            p.grad = None
        self.writing = False

    clip = GradientSpool.clip

    def close(self):
        self.data.clear()


def valid_range(x, nonnegative=False):
    # One reduction, no tensor-sized finite/absolute/comparison temporaries.
    lo, hi = torch.aminmax(x)
    lo, hi = lo.detach().item(), hi.detach().item()
    return math.isfinite(lo) and math.isfinite(hi) and (not nonnegative or lo >= 0)


class StreamAdam(Adam):
    """Same FP32 operation order. Hash raw and prior moments during reads.

    Two independent SHA256 streams keep m/v byte order invariant across
    chunk sizes. Recovery rechecks persisted bytes, never trusts caches.
    """
    def __init__(self, model, scratch, lr=3e-4, chunk=262144):
        check(type(chunk) is int and 4096 <= chunk <= 2**22 and chunk % 4096 == 0, "chunk")
        super().__init__(model, lr, storage="paged", scratch=scratch)
        self.chunk = chunk
        self.failed = False

    def extend(self, name, p):
        check(name not in self.params and not self.failed, "extension")
        self.params[name] = p
        self.offset[name] = self.max_state
        self.max_state += 2*p.nbytes
        self.file.truncate(self.max_state)

    def step(self, *args, **kwargs):
        raise RuntimeError("requires a complete fresh gradient spool")

    def read(self, name):
        check(not self.failed, "discard failed optimizer")
        p = self.params[name]
        if name not in self.count:
            return torch.zeros_like(p), torch.zeros_like(p)
        result = []
        for j in range(2):
            x = read_chunk(self.file, self.offset[name]+j*p.nbytes, p.numel())
            check(digest(x) == self.hashes[name][j], "moment integrity")
            result.append(x.reshape_as(p))
        return tuple(result)

    def write(self, name, step, m, v):
        check(not self.failed and name not in self.count, "restore into clean state")
        for j, x in enumerate((m, v)):
            write_chunk(self.file, self.offset[name]+j*self.params[name].nbytes, x)
        self.hashes[name] = digest(m), digest(v)
        self.count[name] = step

    @torch.no_grad()
    def apply(self, spool, max_norm=1., *, skip_zero=False):
        check(not self.failed, "discard failed optimizer")
        self.failed = True
        active = {n: p for n, p in self.params.items() if p.requires_grad}
        check(not spool.writing and list(active) == list(spool.params)
              and all(p is spool.params[n] for n, p in active.items())
              and all(p.grad is None for p in self.params.values()), "active identity")
        check(math.isfinite(max_norm) and max_norm > 0, "clip")
        norm, coef = spool.clip(max_norm)
        changed, clipped, skipped = {}, {}, []
        for n, p in active.items():
            if skip_zero and not spool.nonzero[n]:
                # A hard-routed-out adapter contributes no task gradient. Do not
                # apply old momentum or weight decay to its weights or clocks.
                changed[n], clipped[n] = False, spool.hashes[n]
                skipped.append(n)
                continue
            before = digest(p)
            raw, post, om, ov, nm, nv = (hashlib.sha256() for _ in range(6))
            clock = self.count.get(n, 0)+1
            for i in range(0, p.numel(), self.chunk):
                k = min(self.chunk, p.numel()-i)
                off = self.offset[n]+4*i
                if isinstance(spool, Resident):
                    g = spool.data[n].view(-1)[i:i+k]
                else:
                    g = read_chunk(spool.file, spool.offset[n]+4*i, k)
                raw.update(view(g))
                g.mul_(coef)
                post.update(view(g))
                if clock > 1:
                    m = read_chunk(self.file, off, k)
                    v = read_chunk(self.file, off+p.nbytes, k)
                    om.update(view(m))
                    ov.update(view(v))
                else:
                    m, v = torch.zeros_like(g), torch.zeros_like(g)
                w = p.view(-1)[i:i+k]
                w.mul_(1-self.lr*.01)
                m.lerp_(g, 1-.9)
                v.mul_(.999).addcmul_(g, g, value=1-.999)
                denom = v.sqrt().div_((1-.999**clock)**.5).add_(1e-8)
                w.addcdiv_(m, denom, value=-(self.lr/(1-.9**clock)))
                check(valid_range(w) and valid_range(m) and valid_range(v, True), "invalid update")
                nm.update(view(m))
                nv.update(view(v))
                write_chunk(self.file, off, m)
                write_chunk(self.file, off+p.nbytes, v)
            check(raw.hexdigest() == spool.hashes[n], "gradient integrity")
            if clock > 1:
                check((om.hexdigest(), ov.hexdigest()) == self.hashes[n], "moment integrity")
            self.hashes[n] = nm.hexdigest(), nv.hexdigest()
            self.count[n] = clock
            clipped[n], changed[n] = post.hexdigest(), before != digest(p)
        self.failed = False
        return dict(norm=float(norm), coef=float(coef), changed=changed, clipped=clipped, skipped_zero_gradient=skipped)


class Residual(nn.Module):
    def __init__(self, width, rank):
        super().__init__()
        self.width = int(width)
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return x + self.up(torch.nn.functional.silu(self.down(x)))

    @torch.no_grad()
    def extend_hidden_segment(self, size, generator):
        from vincent.neural_fusion.vincent_native.global_width import _linear
        _linear(self, "down").append_input_segment(size)
        up = _linear(self, "up")
        up.append_output_segment(size, generator)
        for oi in range(1, len(up.output_segments)):
            up.extra_weights[f"o{oi}_i0"].zero_()
            for ii in range(1, len(up.input_segments)):
                up.extra_weights[f"o{oi}_i{ii}"].zero_()
        self.width += size


class Unified:
    """Pass only a fresh disposable native model. No quantization after promotion."""
    def __init__(self, model, scratch, **options):
        self.model, self.scratch = model, scratch
        self.parent_graph = config_digest(model.config)
        self.fast = frozenset(dict(model.named_parameters()))
        check(self.fast and any(n.endswith("_q") for n, _ in model.named_buffers()), "native parent")
        self.conversion = promote_disposable(model)
        self.semantic_parameter_coefficients = self.conversion["existing"]
        self.semantic_persistent_coefficients = self.conversion["added"]
        self.buffers = tensors(model.named_buffers())
        self.opt = StreamAdam(model, scratch, **options)
        self.steps, self.ranks = 0, []
        self.growth_specs, self._growth_handles = [], []
        self.busy = False
        self.switch("fast")

    def ready(self):
        check(not self.busy and not self.opt.failed and not self.opt.file.closed, "invalid state")
        ps = list(self.model.named_parameters(remove_duplicate=False))
        check(len(ps) == len(self.opt.params) and all(
            self.opt.params.get(n) is p and p.grad is None for n, p in ps), "graph identity")
        check(self.buffers == tensors(self.model.named_buffers()), "buffer drift")

    def switch(self, mode, selected=()):
        self.ready()
        inv = [Tensor(n, p.numel(), n in self.fast) for n, p in self.opt.params.items()]
        names = set(scope(inv, mode, selected))
        self.active = {n: p for n, p in self.opt.params.items() if n in names}
        for n, p in self.opt.params.items():
            p.requires_grad_(n in names)
        self.mode = mode

    def configure_adapter_weights(self, mode, *, max_parameters, max_snapshot_bytes):
        """Admit an exact disposable adapter-only scope; no external inference."""
        from vincent.neural_fusion.expanded_fusion import PeerBlockBank
        self.ready()
        check(not self.steps and not self.ranks and not self.growth_specs and not self.opt.count,
              "fresh adapter parent")
        check(mode in ("static", "contextual"), "adapter mode")
        banks = [(name, peer) for name, peer in self.model.named_modules()
                 if isinstance(peer, PeerBlockBank)]
        width = self.model.d_model
        count = sum(len(peer.blocks)*width for _, peer in banks)
        check(type(max_parameters) is int and 0 < count <= max_parameters and
              type(max_snapshot_bytes) is int and 12*count <= max_snapshot_bytes,
              "adapter parameter/snapshot budget")
        check(all(peer.gains.dtype == torch.float32 and
                  not hasattr(peer, "weight_controller") for _, peer in banks),
              "adapter controller parent inventory")
        self.busy = True
        active = []
        for name, peer in banks:
            peer.attach_weight_controller(width, mode)
            key = name + ".weight_controller"
            self.opt.extend(key, peer.weight_controller)
            active.append(key)
        self.growth_specs.append(dict(kind="adapter_weights", mode=mode, width=width,
                                      parameters=count, banks=len(banks)))
        self.semantic_parameter_coefficients += count
        self.busy = False
        self.switch("adaptive", active)
        return active

    def adapter_objective(self, x, y):
        """Account for legitimate unselected hard routes as zero gradients."""
        check(self.mode == "adaptive" and self.growth_specs and
              self.growth_specs[-1].get("kind") == "adapter_weights" and
              all(n.endswith(".weight_controller") for n in self.active),
              "adapter-only objective")
        loss = self.model(x, labels=y)["loss"]
        # A skipped bank does not execute. Explicit zero connectivity lets the
        # optimizer distinguish this from missing tensor coverage. Report
        # nonzero gradient tensors separately; never infer a contribution.
        return loss + sum(p.sum()*0.0 for p in self.active.values())

    def expand(self, rank):
        self.ready()
        check(type(rank) is int and 0 < rank <= self.model.d_model, "residual rank")
        self.busy = True
        branch = Residual(self.model.d_model, rank)
        name = "unified_residual_" + str(len(self.ranks))
        self.model.add_module(name, branch)
        # Native reference forward only. No stale accelerated or cached readout.
        self.model.lm_head.register_forward_pre_hook(lambda mod, args: (branch(args[0]),))
        for k, p in branch.named_parameters():
            self.opt.extend(name+"."+k, p)
        self.semantic_parameter_coefficients += sum(p.numel() for p in branch.parameters())
        self.ranks.append(rank)
        self.busy = False
        self.switch(self.mode, self.active)

    def expand_architecture(self, growth, arch, *, max_snapshot_bytes, probe_ids=None, seed=261220):
        """Add a signed-plan architecture operator to a disposable native graph."""
        self.ready()
        a=architecture(arch); g=spec(growth,a)
        check(self.semantic_parameter_coefficients==a["parameter_coefficients"] and
              self.semantic_persistent_coefficients==a["persistent_coefficients"],"growth parent coefficients")
        check(type(max_snapshot_bytes) is int and estimate(g,a)["snapshot_tensor_bytes"]<=max_snapshot_bytes,
              "growth snapshot budget")
        if g["kind"] == "global_width":
            check(probe_ids is not None,"global width requires parity probe")
            return self.expand_global_width(g["size"],a,probe_ids=probe_ids,seed=seed,
                                            max_snapshot_bytes=max_snapshot_bytes)
        self.busy=True
        name,branch,handle=attach(self.model,g,a,len(self.growth_specs))
        self._growth_handles.append(handle)
        names=[]
        for k,p in branch.named_parameters():
            full=name+"."+k; self.opt.extend(full,p); names.append(full)
        self.growth_specs.append(dict(name=name,spec=g,architecture=a))
        self.semantic_parameter_coefficients += sum(self.opt.params[n].numel() for n in names)
        self.busy=False
        self.switch(self.mode,self.active)
        return names

    def growth_architecture(self, *, max_added_parameters):
        """Return a dynamic graph descriptor with stable checkpoint-semantic counts."""
        return architecture_descriptor(
            self.model, max_added_parameters=max_added_parameters,
            parent_parameter_coefficients=self.semantic_parameter_coefficients,
            parent_persistent_coefficients=self.semantic_persistent_coefficients,
        )

    def expand_global_width(self, additional_heads, arch, *, probe_ids, seed, max_snapshot_bytes):
        """Append heads and migrate existing paged Adam moments and clocks."""
        self.ready(); a=architecture(arch)
        check(a.get("head_dim")==self.model.d_model//self.model.num_heads and
              a["parameter_coefficients"]==self.semantic_parameter_coefficients and
              a["persistent_coefficients"]==self.semantic_persistent_coefficients,
              "global width parent inventory")
        estimate_row=estimate(dict(kind="global_width",layer=-1,size=additional_heads),a)
        check(estimate_row["snapshot_tensor_bytes"]<=max_snapshot_bytes,"global width snapshot budget")
        old_opt=self.opt; old_names=set(old_opt.params); old_clocks=dict(old_opt.count)
        self.busy=True
        try:
            receipt=expand_global_hidden(self.model,additional_heads,seed=seed,probe_ids=probe_ids)
            new_opt=StreamAdam(self.model,self.scratch,lr=old_opt.lr,chunk=old_opt.chunk)
            for name,param in old_opt.params.items():
                if name not in new_opt.params or new_opt.params[name] is not param:
                    new_opt.close(); raise RuntimeError("GLOBAL_WIDTH_OPTIMIZER_PARENT_IDENTITY")
                if name in old_clocks:
                    m,v=old_opt.read(name); new_opt.write(name,old_clocks[name],m,v); del m,v
            new_names=[name for name in new_opt.params if name not in old_names]
            if sum(new_opt.params[n].numel() for n in new_names)!=receipt["additional_trainable_parameters"]:
                new_opt.close(); raise RuntimeError("GLOBAL_WIDTH_OPTIMIZER_PARAMETER_INVENTORY")
            self.opt=new_opt; old_opt.close()
            self.buffers=tensors(self.model.named_buffers())
            self.semantic_parameter_coefficients += receipt["additional_trainable_parameters"]
            label=f"global_width_{self.model.num_heads}_{len(self.growth_specs)}"
            self.growth_specs.append(dict(name=label,spec=dict(kind="global_width",layer=-1,size=additional_heads),
                                          architecture=a,receipt=receipt))
            self.busy=False; self.switch("adaptive",new_names)
            return new_names
        except BaseException:
            self.busy=True
            raise

    def update(self, objective, *, gradient_ram_bytes=0):
        self.ready()
        self.busy = True
        self.model.train()
        start = perf_counter()
        check(type(gradient_ram_bytes) is int and 0 <= gradient_ram_bytes <= 512*1024**2,
              "explicit gradient headroom required")
        size = sum(p.nbytes for p in self.active.values())
        spool = (Resident(self.active, gradient_ram_bytes) if size <= gradient_ram_bytes
                 else GradientSpool(Active(self.active), self.scratch))
        try:
            with spool.capture():
                loss = objective(self.model)
                check(loss.ndim == 0 and torch.isfinite(loss), "finite scalar")
                loss.backward()
            split = perf_counter()
            adapter = bool(self.growth_specs and self.growth_specs[-1].get("kind") == "adapter_weights")
            if adapter:
                check(any(spool.nonzero.values()), "adapter task has no nonzero gradient")
            report = self.opt.apply(spool, skip_zero=adapter)
            check(self.buffers == tensors(self.model.named_buffers()), "buffer drift")
            self.steps += 1
            self.busy = False
            return dict(loss=float(loss.detach()), raw=spool.hashes, update=report,
                        storage=type(spool).__name__,
                        nonzero=sum(spool.nonzero.values()), gradient_bytes=spool.size,
                        backward_including_forward_s=split-start, optimizer_s=perf_counter()-split)
        finally:
            spool.close()

    def close(self):
        for handle in self._growth_handles:
            handle.remove()
        self._growth_handles.clear()
        self.opt.close()
