"""VRI graph -> native Vincent + canonical Unified/VIF training adapter.

The caller supplies a separately restored disposable native graph. This module
does not fetch checkpoints, start compute, use the ASCII fixture tokenizer, or
publish private state. Validation is initially public-fixture only. Actual
admission requires separately protected provider/custody evidence.
"""
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
from time import process_time
import torch

from experiments.v9b_r3.cpu_inference_bench import inventory
from experiments.vincent_b.inventory import COEFFICIENTS
from experiments.vincent_unified.engine import Unified
from experiments.vincent_unified.native_journal import JournalTrainer
from experiments.vincent_unified.segmented_journal import SegmentedTrainer
from experiments.vincent_unified.trace_objective import trace_loss
from vincent.factory.compiler import ArchitectureCompiler, ComponentSpec
from vincent.factory.contracts import model_state_digest, stable_digest, require, process_memory_stats
from .arch_invention import ArchGraphSpec, ArchitectureInventionEngine, InventedNeuralModule

ACTUAL_COEFFICIENTS=617_426_443


def logical_count(model):
    return (sum(p.numel() for p in model.parameters())
        +sum(b.numel() for n,b in model.named_buffers()
             if n.endswith("_q") or n.rsplit(".",1)[-1] in COEFFICIENTS))


@dataclass(frozen=True)
class NativeBudget:
    scope: str
    max_steps: int
    max_tokens: int
    max_cpu_seconds: float
    ram_bytes: int
    scratch_bytes: int
    admission_digest: str

    def check(self):
        require(self.scope in ("public_fixture","private_actual"),"invalid scope")
        require(0<self.max_steps<=240 and self.max_tokens>0 and self.max_cpu_seconds>0
                and self.ram_bytes>0 and self.scratch_bytes>0,"invalid bounded budget")
        require(len(self.admission_digest)==64,"admission identity")


class NativeInventionTrial:
    """Bounded candidate launcher for the existing native optimizer and Journal.

    No arbitrary parameter ceiling; preregistered resource limits govern growth.
    Training batches must be produced by the native tokenizer and independently
    verified dataset pipeline. Native trace and final-only objectives share the
    reference model; no benchmark/acceptance payload enters this interface.
    """
    def __init__(self, *, model, graph: ArchGraphSpec, parent_state: str, parent_manifest: str,
                 source: str, curriculum: str, seed: int, scratch: Path, budget: NativeBudget,
                 schedule, admission=None, admission_pin=None):
        budget.check()
        start=process_time()
        require(not (budget.scope=="private_actual" and os.environ.get("GITHUB_ACTIONS")=="true"), "private execution forbidden on public runner")
        require(model_state_digest(model)==parent_state,"restored native state not pinned")
        require(len(parent_manifest)==len(curriculum)==64 and len(source)==40,"source/data identity")
        info=inventory(model)
        logical=logical_count(model)
        require((info["peers"],info["blocks"])==(27,56),"native topology mismatch")
        require(graph.d_model==model.d_model,"graph must be invented at native width, no silent resize")
        if budget.scope=="private_actual":
            require(os.environ.get("GITHUB_ACTIONS")!="true","private state on public runner forbidden")
            require(logical==ACTUAL_COEFFICIENTS,"actual parent coefficient inventory mismatch")
            require(isinstance(admission,dict) and stable_digest(admission)==admission_pin==budget.admission_digest,
                    "protected provider admission receipt required")
            require(admission.get("parent_manifest")==parent_manifest and admission.get("source")==source
                    and admission.get("free_cpu_only") is True and admission.get("lease_verified") is True
                    and admission.get("custody_verified") is True and admission.get("data_verified") is True,
                    "private execution not admitted")
        else:
            require(logical!=ACTUAL_COEFFICIENTS,"actual model not fixture")
        # Compile graph before mutating the disposable parent. Require explicit
        # scratch for FP32 moments + worst-case spooled gradients and reserve.
        torch.manual_seed(seed)
        estimate=ArchitectureInventionEngine().estimate_graph_resources(graph)
        added=estimate["parameters"]
        total=logical+added
        require(4*total+64*(1<<20)<=budget.ram_bytes,"insufficient resident weight budget")
        scratch=Path(scratch)
        scratch.mkdir(parents=True,exist_ok=True)
        require(12*total+64*(1<<20)<=min(budget.scratch_bytes,shutil.disk_usage(scratch).free),
                "insufficient optimizer/gradient scratch")
        module=InventedNeuralModule(model.d_model,graph)
        require(sum(p.numel() for p in module.parameters())==added,"candidate allocation differs from estimate")
        compiler=ArchitectureCompiler()
        kind="integrated_graph_"+graph.digest()[:12]
        name="integrated_vri_graph"
        compiler.registry.register_component(kind,lambda d_model:module)
        report=compiler.attach_to_native(model,ComponentSpec(name=name,kind=kind,kwargs={},zero_init_output=True))
        require(report["function_preserved"],"native attach failed")
        engine=None
        try:
            engine=Unified(model,scratch,chunk=4096)
            require(engine.conversion["total"]==total,"converted coefficient count drift")
            names=tuple(n for n in engine.opt.params if n.startswith(name+"."))
            require(bool(names),"missing invented graph in native optimizer")
            # Declarative scope names: graph, graph+head, reference fast/full.
            modes={"graph":("adaptive",names),"graph+head":("adaptive",names+("lm_head.weight",)),
                   "fast":("fast",()),"full":("full",())}
            require(len(schedule)>0 and set(schedule)<=set(modes),"invalid native schedule")
            trainer=JournalTrainer(engine,[modes[m] for m in schedule])
            binding=trainer.binding(parent=parent_manifest,curriculum=curriculum,source=source,seed=seed)
        except BaseException:
            if engine is not None: engine.close()
            raise
        self.engine,self.trainer=engine,trainer
        self.segmented=SegmentedTrainer(trainer)
        self.binding=self.segmented.binding(binding)
        self.budget,self.graph,self.total,self.names=budget,graph,total,names
        self.attach_report=report
        self.cpu_used=process_time()-start
        self.tokens_used=0
        self.curriculum=curriculum

    def update(self, *, input_ids, labels, split, manifest, answer_mask=None, trace_mask=None,
               verified_trace=None, objective="final_only"):
        require(split=="train" and manifest==self.curriculum,"unqualified/native nontrain data")
        require(input_ids.device.type==labels.device.type=="cpu" and input_ids.dtype==labels.dtype==torch.long
                and input_ids.shape==labels.shape and input_ids.ndim==2,"native token contract")
        require(input_ids.numel()>0 and torch.all((input_ids>=0)&(input_ids<self.engine.model.vocab_size))
                and torch.all((labels==-100)|((labels>=0)&(labels<self.engine.model.vocab_size))),
                "invalid native IDs")
        require(self.trainer.completed<self.budget.max_steps
                and self.tokens_used+input_ids.numel()<=self.budget.max_tokens
                and self.cpu_used<self.budget.max_cpu_seconds,"native bounded session exhausted")
        require(objective in ("final_only","joint","primitive_only"),"objective")
        before=process_time()
        def loss(model):
            if answer_mask is None and trace_mask is None:
                require(objective=="final_only","verified intermediate labels required")
                return model(input_ids,labels=labels)["loss"]
            require(answer_mask is not None and trace_mask is not None,"both label masks required")
            out=model(input_ids)
            require(isinstance(verified_trace,torch.Tensor),"row-level trace verification required")
            return trace_loss(out,labels,answer_mask,trace_mask,mode=objective,verified=verified_trace)["loss"]
        require(process_memory_stats()["peak_rss_bytes"]<=self.budget.ram_bytes,"native RAM budget exhausted")
        result=self.trainer.update(loss)
        self.cpu_used+=process_time()-before
        self.tokens_used+=input_ids.numel()
        if self.cpu_used>self.budget.max_cpu_seconds or process_memory_stats()["peak_rss_bytes"]>self.budget.ram_bytes:
            self.trainer.bad=True
            raise ValueError("native resource budget exceeded; discard or HOLD")
        return result

    def save(self,journal):
        """Use existing authoritative local Journal; remote CAS separately gated."""
        return self.segmented.save(journal,dict(schema="vri-native-trial/1",binding=self.binding,
            graph=self.graph.digest(),tokens=self.tokens_used,cpu_seconds=self.cpu_used))

    def restore(self,journal):
        meta=self.segmented.restore(journal)
        if meta is not None:
            require(meta["schema"]=="vri-native-trial/1" and meta["binding"]==self.binding
                    and meta["graph"]==self.graph.digest(),"native candidate lineage")
            self.tokens_used=int(meta["tokens"])
            self.cpu_used+=float(meta["cpu_seconds"])
            require(self.tokens_used<=self.budget.max_tokens and self.cpu_used<=self.budget.max_cpu_seconds,
                    "restored budget exceeded")
        return meta

    def close(self):
        self.engine.close()
