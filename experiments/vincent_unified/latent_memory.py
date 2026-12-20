"""Opt-in latent memory for the native Vincent readout.

No symbolic address IDs, future events, mutable sequence cache or checkpoint
access. Per-stream state is caller-owned and must be discarded on weight changes.
The bounded recurrent readout is a research candidate, not a qualified decoder.
"""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class MemoryState:
    fast: torch.Tensor
    slow: torch.Tensor
    occupancy: torch.Tensor
    working: torch.Tensor


class _ExactAdd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, base, delta):
        return torch.where(delta == 0, base, base + delta)

    @staticmethod
    def backward(ctx, grad):
        return grad, grad


class LatentMemory(nn.Module):
    """Address prototypes inferred only from the mixed native hidden stream.

    Two timescales, selective write, recurrent working context and a bounded
    differentiable correction stage. Depth gates blend two reasoning passes;
    they do not yet reduce compute or constitute verified self-correction.
    """
    def __init__(self, width, rank=32, slots=8):
        super().__init__()
        if not (isinstance(width, int) and 1 <= rank <= width and 2 <= slots <= 64):
            raise ValueError("memory shape")
        self.width, self.rank, self.slots = width, rank, slots
        self.input = nn.Linear(width, rank, bias=False)
        self.address = nn.Parameter(torch.randn(slots, rank) * .1)
        self.write_query = nn.Linear(rank, rank, bias=False)
        self.read_query = nn.Linear(rank, rank, bias=False)
        self.write_gate = nn.Linear(rank, 1)
        self.cell = nn.GRUCell(rank, rank)
        self.read_key = nn.Linear(rank, rank, bias=False)
        self.refine = nn.GRUCell(rank, rank)
        self.depth_gate = nn.Linear(rank, 1)
        self.output = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.output.weight)

    @torch.no_grad()
    def extend_hidden_segment(self, size, generator):
        from vincent.neural_fusion.vincent_native.global_width import _linear
        _linear(self, "input").append_input_segment(size)
        output = _linear(self, "output")
        output.append_output_segment(size, generator)
        for oi in range(1, len(output.output_segments)):
            output.extra_weights[f"o{oi}_i0"].zero_()
            for ii in range(1, len(output.input_segments)):
                output.extra_weights[f"o{oi}_i{ii}"].zero_()
        self.width += size

    def empty(self, event):
        b = event.shape[0]
        return MemoryState(event.new_zeros(b, self.slots, self.rank),
                           event.new_zeros(b, self.slots, self.rank),
                           event.new_zeros(b, self.slots, 1),
                           event.new_zeros(b, self.rank))

    def _read(self, event, fast, slow, occupancy, working):
        # Include addressing information without adding an oracle key.
        # The log occupancy discourages retrieval from unfilled slots.
        slots = torch.cat((fast + self.address, slow - self.address), dim=1)
        log_occ = torch.cat((occupancy, occupancy), dim=1).squeeze(-1).clamp_min(1e-6).log()
        query = self.read_query(event + working)
        scores = torch.einsum("br,bsr->bs", query, self.read_key(slots)) / self.rank**.5
        return torch.einsum("bs,bsr->br", (scores + log_occ).softmax(-1), slots)

    def address_weights(self, event):
        q = F.normalize(self.write_query(event), dim=-1)
        keys = F.normalize(self.address, dim=-1)
        return (12 * (q @ keys.T)).softmax(-1).unsqueeze(-1)

    def step(self, hidden, state=None):
        if hidden.ndim != 2 or hidden.shape[-1] != self.width:
            raise ValueError("one hidden event per stream required")
        event = self.input(hidden)
        if state is None:
            state = self.empty(event)
        expected = ((len(event), self.slots, self.rank),) * 2 + (
            (len(event), self.slots, 1), (len(event), self.rank))
        if any(tuple(x.shape) != shape or x.dtype != event.dtype or x.device != event.device
               for x, shape in zip((state.fast, state.slow, state.occupancy, state.working), expected)):
            raise ValueError("incompatible memory stream state")
        write = self.address_weights(event)
        gate = self.write_gate(event).sigmoid().unsqueeze(1)
        weight = write * gate
        previous = (write * state.fast).sum(1)
        candidate = self.cell(event, state.working + previous)
        fast = state.fast + weight * (candidate.unsqueeze(1) - state.fast)
        # First-write sensitivity plus a bounded slow update on revisits.
        slow_weight = weight * (1 - .95 * state.occupancy)
        slow = state.slow + slow_weight * (candidate.unsqueeze(1) - state.slow)
        occupancy = state.occupancy + weight * (1 - state.occupancy)
        retrieved = self._read(event, fast, slow, occupancy, candidate)
        correction = self.refine(retrieved, candidate)
        depth = self.depth_gate(candidate).sigmoid()
        working = candidate + depth * (correction - candidate)
        return working, MemoryState(fast, slow, occupancy, working)

    def scan(self, hidden, state=None):
        if hidden.ndim != 3 or hidden.shape[1] == 0 or hidden.shape[-1] != self.width:
            raise ValueError("nonempty native hidden prefix required")
        reads = []
        for event in hidden.unbind(1):
            read, state = self.step(event, state)
            reads.append(read)
        return torch.stack(reads, dim=1), state

    def forward(self, hidden):
        reads, _ = self.scan(hidden)
        return _ExactAdd.apply(hidden, self.output(reads))


def attach(model, *, rank=32, slots=8):
    """Attach to a fresh, disposable V9B graph BEFORE Unified inventory capture.

    The caller retains parent checkpoint custody; native default forward ignores
    this module even if attached. Fail closed on a second attachment.
    """
    if hasattr(model, "unified_memory"):
        raise ValueError("memory already attached")
    memory = LatentMemory(model.d_model, rank, slots)
    model.add_module("unified_memory", memory)
    return memory
