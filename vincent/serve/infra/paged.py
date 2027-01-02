"""Paged KV cache (vLLM-style PagedAttention memory management) + hash-based prefix caching.

Memory model.  The KV memory is a pool of `num_blocks` fixed-size blocks; each block holds `block_size` token
positions for every layer (K and V).  A sequence owns a *block table* (logical block i -> physical block id), so its
KV need not be contiguous.  With prompt length P and generated length G a sequence uses ceil((P+G)/B) blocks: internal
fragmentation is < B slots per sequence and there is no external fragmentation (any free block fits any request).
A contiguous allocator must instead reserve `max_len` slots per sequence up front (it does not know G), wasting
max_len - (P+G) slots; for typical G << max_len that is most of the memory.  Utilisation stats for both are reported.

Prefix caching.  A *full* block's KV depends only on the tokens at positions [0, (i+1)B) (causality + absolute
positions), so it is identified by the chained hash  h_i = H(h_{i-1}, tokens[iB:(i+1)B]).  When a new sequence's
prompt hashes to existing blocks they are shared (ref-count++) instead of recomputed.  Blocks whose ref-count drops to
0 stay in an LRU "evictable" set and are only reclaimed when the free list is empty, so a later request with the same
prefix can still hit.  Only full blocks are shared and they are never written again, so no copy-on-write is needed.
At least one prompt token is always recomputed (we need its logits), so the shareable prefix is capped at
floor((P-1)/B) blocks.

Physical storage (`PagedKVPool`): per layer K, V tensors of shape [num_blocks, H, B, d_h].  Writes scatter new
tokens to (block_table[pos // B], pos % B); reads gather a sequence's blocks into a contiguous [H, L, d_h] view (a GPU
PagedAttention kernel reads the blocks in place; on CPU the gather is the simplest exact equivalent).
"""
from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import torch


class OutOfBlocks(RuntimeError):
    pass


def chain_hashes(tokens: Sequence[int], block_size: int, n_blocks: Optional[int] = None) -> List[int]:
    """Chained content hashes of the first `n_blocks` full blocks of `tokens` (default: all full blocks)."""
    full = len(tokens) // block_size if n_blocks is None else min(n_blocks, len(tokens) // block_size)
    out, h = [], 0
    for i in range(full):
        h = hash((h, tuple(tokens[i * block_size:(i + 1) * block_size])))
        out.append(h)
    return out


@dataclass
class PrefixStats:
    queried_tokens: int = 0
    hit_tokens: int = 0
    queried_blocks: int = 0
    hit_blocks: int = 0
    evictions: int = 0

    @property
    def token_hit_rate(self) -> float:
        return self.hit_tokens / self.queried_tokens if self.queried_tokens else 0.0

    @property
    def block_hit_rate(self) -> float:
        return self.hit_blocks / self.queried_blocks if self.queried_blocks else 0.0


@dataclass
class _SeqBlocks:
    table: List[int] = field(default_factory=list)
    n_tokens: int = 0            # tokens whose slots are reserved in `table`
    n_hashed: int = 0            # leading full blocks already registered in the prefix cache


class BlockManager:
    """Logical block allocator: free list, ref counts, prefix-cache hash table, LRU eviction."""

    def __init__(self, num_blocks: int, block_size: int = 16, enable_prefix_caching: bool = False):
        if num_blocks <= 0 or block_size <= 0:
            raise ValueError("num_blocks and block_size must be positive")
        self.num_blocks, self.block_size, self.prefix = num_blocks, block_size, enable_prefix_caching
        self.free: Deque[int] = deque(range(num_blocks))
        self.ref = [0] * num_blocks
        self.block_hash: Dict[int, int] = {}                 # physical block -> content hash
        self.cached: Dict[int, int] = {}                     # content hash -> physical block
        self.evictable: "OrderedDict[int, None]" = OrderedDict()   # ref==0 but holding cached content (LRU order)
        self.seqs: Dict[str, _SeqBlocks] = {}
        self.stats = PrefixStats()

    # ---------------------------------------------------------- capacity
    def num_free(self) -> int:
        """Blocks obtainable right now (truly free + evictable cached)."""
        return len(self.free) + len(self.evictable)

    def blocks_for(self, n_tokens: int) -> int:
        return -(-n_tokens // self.block_size)

    def _match(self, tokens: Sequence[int]) -> List[int]:
        """Physical blocks of the longest cached prefix (capped so >= 1 token is left to compute)."""
        if not self.prefix or len(tokens) <= 1:
            return []
        hits = []
        for h in chain_hashes(tokens, self.block_size, (len(tokens) - 1) // self.block_size):
            b = self.cached.get(h)
            if b is None:
                break
            hits.append(b)
        return hits

    def can_allocate(self, tokens: Sequence[int], reserve: int = 0) -> bool:
        """Whether a sequence with `tokens` (+1 slot for its next token) fits, keeping `reserve` blocks free."""
        hits = self._match(tokens)
        need = self.blocks_for(len(tokens) + 1) - len(hits)
        reclaim = sum(1 for b in hits if self.ref[b] == 0)   # hit blocks sitting in `evictable` stop being obtainable
        return self.num_free() - reclaim - need >= reserve

    # ---------------------------------------------------------- alloc / free
    def _take(self) -> int:
        if self.free:
            b = self.free.popleft()
        elif self.evictable:
            b, _ = self.evictable.popitem(last=False)        # least recently used cached block
            h = self.block_hash.pop(b)
            if self.cached.get(h) == b:
                del self.cached[h]
            self.stats.evictions += 1
        else:
            raise OutOfBlocks("KV cache exhausted")
        self.ref[b] = 1
        return b

    def _acquire(self, b: int) -> None:
        if self.ref[b] == 0:
            self.evictable.pop(b, None)
        self.ref[b] += 1

    def allocate(self, seq_id: str, tokens: Sequence[int]) -> int:
        """Create the block table for a new (or re-admitted) sequence. Returns #leading tokens already cached."""
        if seq_id in self.seqs:
            raise ValueError(f"sequence {seq_id} already allocated")
        if not self.can_allocate(tokens):
            raise OutOfBlocks("not enough free blocks")
        hits = self._match(tokens)
        if self.prefix:
            q = (len(tokens) - 1) // self.block_size
            self.stats.queried_blocks += q
            self.stats.hit_blocks += len(hits)
            self.stats.queried_tokens += len(tokens)
            self.stats.hit_tokens += len(hits) * self.block_size
        sb = _SeqBlocks()
        for b in hits:
            self._acquire(b)
            sb.table.append(b)
        sb.n_hashed = len(hits)
        sb.n_tokens = len(hits) * self.block_size
        self.seqs[seq_id] = sb
        self.reserve(seq_id, len(tokens))
        return len(hits) * self.block_size

    def reserve(self, seq_id: str, n_tokens: int) -> None:
        """Make sure the table has slots for `n_tokens` positions (allocates at most the missing blocks)."""
        sb = self.seqs[seq_id]
        need = self.blocks_for(n_tokens) - len(sb.table)
        if need > self.num_free():
            raise OutOfBlocks("not enough free blocks")
        for _ in range(need):
            sb.table.append(self._take())
        sb.n_tokens = max(sb.n_tokens, n_tokens)

    def can_append(self, seq_id: str, n_tokens: int) -> bool:
        return self.blocks_for(n_tokens) - len(self.seqs[seq_id].table) <= self.num_free()

    def commit(self, seq_id: str, tokens: Sequence[int]) -> None:
        """Called after the KV of `tokens` has been written: publish newly *full* blocks to the prefix cache."""
        if not self.prefix:
            return
        sb = self.seqs[seq_id]
        full = len(tokens) // self.block_size
        if full <= sb.n_hashed:
            return
        hashes = chain_hashes(tokens, self.block_size, full)
        for i in range(sb.n_hashed, full):
            b, h = sb.table[i], hashes[i]
            if h not in self.cached:                         # first writer wins; duplicates stay private
                self.cached[h] = b
                self.block_hash[b] = h
        sb.n_hashed = full

    def free_seq(self, seq_id: str) -> None:
        sb = self.seqs.pop(seq_id)
        for b in reversed(sb.table):                         # tail blocks first -> evicted first (LRU)
            self.ref[b] -= 1
            if self.ref[b] == 0:
                if b in self.block_hash:
                    self.evictable[b] = None
                else:
                    self.free.append(b)

    def table(self, seq_id: str) -> List[int]:
        return self.seqs[seq_id].table

    # ---------------------------------------------------------- stats
    def utilisation(self, used_tokens: Dict[str, int]) -> Dict[str, float]:
        """KV memory accounting for the live sequences: `used_tokens[seq]` = positions actually holding KV."""
        alloc = sum(len(s.table) for s in self.seqs.values()) * self.block_size
        shared = sum(max(0, r - 1) for r in self.ref) * self.block_size
        used = sum(used_tokens.values())
        live_blocks = sum(1 for r in self.ref if r > 0)
        return {"blocks_in_use": live_blocks, "blocks_free": len(self.free), "blocks_evictable_cached": len(self.evictable),
                "slots_reserved": live_blocks * self.block_size, "slots_used": used,
                "internal_fragmentation": 1.0 - used / max(1, alloc) if alloc else 0.0,
                "sharing_saved_slots": shared}


class PagedKVPool:
    """Physical paged KV storage for a TinyLM: per layer K, V of shape [num_blocks, H, block_size, d_h]."""

    def __init__(self, model, num_blocks: int, block_size: int = 16, dtype: torch.dtype = torch.float32):
        c = model.c
        self.H, self.hd, self.B = c.heads, c.d // c.heads, block_size
        shape = (num_blocks, self.H, block_size, self.hd)
        self.k = [torch.zeros(shape, dtype=dtype) for _ in range(c.layers)]
        self.v = [torch.zeros(shape, dtype=dtype) for _ in range(c.layers)]

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.k + self.v)

    @staticmethod
    def slot_index(table: torch.Tensor, positions: torch.Tensor, block_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return table[positions // block_size], positions % block_size

    def write(self, layer: int, blk: torch.Tensor, off: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        """k, v: [n, H, d_h] for n token slots (blk[i], off[i])."""
        self.k[layer][blk, :, off] = k
        self.v[layer][blk, :, off] = v

    def gather(self, layer: int, tables: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """tables: [S, nb] physical block ids -> K, V of shape [S, H, nb*B, d_h]."""
        S, nb = tables.shape
        k = self.k[layer][tables].permute(0, 2, 1, 3, 4).reshape(S, self.H, nb * self.B, self.hd)
        v = self.v[layer][tables].permute(0, 2, 1, 3, 4).reshape(S, self.H, nb * self.B, self.hd)
        return k, v


def contiguous_reservation(n_seqs: int, max_len: int) -> int:
    """Slots a non-paged server reserves: every live sequence gets max_len positions up front."""
    return n_seqs * max_len
