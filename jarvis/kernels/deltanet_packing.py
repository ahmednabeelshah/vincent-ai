"""Packing metadata and correctness reference, not a fused GPU kernel."""
from dataclasses import dataclass


@dataclass(frozen=True)
class PackedDocuments:
    input_ids: tuple
    labels: tuple
    cu_seqlens: tuple
    position_ids: tuple


def pack_documents(documents, max_length=1024):
    ids, labels, boundaries, positions = [], [], [0], []
    for tokens, targets in documents:
        if not tokens or len(tokens) != len(targets):
            raise ValueError("Empty document or label mismatch")
        if len(ids) + len(tokens) > max_length:
            raise ValueError("Packing would exceed sequence budget")
        ids.extend(tokens)
        # Never predict first token of a new document from the preceding one.
        labels.extend([-100, *targets[1:]])
        positions.extend(range(len(tokens)))
        boundaries.append(len(ids))
    if len(boundaries) < 2:
        raise ValueError("No documents")
    return PackedDocuments(tuple(ids), tuple(labels), tuple(boundaries), tuple(positions))


def segmented_reference(packed, run_segment, fresh_recurrent, fresh_conv):
    """Independent segment execution with explicit resets before each document.

    run_segment(ids, positions, recurrent_state, conv_state) returns output.
    State factories must return fresh zero-initialized states (not shared caches).
    This is an oracle for a future fused varlen implementation, not a speedup.
    """
    outputs = []
    for start, end in zip(packed.cu_seqlens, packed.cu_seqlens[1:]):
        outputs.append(run_segment(
            packed.input_ids[start:end], packed.position_ids[start:end],
            fresh_recurrent(), fresh_conv(),
        ))
    return outputs
