"""Non-test preflight for A10G evaluation acceleration.

The frozen test set must never be used to choose a batch size or tune CPU
threads. Both adapter-enabled and adapter-disabled arms must independently
pass this preflight. No change to training, split or promotion gates.
"""
import math
import time


def benchmark_batch_callbacks(messages, reference_messages, *, generate, generate_batch,
                              loss, loss_batch, batch_sizes=(2, 4), tolerance=1e-4,
                              synchronize=lambda: None, guard=lambda: None):
    if not messages or len(messages) != len(reference_messages):
        raise ValueError("nonempty aligned validation probes required")
    if tolerance != 1e-4:
        raise ValueError("unchanged loss tolerance required")
    def timed(fn):
        guard()
        synchronize()
        start = time.perf_counter()
        value = fn()
        synchronize()
        guard()
        return value, time.perf_counter()-start
    scalar_text, scalar_gen_s = timed(lambda: [generate(m) for m in messages])
    scalar_loss, scalar_loss_s = timed(lambda: [float(loss(m)) for m in reference_messages])
    if any(not isinstance(t, str) for t in scalar_text) or not all(map(math.isfinite,scalar_loss)):
        raise RuntimeError("invalid scalar control")
    rows = []
    for size in batch_sizes:
        if type(size) is not int or not 2 <= size <= 4:
            raise ValueError("unsupported batch size")
        texts, gen_s = timed(lambda: list(generate_batch(messages, size)))
        losses, loss_s = timed(lambda: list(map(float,loss_batch(reference_messages,size))))
        same_text = texts == scalar_text
        finite = len(losses)==len(scalar_loss) and all(map(math.isfinite,losses))
        error = max((abs(a-b) for a,b in zip(losses,scalar_loss)),default=0.0) if finite else None
        rows.append({"batch_size":size,"exact_text_match":same_text,"max_abs_loss_error":error,
                     "generation_seconds":gen_s,"loss_seconds":loss_s,
                     "generation_pass":same_text and gen_s < scalar_gen_s,
                     "loss_pass":finite and error <= tolerance and loss_s < scalar_loss_s})
    gens = [r for r in rows if r["generation_pass"]]
    losses = [r for r in rows if r["loss_pass"]]
    return {"scalar_generation_seconds":scalar_gen_s,"scalar_loss_seconds":scalar_loss_s,
            "generation_batch_size":min(gens,key=lambda r:r["generation_seconds"])["batch_size"] if gens else 1,
            "loss_batch_size":min(losses,key=lambda r:r["loss_seconds"])["batch_size"] if losses else 1,
            "candidates":rows}
