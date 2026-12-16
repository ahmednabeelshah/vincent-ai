"""Novel toy two-register Boolean tasks. No external text, labels or panels."""
from experiments.v9b_r3.cpu_inference_bench import build_bench_model
from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
from .curriculum import Row, Pools, digest


def synthetic(seed=13, scale=.03):
    tok = VincentNeutralTokenizer.train(['A','B'], num_merges=0)
    m, _ = build_bench_model(scale=scale, seed=seed, vocab_size=tok.vocab_size)

    def rows(tag, operations, split, count):
        result = []
        for i in range(count):
            op = operations[i % len(operations)]
            a = (i // len(operations)) % 2
            b = (i // (2*len(operations))) % 2
            value = a if op[0] == 'L' else b
            for c in op[1:]:
                value = 1-value if c == 'N' else value ^ b
            question = f'{tag}{i:02d} {a}{b} {op}?'
            answer = 'AB'[value]
            e = tok.encode_chat([dict(role='user',content=question),dict(role='assistant',content=answer)])
            n = e['prompt_tokens']
            result.append(Row(digest(question), op, len(op), tuple(e['input_ids']), n, n, n+1, split))
        return result

    return m.train().requires_grad_(True), tok, Pools(
        rows('u', ['R','LN','LXN','RNX'], 'train', 64),
        rows('p', ['L'], 'train', 16),
        rows('v', ['R','LN','LXN','RNX'], 'validation', 16),
        rows('q', ['L'], 'validation', 4))
