"""Split firewall, prompt-only screening and stateless curriculum draws."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import cached_property
import hashlib
import math
import random
import re
import unicodedata

from experiments.v9b_engine.resources import require
from experiments.v9b_engine.workload import digest


@dataclass(frozen=True)
class Row:
    key: str
    domain: str
    level: int
    ids: tuple
    prompt: int
    answer: int
    end: int
    split: str

    @property
    def phase(self):
        return int(digest(self.domain)[:8], 16) % 9


@dataclass(frozen=True)
class Stage:
    steps: int
    difficulty: int
    lr: float
    end_lr: float
    warmup: int = 0

    def __post_init__(self):
        require(type(self.steps) is int and 1 <= self.steps < 10**12
                and self.difficulty in (1, 2, 3) and 0 < self.lr < 1 and 0 < self.end_lr < 1
                and type(self.warmup) is int and 0 <= self.warmup < self.steps, 'stage bounds')

    def rate(self, i):
        require(0 <= i < self.steps, 'step outside stage')
        if i < self.warmup:
            return self.lr * (i + 1) / self.warmup
        t = (i - self.warmup) / max(1, self.steps - self.warmup - 1)
        return self.end_lr + (self.lr - self.end_lr) * (1 + math.cos(math.pi * t)) / 2


def stage_at(stages, step):
    for number, stage in enumerate(stages):
        if step < stage.steps:
            return number, stage.difficulty, stage.rate(step)
        step -= stage.steps
    raise ValueError('outside declared schedule')


# A bounded, inspectable semantic screen. Keep numbers, negations and order
# markers. Ambiguous collisions are quarantined, never converted to labels.
SYNONYMS = {'sum':'add', 'total':'add', 'plus':'add', '+':'add', 'combine':'add',
            'times':'multiply', '*':'multiply', 'product':'multiply',
            'minus':'subtract', '-':'subtract', '/':'divide', 'split':'divide',
            'profit':'pnl', 'profits':'pnl', 'fees':'fee', 'costs':'fee',
            'contracts':'contract', 'periods':'period', 'volume':'volume',
            'exceeds':'gt', '>':'gt', 'greater':'gt', 'less':'lt', '<':'lt'}
STOP = set('a an what is of the please calculate compute find are and with by for how much'.split())
OPS = {'add', 'subtract', 'multiply', 'divide', 'fee', 'risk', 'pnl', 'funding',
       'leverage', 'margin', 'gt', 'lt', 'threshold', 'volume', 'not', 'loss', 'percent', '%'}


def keys(prompt):
    s = unicodedata.normalize('NFKC', prompt).casefold().replace('×', '*').replace('÷', '/')
    tokens = re.findall(r'\d+(?:\.\d+)?|[^\W\d_]+|[+*/%<>=-]', s)
    require(tokens, 'empty prompt')
    words = [SYNONYMS.get(w, w) for w in tokens if w not in STOP]
    numbers = tuple(w for w in words if w[0].isdigit())
    ops = tuple(sorted(set(words) & OPS))
    result = {digest(['exact', tokens]), digest(['lexical', words])}
    if ops and numbers:
        result.add(digest(['operation', ops, sorted(numbers)]))
    return result


def make_row(tok, record, width):
    meta = record['provenance']
    split = meta['split']
    require(split in ('train', 'validation') and meta['source_kind'] in
            ('synthetic_reference', 'verified_real_reference', 'generated_reference'),
            'unregistered training source or split')
    messages = record['messages']
    require([m['role'] for m in messages] == ['user', 'assistant'], 'chat schema')
    question, reply = [m['content'] for m in messages]
    require(not any('<|vincent_' in s for s in (question, reply)), 'embedded control token')
    encoded = tok.encode_chat(messages, max_length=width)
    if not encoded:
        return None
    ids = tuple(encoded['input_ids'])
    p = encoded['prompt_tokens']
    require(ids[-2:] == (tok.special_to_id['<|vincent_end|>'], tok.eos_token_id)
            and p < len(ids)-2 and tok.decode(ids[p:-2]) == reply, 'assistant token drift')
    # Keep CE on the full response. Use only answer content for the margin.
    match = list(re.finditer(r'(?im)^\s*answer\s*:\s*(?=\S)', reply))
    first = p
    if match:
        offset = match[-1].end()
        while first < len(ids)-3 and len(tok.decode(ids[p:first+1])) <= offset:
            first += 1
    family = str(meta.get('family') or meta['source_kind'])
    ops = len(re.findall(r'(?i)\b(?:then|after|before|next|finally|using the result)\b|[=+*/]', question+' '+reply))
    level = 3 if ops >= 2 else 2 if ops or len(ids) > 96 else 1
    return Row(digest(record['id']), family, level, ids, p, first, len(ids)-2, split)


def prepare(tok, train, validation, forbidden, width, workers=1):
    """Only fingerprints of closed prompts enter this function. No panel labels."""
    require(1 <= workers <= 8 and forbidden and all(re.fullmatch('[0-9a-f]{64}', k)
            for k in forbidden), 'closed split fingerprints required')
    seen = set(forbidden)
    ids = set()
    stats = Counter()
    pools = defaultdict(list)

    def encode(r):
        return keys(r['messages'][0]['content']), make_row(tok, r, width)

    # Bound queued work and preserve serial collision priority even with workers.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for split, records in [('validation', validation), ('train', train)]:
            for i in range(0, len(records), 256):
                batch = records[i:i+256]
                encoded = pool.map(encode, batch) if workers > 1 else map(encode, batch)
                for record, (signatures, row) in zip(batch, encoded):
                    require(record['provenance']['split'] == split and record['id'] not in ids,
                            'foreign split or reused row identity')
                    ids.add(record['id'])
                    collision = bool(signatures & seen)
                    # Block every validation row even if longer than our context.
                    if split == 'validation' or (row and not collision):
                        seen.update(signatures)
                    if collision or row is None:
                        stats[split + ('_overlap' if collision else '_length')] += 1
                        continue
                    buckets = ('current', 'replay') if split == 'train' else ('dev', 'retention')
                    bucket = buckets[int(row.key[:8], 16) % (5 if split == 'train' else 2) == 0]
                    pools[bucket].append(row)
                    stats[bucket] += 1
    return Pools(**pools), dict(stats)


@dataclass
class Pools:
    current: list
    replay: list
    dev: list
    retention: list

    def __post_init__(self):
        seen, prompts = set(), set()
        for group in ('current', 'replay', 'dev', 'retention'):
            rows = getattr(self, group)
            require(rows, 'empty curriculum partition')
            for r in rows:
                prefix = digest(r.ids[:r.prompt])
                require(r.split == ('train' if group in ('current', 'replay') else 'validation')
                        and r.key not in seen and prefix not in prompts and r.level in (1, 2, 3)
                        and 0 < r.prompt <= r.answer < r.end <= len(r.ids), 'split or row conflict')
                seen.add(r.key)
                prompts.add(prefix)

    def fingerprint(self):
        return digest([[name, [digest(asdict(r)) for r in getattr(self, name)]]
                       for name in ('current', 'replay', 'dev', 'retention')])

    @cached_property
    def groups(self):
        out = {}
        for level in (1, 2, 3):
            for side in ('current', 'replay'):
                index = defaultdict(list)
                for row in getattr(self, side):
                    if side == 'replay' or row.level <= level:
                        index[row.domain].append(row)
                out[side, level] = dict(sorted(index.items()))
        return out

    def sample(self, seed, step, level, counts, weakness):
        rng = random.Random(digest([seed, step]))
        batches = []
        for side, n in zip(('current', 'replay'), counts, strict=True):
            index = self.groups[side, level]
            names = list(index)
            require(names and 1 <= n <= 256, 'no eligible rows or invalid batch')
            risks = weakness.get(side, {})
            weights = [1 + 2 * risks.get(k, 0.) for k in names]
            rows = []
            for j in range(n):
                # Alternate strict domain rotation and capped weak-domain oversampling.
                tick = step * n + j
                domain = (names[(tick // 2) % len(names)] if tick % 2 == 0
                          else rng.choices(names, weights=weights, k=1)[0])
                rows.append(rng.choice(index[domain]))
            batches.append(rows)
        return tuple(batches)
