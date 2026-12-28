# Jarvis 1,000,000-Example Verified Frontier Dataset

Deterministic, zero-dependency Python 3.9+ generator and verified SHA-256 manifest for **1,000,000 frontier-hard training examples** (250,000 per domain across 20 programmatically verified problem families).

## Composition (1,000,000 total)

| Domain | Examples | Problem Families (50,000 each) |
| --- | ---: | --- |
| `olympiad_math` | 250,000 | LTE valuations, CRT power towers, 3rd-order modular matrix recurrences ($n \in [10^{12}, 10^{18}]$), cubic Hensel lifting $\pmod{p^4}$, exact $4\times 4$ Bareiss/Laplace determinants |
| `coding` | 250,000 | Dinic max-flow/min-cut, Held-Karp asymmetric 7-node bitmask TSP, 2-SAT + Tarjan SCC count, $O(N)$ tree DP (MWIS & IS count), NTT convolution $\pmod{998244353}$ |
| `research` | 250,000 | Shamir $(4,n)$ secret sharing over $\mathbb{F}_p$, elliptic curve point addition over $\mathbb{F}_p$, DPO loss & gradient weight, exact rational $5\times 3$ Ridge regression, 2-qubit von Neumann entanglement entropy |
| `reasoning` | 250,000 | Strictly mixed $2\times 2$ Nash equilibria, 3-level Pearl backdoor $do(X=1)$ vs confounded observational probability, absorbing Markov chains, 7-variable 3-CNF `#SAT`, 4-bidder 2-item VCG combinatorial auctions |

## Materialize Byte-Identical Shards (~45s on 2 cores, 51.6 MiB gzipped)

```bash
python3 jarvis/data/generate_jarvis_1m.py --total 1000000 --shards 20 --out jarvis/data/shards
```

Every generated shard's uncompressed JSONL SHA-256 matches `jarvis/data/manifest.json` (`jsonl_sha256`) identically under the default deterministic seed (`20261228`).
