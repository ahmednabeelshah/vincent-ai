# Jarvis 1,000,000-Example Verified Frontier Dataset (`data/frontier/jarvis_1m/`)

1,000,000 programmatically verified frontier-hard examples (250,000 each across `olympiad_math`, `coding`, `research`, `reasoning`) + `sft_runner.py`-compatible tokenizer script.

## 1. Materialize all 20 gzipped shards (1,000,000 examples, 51.6 MiB, ~45s)

```bash
python3 data/frontier/jarvis_1m/generate_jarvis_1m.py --total 1000000 --shards 20 --out data/frontier/jarvis_1m/shards
```

## 2. Tokenize for `jarvis/trainers/sft_runner.py` (disjoint train + retention)

```bash
python3 data/frontier/jarvis_1m/prepare_jarvis_tokenized.py \
  --shards "data/frontier/jarvis_1m/shards/jarvis_1m_shard_*.jsonl.gz" \
  --tokenizer /Volumes/<catalog>/<schema>/<volume>/models/qwen \
  --train-out /Volumes/<catalog>/<schema>/<volume>/data/tokenized_train.jsonl \
  --retention-out /Volumes/<catalog>/<schema>/<volume>/data/tokenized_retention.jsonl
```
