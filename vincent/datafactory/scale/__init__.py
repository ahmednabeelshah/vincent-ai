"""Distributed (sharded, multi-process) data factory with provenance, versioning, licensing and contamination checks."""
from .contamination import BenchmarkIndex, ContamHit  # noqa: F401
from .factory import FactoryConfig, build, merge, run_shards, shard_of, shard_range  # noqa: F401
from .lsh import LSHIndex, MinHashLSH, candidate_prob, error_masses, global_dedupe, optimal_params  # noqa: F401
from .manifest import Manifest, diff, next_version, verify_manifest  # noqa: F401
from .provenance import content_hash, validate  # noqa: F401
from .sources import SourceRegistry  # noqa: F401
