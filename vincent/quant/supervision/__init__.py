"""Vincent's paper-trading supervision layer for Rupaiyya (advisory only).

Vincent *observes* Rupaiyya's paper-trading state and *advises* a human operator. It never places, amends or
cancels orders, never approves/rejects plans, never edits scanner or simulator parameters and never writes to
Rupaiyya's storage. The boundary is structural, not a convention:

* Input is an immutable, caller-supplied snapshot (JSON already exported by an authorised person, or a fixture).
  The package opens no network connection, imports no HTTP / Supabase client and opens files read-only.
* Rupaiyya's own code is consulted only through :mod:`vincent.quant.tasks.rupaiyya_ref` (pinned blobs at a fixed
  commit, executed in an isolated subprocess with sockets disabled and no credentials).
* Every figure in a report is computed twice by independent implementations (the dual solvers of
  :mod:`vincent.quant.tasks`, or a primary exact-rational path plus an independent float/ledger path) and a
  recommendation is emitted only when every figure it cites agrees. Reports carry
  ``"boundary": "advisory_only"`` and ``"automated_actions": []``.

Modules: :mod:`.snapshot` (read-only adapters + schema validation), :mod:`.verify` (dual calculations),
:mod:`.exposure`, :mod:`.execution`, :mod:`.attribution`, :mod:`.anomaly`, :mod:`.report`.
"""
from .report import supervise  # noqa: F401
from .snapshot import Snapshot, load_snapshot, load_snapshot_file  # noqa: F401

BOUNDARY = "advisory_only"
