"""Explicit native-reference option. The recovered native Journal, paged Adam
and FP32 reentrant objective are unchanged. No Round8 kernel or Lineage use.
The separate owner grant and every scientific/custody gate remain mandatory.
"""
import hashlib,json
from pathlib import Path
from contextlib import contextmanager
from .admit import RECOVERY_SOURCE,require
from experiments.v9b_round7_origin.admission import blockers

PINS=json.loads(Path(__file__).with_name("native-reference-pins.json").read_text())
def git_blob(path):
    data=path.read_bytes()
    return hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()
def source_exact(root):
    root=Path(root).resolve()
    return all((root/p).is_file() and not any(x.is_symlink() for x in ((root/p),*(root/p).parents) if x==root or root in x.parents)
               and git_blob(root/p)==pin for p,pin in PINS["files"].items())

def verify_adapter(grant,root):
    # Default and Round8 optimized mode remain fail-closed. Native-reference
    # is a separate explicit mode; not an automatic fallback.
    try:
        p=grant["plan"]
        return (p.get("execution_profile")=="native_reference" and
                p.get("engine_commit")==RECOVERY_SOURCE and not blockers(p) and
                grant.get("native_recovery_source")==RECOVERY_SOURCE and
                grant.get("exact_adapter_verified") is True and
                source_exact(root))
    except (KeyError,TypeError,ValueError,OSError):
        return False
@contextmanager
def exact_session(model,grant,root):
    require(verify_adapter(grant,root),"native reference contract not verified")
    # Do not wrap or replace any model method. runtime invokes the exact
    # original objective, paged Adam and native DurableJournal itself.
    require(len(model.peer_ids)==27 and len(list(model.parameters()))==395 and
            sum(p.numel() for p in model.parameters())==73586059 and
            len(list(model.buffers()))==256,"native inventory")
    yield
