"""Deterministic repository context retrieval for local coding agents."""
from __future__ import annotations
import ast, re
from pathlib import Path
from .memory import _redact

_SKIP={".git",".venv","venv","__pycache__",".pytest_cache","node_modules","checkpoints","weights","models","datasets","data","secrets","credentials"}
_SECRET=re.compile(r"(?i)(^\.env|secret|credential|api[_-]?key|\.pem$|\.key$|\.token$)")
_TOKEN=re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")

def _tokens(text):
    return {x.lower() for x in _TOKEN.findall(text)}

def _python_imports(path):
    try: tree=ast.parse(path.read_text(encoding="utf-8"))
    except (OSError,UnicodeError,SyntaxError): return set()
    found=set()
    for node in ast.walk(tree):
        if isinstance(node,ast.Import):
            for alias in node.names: found.update((alias.name.split(".")[0],alias.name.split(".")[-1]))
        elif isinstance(node,ast.ImportFrom) and node.module:
            found.update((node.module.split(".")[0],node.module.split(".")[-1]))
    return found

def retrieve_context(root, objective, editable_files=(), max_files=8, max_bytes=48000):
    """Rank source by lexical relevance, prioritize edit targets and add local imports."""
    root=Path(root).resolve(); query=_tokens(objective+" "+" ".join(editable_files))
    candidates=[]
    for path in root.rglob("*"):
        if not path.is_file() or path.is_symlink(): continue
        rel=path.relative_to(root).as_posix()
        if any(part in _SKIP for part in path.parts) or _SECRET.search(path.name): continue
        if rel.startswith(("experiments/qwen480/","checkpoints/","weights/","models/","vincent/training/","vincent/security/","native/")): continue
        if path.suffix not in {".py",".md",".toml",".yaml",".yml"}: continue
        try: content=_redact(path.read_text(encoding="utf-8"))
        except (OSError,UnicodeError): continue
        if len(content.encode("utf-8"))>12000 and rel not in {"AGENTS.md","HANDOFF.md"}: continue
        if rel in {"AGENTS.md","HANDOFF.md"}: content=content[:10000]
        terms=_tokens(rel+" "+content)
        score=len(query & terms)/max(1,len(query))
        if rel in editable_files: score+=2
        if path.name in {"AGENTS.md","README.md"}: score+=0.15
        candidates.append((score,rel,content))
    candidates.sort(key=lambda x:(-x[0],x[1]))
    selected=[]; chosen=set(); used=0
    # Project instructions are mandatory read-only context, even when lexical relevance is low.
    mandatory={"AGENTS.md","HANDOFF.md","docs/autonomous_coding/AGENT_CONTEXT.md"}
    for score,rel,content in candidates:
        if rel not in mandatory: continue
        content=content[:10000]
        size=len(content.encode("utf-8"))
        if used+size<=max_bytes and len(selected)<max_files:
            selected.append((rel,content)); chosen.add(rel); used+=size
    for score,rel,content in candidates:
        if rel in chosen: continue
        if score<=0 and rel not in editable_files: continue
        size=len(content.encode("utf-8"))
        if len(selected)>=max_files or used+size>max_bytes: continue
        selected.append((rel,content)); chosen.add(rel); used+=size
    modules=set()
    for rel,_ in selected:
        if rel.endswith(".py"): modules.update(_python_imports(root/rel))
    for path in sorted(root.rglob("*.py")):
        rel=path.relative_to(root).as_posix()
        if rel in chosen or any(part in _SKIP for part in path.parts) or _SECRET.search(path.name): continue
        if path.stem not in modules or path.is_symlink(): continue
        try: content=_redact(path.read_text(encoding="utf-8"))
        except (OSError,UnicodeError): continue
        size=len(content.encode("utf-8"))
        if size<=12000 and used+size<=max_bytes and len(selected)<max_files:
            selected.append((rel,content)); used+=size
    return selected


def retrieve_aider_context(root, objective, editable_files=(), max_bytes=4096):
    """Budget only read-only snapshots; Aider supplies editable source separately.

    Task-specific editing already has the whole target file. Large handoffs are
    deliberately excerpted; the orchestrator, not the model, enforces the rules.
    """
    if not isinstance(max_bytes, int) or max_bytes < 1024 or max_bytes > 16000:
        raise ValueError("read-only context budget must be 1024–16000 bytes")
    root = Path(root).resolve()
    result = []
    remaining = max_bytes
    def add(rel, body, allowance):
        nonlocal remaining
        encoded = _redact(body).encode("utf-8")
        limit = min(allowance, remaining)
        if limit <= 0:
            return
        excerpt = encoded[:limit].decode("utf-8", errors="ignore")
        if excerpt:
            result.append((rel, excerpt))
            remaining -= len(excerpt.encode("utf-8"))
    # Include concise project rules first, then head/tail excerpts of the
    # long canonical operating instructions and current handoff.
    for rel, allowance in (
        ("docs/autonomous_coding/AGENT_CONTEXT.md", 1024),
        ("AGENTS.md", 1024),
        ("HANDOFF.md", 1024),
    ):
        path = root / rel
        if rel in editable_files or not path.is_file() or any(
            (root.joinpath(*Path(rel).parts[:i])).is_symlink()
            for i in range(1, len(Path(rel).parts) + 1)
        ):
            continue
        body = path.read_text(encoding="utf-8")
        if len(body.encode("utf-8")) > allowance and rel != "docs/autonomous_coding/AGENT_CONTEXT.md":
            half = allowance // 2 - 40
            raw = body.encode("utf-8")
            body = raw[:half].decode("utf-8", errors="ignore") + "\n[... excerpt ...]\n" + raw[-half:].decode("utf-8", errors="ignore")
        add(rel, body, allowance)
    # Use only remaining space for directly relevant retrieval. Do not repeat
    # editable files or mandatory snapshots or fill a targeted task with unrelated docs.
    if not editable_files and remaining:
        existing = {rel for rel, _ in result}
        for rel, body in retrieve_context(root, objective, (), max_bytes=max_bytes):
            if rel not in existing and remaining:
                add(rel, body, remaining)
    return result
