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
