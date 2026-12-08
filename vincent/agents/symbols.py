"""Dependency-aware code navigation for the workspace editor (pure ``ast``, no execution).

``SymbolIndex`` covers a package tree (repo-relative path -> source):

* definitions: module-level functions/classes and methods (``module:Qual.name``), with line;
* imports: resolved in-tree (absolute and relative, ``import a.b as c`` and ``from . import x``);
* references: every identifier used in a file, and resolved references to in-tree symbols
  (local names, imported names, ``alias.attr`` through an imported module);
* call graph: file -> file edges weighted by resolved calls/references (imports count once).

``retrieve`` ranks files for a task by combining BM25 over split identifiers (plus docstrings and
string literals) with call-graph proximity to seed files (the approved files, plus files or symbols
the task names, e.g. a traceback's ``File "..."`` lines). Scores are deterministic.
"""
from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath

_WORD = re.compile(r"[A-Za-z][a-z]+|[A-Z]+(?![a-z])|[a-z]+|\d+")
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
_TRACE_FILE = re.compile(r'File "([^"]+\.py)", line \d+(?:, in ([A-Za-z_][A-Za-z0-9_]*))?')
_STOP = {"the", "and", "for", "with", "that", "this", "from", "into", "are", "not", "should", "must",
         "when", "return", "returns", "self", "none", "true", "false", "def", "class", "import", "file",
         "line", "most", "recent", "call", "last", "traceback", "currently", "instead", "also", "all"}


def split_identifier(name: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(name)]


def tokens(text: str) -> list[str]:
    out = []
    for ident in _IDENT.findall(text):
        out.append(ident.lower())
        parts = split_identifier(ident)
        if len(parts) > 1:
            out += parts
    return [t for t in out if len(t) > 2 and t not in _STOP]


def module_name(path: str, roots) -> str | None:
    for r in sorted(roots, key=len, reverse=True):
        if r == "" or path.startswith(r + "/"):
            rel = PurePosixPath(path[len(r) + 1:] if r else path)
            if rel.suffix != ".py":
                return None
            parts = list(rel.with_suffix("").parts)
            if parts[-1] == "__init__":
                parts.pop()
            return ".".join(parts) if parts and all(p.isidentifier() for p in parts) else None
    return None


@dataclass
class FileSymbols:
    module: str
    defs: dict = field(default_factory=dict)        # qualname -> line
    imports: dict = field(default_factory=dict)     # local alias -> (module, name or None)
    import_edges: set = field(default_factory=set)  # in-tree paths imported
    names: list = field(default_factory=list)       # all identifiers used (for BM25 / refs)
    refs: dict = field(default_factory=dict)        # symbol id -> count (resolved, in-tree)
    text: list = field(default_factory=list)        # docstring / string literal tokens
    exceptions: set = field(default_factory=set)    # qualnames of exception classes


class SymbolIndex:
    def __init__(self, tree: dict[str, str], roots=("",)):
        self.tree, self.roots = tree, tuple(roots)
        self.modules = {}
        for path in tree:
            name = module_name(path, self.roots)
            if name:
                self.modules[name] = path
        self.files: dict[str, FileSymbols] = {}
        for path, source in tree.items():
            name = module_name(path, self.roots)
            if name is not None:
                self.files[path] = self._scan(path, name, source)
        self._resolve()

    # ------------------------------------------------------------ scanning
    def _resolve_module(self, target: str) -> str | None:
        while target:
            if target in self.modules:
                return target
            target = target.rpartition(".")[0]
        return None

    def _scan(self, path: str, name: str, source: str) -> FileSymbols:
        info = FileSymbols(name)
        try:
            module = ast.parse(source)
        except (SyntaxError, ValueError, RecursionError):
            return info
        package = name if path.endswith("__init__.py") else name.rpartition(".")[0]

        def visit_defs(body, prefix):
            for node in body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    info.defs[prefix + node.name] = node.lineno
                    if isinstance(node, ast.ClassDef) and any(
                            (b.id if isinstance(b, ast.Name) else getattr(b, "attr", "")).endswith(
                                ("Error", "Exception", "Warning")) or getattr(b, "id", None) in info.exceptions
                            for b in node.bases):
                        info.exceptions.add(prefix + node.name)
                    if isinstance(node, ast.ClassDef):
                        visit_defs(node.body, prefix + node.name + ".")
                elif isinstance(node, ast.Assign) and not prefix:
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            info.defs[target.id] = node.lineno
        visit_defs(module.body, "")
        for node in ast.walk(module):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    resolved = self._resolve_module(alias.name)
                    if resolved:
                        info.import_edges.add(self.modules[resolved])
                        local = alias.asname or alias.name.split(".")[0]
                        info.imports[local] = (alias.name if alias.asname else alias.name.split(".")[0], None)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    parts = package.split(".") if package else []
                    if node.level - 1 > len(parts):
                        continue
                    base = ".".join(parts[:len(parts) - (node.level - 1)])
                    base = ".".join(x for x in (base, node.module or "") if x)
                else:
                    base = node.module or ""
                for alias in node.names:
                    full = f"{base}.{alias.name}" if base else alias.name
                    if full in self.modules:  # submodule import
                        info.import_edges.add(self.modules[full])
                        info.imports[alias.asname or alias.name] = (full, None)
                    elif self._resolve_module(base):
                        info.import_edges.add(self.modules[self._resolve_module(base)])
                        info.imports[alias.asname or alias.name] = (base, alias.name)
            elif isinstance(node, ast.Name):
                info.names.append(node.id)
            elif isinstance(node, ast.Attribute):
                info.names.append(node.attr)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                info.names.append(node.name)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    info.names += [a.arg for a in node.args.args if a.arg != "self"]
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) < 400:
                info.text.append(node.value)
        info.import_edges.discard(path)
        self._calls_raw = getattr(self, "_calls_raw", {})
        self._calls_raw[path] = module
        return info

    def _symbol(self, module: str, name: str) -> str | None:
        """Follow re-exports (``from .x import y`` in ``__init__``) to the defining file."""
        for _ in range(6):
            path = self.modules.get(module)
            if path is None:
                return None
            info = self.files[path]
            if name in info.defs:
                return f"{path}:{name}"
            if name in info.imports:
                mod, attr = info.imports[name]
                if attr is None:
                    return None
                module, name = self._resolve_module(mod) or mod, attr
                continue
            return None
        return None

    def _resolve(self) -> None:
        for path, module in getattr(self, "_calls_raw", {}).items():
            info = self.files[path]
            for node in ast.walk(module):
                target = None
                if isinstance(node, ast.Name):
                    if node.id in info.defs:
                        target = f"{path}:{node.id}"
                    elif node.id in info.imports:
                        mod, attr = info.imports[node.id]
                        target = self._symbol(self._resolve_module(mod) or mod, attr) if attr else None
                elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                    imported = info.imports.get(node.value.id)
                    if imported and imported[1] is None:
                        target = self._symbol(self._resolve_module(imported[0]) or imported[0], node.attr)
                    elif imported and imported[1]:
                        target = self._symbol(self._resolve_module(imported[0]) or imported[0], imported[1])
                        if target:
                            qual = target.split(":", 1)[1] + "." + node.attr
                            owner = target.split(":", 1)[0]
                            target = f"{owner}:{qual}" if qual in self.files[owner].defs else target
                    elif node.value.id == "self":
                        for qual in info.defs:
                            if qual.endswith("." + node.attr):
                                target = f"{path}:{qual}"
                                break
                if target:
                    info.refs[target] = info.refs.get(target, 0) + 1
            for mod, attr in info.imports.values():  # `from x import name` references name
                target = self._symbol(self._resolve_module(mod) or mod, attr) if attr else None
                if target:
                    info.refs[target] = info.refs.get(target, 0) + 1
        self._calls_raw = {}

    # ------------------------------------------------------------ queries
    def definitions(self, name: str) -> list[str]:
        """Symbol ids whose qualified name ends with ``name``."""
        return sorted(f"{p}:{q}" for p, f in self.files.items() for q in f.defs
                      if q == name or q.endswith("." + name))

    def references(self, symbol: str) -> dict[str, int]:
        """File -> resolved reference count of ``symbol`` (``path:qualname``), excluding its own file."""
        owner = symbol.split(":", 1)[0]
        return {p: f.refs[symbol] for p, f in sorted(self.files.items()) if symbol in f.refs and p != owner}

    def call_graph(self) -> dict[str, dict[str, float]]:
        """Undirected weighted file graph: 1 per import edge plus log-scaled resolved references."""
        graph: dict[str, dict[str, float]] = {p: {} for p in self.files}

        def add(a, b, w):
            if a != b:
                graph[a][b] = graph[a].get(b, 0.0) + w
                graph[b][a] = graph[b].get(a, 0.0) + w
        for path, info in self.files.items():
            for target in info.import_edges:
                add(path, target, 1.0)
            per_file: dict[str, int] = {}
            for symbol, count in info.refs.items():
                owner = symbol.split(":", 1)[0]
                per_file[owner] = per_file.get(owner, 0) + count
            for owner, count in per_file.items():
                add(path, owner, math.log1p(count))
        return graph

    def documents(self) -> dict[str, list[str]]:
        docs = {}
        for path, info in self.files.items():
            words = tokens(" ".join(info.names)) + tokens(" ".join(info.defs)) * 2
            words += tokens(" ".join(info.text)) + tokens(path.replace("/", " "))
            docs[path] = words
        return docs


def bm25(query: list[str], docs: dict[str, list[str]], k1: float = 1.2, b: float = 0.75) -> dict[str, float]:
    if not docs:
        return {}
    n = len(docs)
    avg = sum(len(d) for d in docs.values()) / n or 1.0
    df: dict[str, int] = {}
    for words in docs.values():
        for term in set(words):
            df[term] = df.get(term, 0) + 1
    scores = {}
    for path, words in docs.items():
        counts: dict[str, int] = {}
        for w in words:
            counts[w] = counts.get(w, 0) + 1
        score = 0.0
        for term in set(query):
            tf = counts.get(term, 0)
            if tf:
                idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
                score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(words) / avg))
        scores[path] = score
    return scores


def task_seeds(task: str, index: SymbolIndex) -> dict[str, float]:
    """Files the task names, with a strength: traceback frames, paths and dotted module names 1.0;
    a mentioned (non-exception) symbol definition 0.6. Exception classes named in a symptom
    ("fails with UsageError") say where an error surfaced, not where the fix belongs."""
    seeds: dict[str, float] = {}
    for match in _TRACE_FILE.finditer(task):
        frame = match.group(1)
        for path in index.files:
            if frame == path or frame.endswith("/" + path) or path.endswith("/" + frame.lstrip("./")):
                seeds[path] = 1.0
    for path, info in index.files.items():
        if path in task or (info.module and "." in info.module and info.module in task):
            seeds[path] = 1.0
    words = set(_IDENT.findall(task))
    for path, info in index.files.items():
        for qual in info.defs:
            last = qual.rsplit(".", 1)[-1]
            if (last in words and (len(last) > 5 or "_" in last) and qual not in info.exceptions
                    and path not in seeds):
                seeds[path] = 0.6
    return seeds


def proximity(graph: dict[str, dict[str, float]], seeds, hops: int = 3) -> dict[str, float]:
    """Best-path proximity in (0, 1]: product of per-edge strengths w/(1+w) times hop decay."""
    weights = seeds if isinstance(seeds, dict) else {s: 1.0 for s in seeds}
    best = {s: w for s, w in weights.items() if s in graph}
    frontier = dict(best)
    for _ in range(hops):
        nxt = {}
        for node, value in frontier.items():
            for other, weight in graph.get(node, {}).items():
                score = value * 0.6 * (weight / (1.0 + weight) + 0.5) / 1.5
                if score > best.get(other, 0.0) and score > nxt.get(other, 0.0):
                    nxt[other] = score
        best.update(nxt)
        frontier = nxt
    return best


def retrieve(task: str, tree: dict[str, str], roots=("",), seeds=(), *, mode: str = "combined",
             index: SymbolIndex | None = None) -> list[tuple[str, float]]:
    """Rank tree files for ``task``. ``mode``: ``bm25`` | ``graph`` | ``combined``."""
    index = index or SymbolIndex(tree, roots)
    docs = index.documents()
    lexical = bm25(tokens(task), docs)
    top = max(lexical.values(), default=0.0) or 1.0
    named = task_seeds(task, index)
    start = dict(named)
    start.update({s: 1.0 for s in seeds})
    if not start and lexical:
        # No named files: seed from the three best lexical matches, weighted by their score.
        for path in sorted(lexical, key=lambda p: (-lexical[p], p))[:3]:
            if lexical[path] > 0:
                start[path] = lexical[path] / top
    near = proximity(index.call_graph(), start)
    scores = {}
    for path in index.files:
        lex = lexical.get(path, 0.0) / top
        if mode == "bm25":
            scores[path] = lex
        elif mode == "graph":
            scores[path] = near.get(path, 0.0)
        else:
            scores[path] = 0.55 * lex + 0.45 * near.get(path, 0.0) + 0.3 * named.get(path, 0.0)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def recall_at(ranked: list[str], gold, k: int) -> float:
    gold = set(gold)
    return len(gold & set(ranked[:k])) / len(gold) if gold else 1.0


def call_sites(index: SymbolIndex, paths, limit: int = 24) -> dict[str, list[str]]:
    """For symbols defined in ``paths``: the other files that reference them (bounded, for prompts)."""
    out = {}
    for path in sorted(paths):
        info = index.files.get(path)
        if not info:
            continue
        for qual in sorted(info.defs):
            users = sorted(index.references(f"{path}:{qual}"))
            if users:
                out[f"{path}:{qual}"] = users[:8]
            if len(out) >= limit:
                return out
    return out
