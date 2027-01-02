"""Trusted evidence-driven research admission. No model executes in discovery.

Scan tracked public Python, associate immutable regression tests by import graph,
and derive experiment scopes from source declarations. Evidence identities bind
the actual source and test bytes, not a list of research topics.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import subprocess

from .client import CodingEngineError, assert_public_text, estimate_tokens, CONTEXT_WINDOWS
from .pipeline import validate_editable_paths, validate_context_paths


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def inventory(repo):
    """Read only tracked, policy-admissible public files; never import candidate code."""
    files = subprocess.check_output(["git", "ls-files", "-z"], cwd=repo).decode().split("\0")
    modules, tests = {}, {}
    for relative in files:
        if not relative.endswith(".py") or not relative.startswith(("vincent/", "tests/")):
            continue
        path = repo / relative
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(repo.resolve()):
            continue
        is_test = relative.startswith("tests/") and (path.name.startswith("test_") or relative.startswith("tests/candidate_contracts/"))
        if is_test and path.name.startswith("test_external_coding_"):
            continue
        if not is_test:
            try:
                validate_editable_paths([relative])
                validate_context_paths([relative])
            except CodingEngineError:
                continue
        try:
            source = path.read_text(encoding="utf-8")
            assert_public_text(source, "trusted discovery source")
            tree = ast.parse(source)
            if not is_test:
                from .sandbox import validate_python_source
                validate_python_source(source, relative)
        except (OSError, UnicodeError, SyntaxError, CodingEngineError):
            continue
        record = {"path": relative, "sha256": hashlib.sha256(source.encode()).hexdigest(),
                  "tree": tree, "source": source}
        (tests if is_test else modules)[relative] = record
    return modules, tests


def imports(tree):
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.add(node.module)
            names.update(node.module + "." + a.name for a in node.names)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # Trusted contract fixtures sometimes load a pure module by path.
            if node.value.startswith("vincent/") and node.value.endswith(".py"):
                names.add(node.value[:-3].replace("/", "."))
    return names


def declarations(record):
    tree = record["tree"]
    result = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not node.decorator_list:
            size = sum(1 for _ in ast.walk(node))
            if size <= 3:
                continue
            loops = sum(isinstance(n, (ast.For, ast.While, ast.comprehension)) for n in ast.walk(node))
            branches = sum(isinstance(n, (ast.If, ast.Try, ast.Match, ast.IfExp)) for n in ast.walk(node))
            result.append({"path": record["path"], "kind": "class" if isinstance(node, ast.ClassDef) else "function",
                           "name": node.name, "nodes": size, "loops": loops, "branches": branches})
    return result


def scan_weaknesses(source: str, tree: ast.AST, path: str) -> list[dict]:
    """Deterministically detect real Python code weaknesses without executing code."""
    findings: list[dict] = []

    def add(kind: str, lineno: int, severity: int, detail: str) -> None:
        findings.append({
            "kind": kind,
            "path": path,
            "line": int(lineno),
            "severity": int(severity),
            "detail": detail,
        })

    def loop_depth(node: ast.AST, depth: int = 0) -> int:
        if isinstance(node, (ast.For, ast.While, ast.AsyncFor)):
            depth += 1
        best = depth
        for child in ast.iter_child_nodes(node):
            best = max(best, loop_depth(child, depth))
        return best

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for default in list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]:
                if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                    add("mutable_default_arg", node.lineno, 8, f"{node.name} has mutable default argument")
            depth = loop_depth(node)
            if depth >= 2:
                add("nested_loop", node.lineno, 3 + min(depth, 3), f"{node.name} contains nested loop depth {depth}")
        elif isinstance(node, ast.ExceptHandler):
            if node.type is None:
                add("bare_except", node.lineno, 7, "Bare except catches SystemExit and KeyboardInterrupt")
            if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                add("except_pass", node.lineno, 6, "Exception handler silently discards error with pass")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "open":
                # Flag standalone open() calls that are likely not context-managed.
                add("open_call_review", node.lineno, 3, "Verify open() is managed with a context manager")
        elif isinstance(node, ast.Assert):
            if path.startswith("vincent/"):
                add("assert_in_prod", node.lineno, 4, "assert used in library module (stripped under python -O)")
        elif isinstance(node, ast.Compare):
            for op, comp in zip(node.ops, node.comparators):
                if isinstance(op, (ast.Eq, ast.NotEq)) and isinstance(comp, ast.Call):
                    if isinstance(comp.func, ast.Name) and comp.func.id == "float" and comp.args:
                        arg0 = comp.args[0]
                        if isinstance(arg0, ast.Constant) and str(arg0.value).lower() == "nan":
                            add("nan_equality", node.lineno, 9, "Direct NaN equality comparison is always False/True")

    return sorted(findings, key=lambda f: (-f["severity"], f["line"], f["kind"]))


def opportunities(repo, queue):
    modules, tests = inventory(repo)
    # Test imports anchor independent regression evidence. No unaudited new test
    # source, shell command, dataset, checkpoint, network or arbitrary code execution.
    index = {p[:-3].replace("/", "."): p for p in modules if not p.endswith("/__init__.py")}
    tests_for = {p: [] for p in index.values()}
    for test_path, test in tests.items():
        names = imports(test["tree"])
        for name in names:
            if name in index:
                tests_for[index[name]].append(test_path)
    module_imports = {p: imports(r["tree"]) for p, r in modules.items()}
    declaration_index = {p: declarations(r) for p,r in modules.items()}
    weakness_index = {p: scan_weaknesses(r["source"], r["tree"], p) for p, r in modules.items()}
    test_symbols = {p: {n.id for n in ast.walk(r["tree"]) if isinstance(n, ast.Name)} |
                    {n.attr for n in ast.walk(r["tree"]) if isinstance(n, ast.Attribute)} for p,r in tests.items()}
    tokens = {p: estimate_tokens(r["source"]) for p,r in {**modules,**tests}.items()}
    attempted = {t.get("opportunity_evidence") for t in queue.get("tasks", []) if t.get("opportunity_evidence")}
    # Suppress already validated/attempted standalone contracts at the same
    # source bytes. An unrelated merge or run ID must not buy another attempt.
    old_contracts = {str(x) for t in queue.get("tasks", []) if not t.get("opportunity_evidence") for x in t.get("test_command", [])
                     if isinstance(x, str) and x.endswith(".py")}
    observations = []
    for path, linked in tests_for.items():
        if not linked:
            continue
        rec = modules[path]
        mod_weakness_score = sum(w["severity"] for w in weakness_index.get(path, [])[:5])
        for test_path in sorted(set(linked)):
            test = tests[test_path]
            special = test_path.startswith("tests/candidate_contracts/")
            if special and (test_path in old_contracts or Path(test_path).name in old_contracts):
                continue
            # Prefer declarations explicitly exercised by trusted test source;
            # otherwise a module-level hypothesis is legitimate for its test suite.
            candidates = declaration_index[path]
            mentioned = [d for d in candidates if d["name"] in test_symbols[test_path]]
            candidates = mentioned or candidates
            if special and not mentioned:
                continue
            # Modules and co-tested related symbols support cross-file studies.
            # Source size is checked against the smallest actual provider context window.
            scopes = [[d] for d in candidates]
            if not special:
                scopes.append([{"path": path, "kind": "module", "name": None,
                                "nodes": sum(1 for _ in ast.walk(rec["tree"])),
                                "loops": 0, "branches": 0}])
                for other, other_tests in tests_for.items():
                    if other <= path or test_path not in other_tests:
                        continue
                    if (other[:-3].replace("/", ".") not in module_imports[path]
                        and path[:-3].replace("/", ".") not in module_imports[other]):
                        continue
                    a, b = declaration_index[path], declaration_index[other]
                    if a and b:
                        scopes.append([max(a, key=lambda d: d["nodes"]), max(b, key=lambda d: d["nodes"])])
            for scope in scopes:
                editable = sorted({d["path"] for d in scope})
                context = sorted(editable + [test_path])
                context_tokens = sum(tokens[p] for p in context)
                if context_tokens * 3 > min(CONTEXT_WINDOWS.values()):
                    continue
                payload = {"scopes": scope, "files": {p: modules[p]["sha256"] for p in editable},
                           "test": test_path, "test_sha256": test["sha256"],
                           "experiment": "regression_or_efficiency"}
                evidence = digest(payload)
                if evidence in attempted:
                    continue
                prior_module = [t for t in queue.get("tasks", []) if path in t.get("editable_paths", [])]
                failures = sum(t.get("status") in ("REVIEW_HOLD", "HOLD_INCOMPLETE_RECEIPT") for t in prior_module)
                measured = sum((t.get("research_outcome") or {}).get("verdict") in
                               ("NO_VERIFIED_IMPROVEMENT","INDEPENDENT_BASELINE_UNAVAILABLE")
                               for t in prior_module)
                # Failed experiment evidence lowers rank, including an independently
                # unavailable baseline; unrelated source changes create new identities.
                # Estimate complexity, concrete AST weaknesses, test association, and
                # historical outcomes; never mistake heuristics for measured speedup.
                weakness_bonus = min(30, mod_weakness_score)
                total_loops = sum(d["loops"] for d in scope)
                total_nodes = sum(d["nodes"] for d in scope)
                domain_bonus = 0
                if any(k in path for k in ("/optim", "/engine", "/kernel", "/train", "/fusion", "/math", "/fold", "/quant")):
                    domain_bonus = 25
                elif any(k in path for k in ("/infer", "/memory", "/cache", "/serv", "/kv", "/compress")):
                    domain_bonus = 20
                elif any(k in path for k in ("/reasoning", "/knowledge", "/benchmark", "/research", "/collab")):
                    domain_bonus = 15
                low_leverage_penalty = 20 if (not special and total_loops == 0 and total_nodes < 120) else 0
                score = (
                    (40 if special else 0)
                    + domain_bonus
                    + weakness_bonus
                    + sum(d["loops"] * 12 + d["branches"] * 3 + min(d["nodes"], 1000) / 20 for d in scope)
                    - low_leverage_penalty
                    - 20 * failures
                    - 15 * measured
                    - 5 * len(prior_module)
                )
                observations.append((score, evidence, payload, context))
    stats = {"public_modules_inspected": len(modules), "test_files_inspected": len(tests),
             "modules_with_linked_tests": sum(bool(x) for x in tests_for.values()),
             "novel_experiments": len(observations),
             "weaknesses_detected": sum(len(v) for v in weakness_index.values())}
    return sorted(observations, key=lambda x: (-x[0], x[1])), stats


def validate_spec(spec):
    if not isinstance(spec, dict) or set(spec) != {"scopes", "files", "test", "test_sha256", "experiment"}:
        raise CodingEngineError("Malformed independent experiment")
    if spec["experiment"] != "regression_or_efficiency" or not isinstance(spec["scopes"], list) or not spec["scopes"]:
        raise CodingEngineError("Invalid experiment scope")
    test = spec["test"]
    if not isinstance(test, str) or not test.startswith("tests/") or not test.endswith(".py"):
        raise CodingEngineError("Independent test required")
    validate_context_paths([test])
    import re
    if not re.fullmatch("[a-f0-9]{64}", spec["test_sha256"]):
        raise CodingEngineError("Invalid test identity")
    paths = []
    seen = set()
    for scope in spec["scopes"]:
        if set(scope) != {"path", "kind", "name", "nodes", "loops", "branches"}:
            raise CodingEngineError("Invalid structured scope")
        path, kind, name = scope["path"], scope["kind"], scope["name"]
        if not path.startswith("vincent/") or not path.endswith(".py") or kind not in ("function", "class", "module"):
            raise CodingEngineError("Nonresearch editable path or scope")
        if kind == "module":
            if name is not None:
                raise CodingEngineError("Invalid module scope")
        elif not isinstance(name, str) or not name.isidentifier():
            raise CodingEngineError("Invalid named declaration")
        if (path, name) in seen or any(not isinstance(scope[k], int) or scope[k] < 0 for k in ("nodes","loops","branches")):
            raise CodingEngineError("Duplicate or invalid scope")
        seen.add((path, name)); paths.append(path)
    allowed = validate_editable_paths(paths)
    if set(spec["files"]) != set(allowed) or not all(re.fullmatch("[a-f0-9]{64}", h) for h in spec["files"].values()):
        raise CodingEngineError("Scope/source digest mismatch")
    return allowed


def verify_sources(repo, spec):
    allowed = validate_spec(spec)
    for p, expected in {**spec["files"], spec["test"]: spec["test_sha256"]}.items():
        path = repo / p
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(repo.resolve()):
            raise CodingEngineError("Unsafe source identity")
        if hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest() != expected:
            raise CodingEngineError("Immutable discovery source/test changed")
    names = imports(ast.parse((repo / spec["test"]).read_text(encoding="utf-8")))
    if any(p[:-3].replace("/", ".") not in names for p in allowed):
        raise CodingEngineError("Independent test does not import approved research source")
    for scope in spec["scopes"]:
        if scope["kind"] == "module":
            continue
        rec = {"path": scope["path"], "tree": ast.parse((repo / scope["path"]).read_text(encoding="utf-8"))}
        if scope not in declarations(rec):
            raise CodingEngineError("Source declaration evidence changed")
    return allowed
