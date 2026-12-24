"""Trusted evidence-driven research admission. No model executes in discovery.

Scan tracked public Python, associate immutable regression tests by import graph,
and derive experiment scopes from source declarations. Evidence identities bind
the actual source and test bytes, not a list of research topics.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import urllib.request

from .client import CodingEngineError, assert_public_text, estimate_tokens, CONTEXT_WINDOWS, MODEL_REGISTRY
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

    def add(node, kind, *, class_name=None):
        size = sum(1 for _ in ast.walk(node))
        if size <= 3:
            return
        loops = sum(isinstance(n, (ast.For, ast.While, ast.comprehension)) for n in ast.walk(node))
        branches = sum(isinstance(n, (ast.If, ast.Try, ast.Match, ast.IfExp)) for n in ast.walk(node))
        item = {"path": record["path"], "kind": kind, "name": node.name,
                "nodes": size, "loops": loops, "branches": branches}
        if class_name is not None:
            item["class_name"] = class_name
        result.append(item)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.decorator_list:
            add(node, "function")
        elif isinstance(node, ast.ClassDef) and not node.decorator_list:
            add(node, "class")
            # Method-level scopes avoid forcing a model to regenerate an entire
            # large class when the trusted test evidence exercises one method.
            for member in node.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) and not member.decorator_list:
                    add(member, "method", class_name=node.name)
    return result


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
        for test_path in sorted(set(linked)):
            test = tests[test_path]
            special = test_path.startswith("tests/candidate_contracts/")
            if special and (test_path in old_contracts or Path(test_path).name in old_contracts):
                continue
            # Prefer declarations explicitly exercised by trusted test source;
            # otherwise a module-level hypothesis is legitimate for its test suite.
            candidates = declaration_index[path]
            mentioned = [
                d for d in candidates
                if d["name"] in test_symbols[test_path]
                or (d.get("kind") == "method" and d.get("class_name") in test_symbols[test_path])
            ]
            # When trusted tests exercise class methods, prefer the smallest
            # independently replaceable method scopes over whole-class rewrites.
            method_candidates = [d for d in mentioned if d.get("kind") == "method"]
            candidates = method_candidates or mentioned or candidates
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
                # Estimate complexity, confidence in test association, and historical
                # outcomes; never mistake these heuristics for measured speedup.
                score = (40 if special else 0) + sum(d["loops"]*12+d["branches"]*3+min(d["nodes"], 1000)/20 for d in scope) - 20*failures - 15*measured - 5*len(prior_module)
                observations.append((score, evidence, payload, context))
    stats = {"public_modules_inspected": len(modules), "test_files_inspected": len(tests),
             "modules_with_linked_tests": sum(bool(x) for x in tests_for.values()),
             "novel_experiments": len(observations)}
    return sorted(observations, key=lambda x: (-x[0], x[1])), stats



def original_hypotheses(repo, queue):
    """Discover source-only hypothesis seeds outside the linked-test catalog.

    These are proposals, never runnable tasks. Admission remains blocked until a
    generated acceptance contract is independently reviewed and baseline/mutation
    validated through validate_generated_contract().
    """
    modules, tests = inventory(repo)
    module_index = {p[:-3].replace("/", "."): p for p in modules if not p.endswith("/__init__.py")}
    linked = set()
    for test in tests.values():
        for name in imports(test["tree"]):
            if name in module_index:
                linked.add(module_index[name])

    accepted = {
        item.get("hypothesis_id")
        for item in queue.get("generated_contracts", [])
        if item.get("status") == "VALIDATED"
    }
    proposals = []
    for path, record in sorted(modules.items()):
        if path in linked:
            continue
        for scope in declarations(record):
            if not (scope["loops"] or scope["branches"] or scope["nodes"] >= 20):
                continue
            evidence = {
                "path": path,
                "source_sha256": record["sha256"],
                "scope": scope,
                "discovery_kind": "source_only_original_hypothesis",
            }
            hypothesis_id = digest(evidence)
            if hypothesis_id in accepted:
                continue
            signals = []
            if scope["loops"]:
                signals.append(
                    "Test whether repeated iteration work can be reduced without changing order, "
                    "generator, empty-input, or edge-case semantics."
                )
            if scope["branches"]:
                signals.append(
                    "Test whether branch ordering or predicates contain redundant evaluation or "
                    "inconsistent edge-case handling."
                )
            if not signals:
                signals.append(
                    "Test whether the high-complexity declaration can be simplified while preserving "
                    "observable behavior, interfaces, and failure semantics."
                )
            proposals.append({
                "hypothesis_id": hypothesis_id,
                "target_path": path,
                "scope": scope,
                "source_sha256": record["sha256"],
                "static_evidence": {
                    "ast_nodes": scope["nodes"],
                    "loop_nodes": scope["loops"],
                    "branch_nodes": scope["branches"],
                },
                "hypothesis_seed": " ".join(signals),
                "status": "REQUIRES_INDEPENDENT_ACCEPTANCE_CONTRACT",
                "contract_requirements": {
                    "test_author_role": "analysis",
                    "test_reviewer_role": "verification",
                    "candidate_coder_role": "coding",
                    "reviewer_must_differ_from_author_and_coder": True,
                    "baseline_expectation_must_be_declared": True,
                    "mutation_suite_must_fail": True,
                    "immutable_before_candidate_generation": True,
                    "cpu_isolation": "docker-network-none-read-only",
                },
            })
    return sorted(proposals, key=lambda item: item["hypothesis_id"])


def authenticate_acceptance_run(receipt: dict, *, repository: str, token: str) -> dict:
    """Authenticate a receipt against GitHub's run and artifact APIs, not self-asserted JSON."""
    provenance = receipt.get("provenance") if isinstance(receipt, dict) else None
    required = {"run_id", "run_attempt", "head_sha", "workflow_path", "artifact_id", "artifact_name", "artifact_digest"}
    if not isinstance(provenance, dict) or set(provenance) != required:
        raise CodingEngineError("Acceptance receipt lacks authenticated GitHub provenance")
    run_id = provenance["run_id"]
    if (not isinstance(run_id, str) or not run_id.isdigit()
            or type(provenance["run_attempt"]) is not int or provenance["run_attempt"] < 1
            or not re.fullmatch(r"[a-f0-9]{40}", str(provenance["head_sha"]))
            or not isinstance(provenance["workflow_path"], str)
            or not provenance["workflow_path"].startswith(".github/workflows/")
            or type(provenance["artifact_id"]) is not int
            or not isinstance(provenance["artifact_name"], str)
            or not re.fullmatch(r"sha256:[a-f0-9]{64}", str(provenance["artifact_digest"]))):
        raise CodingEngineError("Acceptance receipt provenance fields are invalid")
    if not token or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
        raise CodingEngineError("GitHub receipt authentication is unavailable")

    def get_json(url):
        request = urllib.request.Request(url, headers={
            "Accept": "application/vnd.github+json",
            "Authorization": "Bearer " + token,
            "X-GitHub-Api-Version": "2022-11-28",
        })
        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                return json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            raise CodingEngineError("GitHub acceptance provenance lookup failed") from None

    run = get_json(f"https://api.github.com/repos/{repository}/actions/runs/{run_id}")
    if (run.get("id") != int(run_id) or run.get("run_attempt") != provenance["run_attempt"]
            or run.get("head_sha") != provenance["head_sha"] or run.get("conclusion") != "success"
            or run.get("repository", {}).get("full_name") != repository
            or str(run.get("path", "")).split("@", 1)[0] != provenance["workflow_path"]):
        raise CodingEngineError("GitHub run does not authenticate this acceptance receipt")
    artifacts = get_json(f"https://api.github.com/repos/{repository}/actions/runs/{run_id}/artifacts")
    match = next((item for item in artifacts.get("artifacts", [])
                  if item.get("id") == provenance["artifact_id"]), None)
    if (not match or match.get("expired") is not False
            or match.get("name") != provenance["artifact_name"]
            or match.get("digest") != provenance["artifact_digest"]
            or match.get("workflow_run", {}).get("id") != int(run_id)):
        raise CodingEngineError("Acceptance artifact is not authenticated by the successful workflow run")
    return {"run_id": run_id, "run_attempt": provenance["run_attempt"],
            "head_sha": provenance["head_sha"], "artifact_id": provenance["artifact_id"],
            "artifact_digest": provenance["artifact_digest"], "workflow_path": provenance["workflow_path"]}


def validate_generated_contract(
    proposal: dict,
    contract: dict,
    candidate_model: str,
) -> dict:
    """Validate a frozen test, independent model review, and CPU baseline/mutation receipts."""
    required = {
        "hypothesis_id", "test_path", "test_source", "test_sha256",
        "author_model", "review_receipt", "review_receipt_sha256",
        "baseline_expected", "baseline_receipt", "baseline_receipt_sha256",
        "mutation_receipt", "mutation_receipt_sha256",
        "immutable_before_candidate_generation",
    }
    if not isinstance(contract, dict) or set(contract) != required:
        raise CodingEngineError("Generated acceptance contract receipt is incomplete")
    if contract["hypothesis_id"] != proposal.get("hypothesis_id"):
        raise CodingEngineError("Acceptance contract is not bound to the hypothesis evidence")
    test_path = contract["test_path"]
    if not isinstance(test_path, str) or not test_path.startswith("tests/generated_contracts/") or not test_path.endswith(".py"):
        raise CodingEngineError("Generated contract must live under tests/generated_contracts/")
    validate_context_paths([test_path])

    source = contract["test_source"]
    if not isinstance(source, str) or not source.strip():
        raise CodingEngineError("Generated acceptance test source is empty")
    assert_public_text(source, "generated acceptance contract")
    tree = ast.parse(source)
    if not any(
        (isinstance(node, ast.FunctionDef) and node.name.startswith("test_"))
        or (isinstance(node, ast.ClassDef) and node.name.startswith("Test"))
        for node in tree.body
    ) or not any(isinstance(node, ast.Assert) for node in ast.walk(tree)):
        raise CodingEngineError("Generated contract must contain executable test assertions")

    allowed_imports = {
        "math", "itertools", "collections", "functools", "statistics", "typing",
        "pytest", "unittest", "numpy", "torch", "vincent",
    }
    forbidden_calls = {"open", "eval", "exec", "compile", "__import__", "breakpoint"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots = {alias.name.split(".")[0] for alias in node.names}
            if not roots.issubset(allowed_imports):
                raise CodingEngineError("Generated contract imports a non-allowlisted module")
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.level or node.module.split(".")[0] not in allowed_imports:
                raise CodingEngineError("Generated contract uses a non-allowlisted import")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in forbidden_calls:
                raise CodingEngineError("Generated contract contains a forbidden dynamic or file operation")

    import re
    sha = hashlib.sha256(source.encode("utf-8")).hexdigest()
    if not re.fullmatch(r"[a-f0-9]{64}", contract["test_sha256"] or "") or sha != contract["test_sha256"]:
        raise CodingEngineError("Generated contract content digest mismatch")

    review = contract["review_receipt"]
    baseline = contract["baseline_receipt"]
    mutation = contract["mutation_receipt"]
    if not all(isinstance(item, dict) for item in (review, baseline, mutation)):
        raise CodingEngineError("Generated contract receipts must be structured objects")
    for field, receipt in (
        ("review_receipt_sha256", review),
        ("baseline_receipt_sha256", baseline),
        ("mutation_receipt_sha256", mutation),
    ):
        if not re.fullmatch(r"[a-f0-9]{64}", contract[field] or "") or digest(receipt) != contract[field]:
            raise CodingEngineError(f"Generated contract {field} does not match its receipt")

    token = os.environ.get("GITHUB_TOKEN", "")
    repository = os.environ.get("GITHUB_REPOSITORY", "")
    authenticated = [authenticate_acceptance_run(receipt, repository=repository, token=token)
                     for receipt in (review, baseline, mutation)]
    run_ids = [item["run_id"] for item in authenticated]
    artifact_ids = [item["artifact_id"] for item in authenticated]
    if len(set(run_ids)) != 3 or len(set(artifact_ids)) != 3:
        raise CodingEngineError("Review, baseline and mutation require distinct authenticated workflow artifacts")
    author = contract["author_model"]
    reviewer = review.get("model")
    if (not isinstance(author, str) or not isinstance(reviewer, str)
            or reviewer != MODEL_REGISTRY["verification"]
            or reviewer in (author, candidate_model)):
        raise CodingEngineError("Acceptance test reviewer must use the independent verification model")
    target_module = proposal["target_path"][:-3].replace("/", ".")
    if target_module not in imports(tree):
        raise CodingEngineError("Generated contract does not import its hypothesis target")
    symbol = proposal.get("scope", {}).get("name")
    used_symbols = ({node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
                    | {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)})
    if not isinstance(symbol, str) or symbol not in used_symbols:
        raise CodingEngineError("Generated contract does not exercise its hypothesis declaration")
    if (review.get("verdict") != "PASS"
            or review.get("hypothesis_id") != proposal.get("hypothesis_id")
            or review.get("test_sha256") != sha):
        raise CodingEngineError("Independent test review is not bound to the frozen contract")
    for receipt in (baseline, mutation):
        if (receipt.get("test_sha256") != sha
                or receipt.get("hypothesis_id") != proposal.get("hypothesis_id")
                or receipt.get("os_isolation") != "docker-network-none-read-only"
                or not isinstance(receipt.get("run_id"), str) or not receipt["run_id"]):
            raise CodingEngineError("Acceptance CPU receipt is not bound to the frozen isolated test")
    if contract["baseline_expected"] not in ("PASS", "FAIL") or baseline.get("status") != contract["baseline_expected"]:
        raise CodingEngineError("Baseline result does not match the declared hypothesis expectation")
    if baseline["run_id"] == mutation["run_id"]:
        raise CodingEngineError("Baseline and mutation evidence must come from distinct isolated runs")
    if mutation.get("status") != "FAIL" or not mutation.get("mutation_id"):
        raise CodingEngineError("Acceptance contract did not reject its mutation challenge")
    if contract["immutable_before_candidate_generation"] is not True:
        raise CodingEngineError("Acceptance contract was not frozen before candidate generation")
    return {
        "status": "VALIDATED",
        "hypothesis_id": proposal["hypothesis_id"],
        "test_path": test_path,
        "test_sha256": sha,
        "author_model": author,
        "reviewer_model": reviewer,
        "candidate_model": candidate_model,
        "review_receipt_sha256": contract["review_receipt_sha256"],
        "baseline_receipt_sha256": contract["baseline_receipt_sha256"],
        "mutation_receipt_sha256": contract["mutation_receipt_sha256"],
        "immutable_before_candidate_generation": True,
    }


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
        if not isinstance(scope, dict):
            raise CodingEngineError("Invalid structured scope")
        kind = scope.get("kind")
        expected = {"path", "kind", "name", "nodes", "loops", "branches"}
        if kind == "method":
            expected.add("class_name")
        if set(scope) != expected:
            raise CodingEngineError("Invalid structured scope")
        path, name = scope["path"], scope["name"]
        if not path.startswith("vincent/") or not path.endswith(".py") or kind not in ("function", "class", "module", "method"):
            raise CodingEngineError("Nonresearch editable path or scope")
        if kind == "module":
            if name is not None:
                raise CodingEngineError("Invalid module scope")
        elif not isinstance(name, str) or not name.isidentifier():
            raise CodingEngineError("Invalid named declaration")
        class_name = scope.get("class_name")
        if kind == "method" and (not isinstance(class_name, str) or not class_name.isidentifier()):
            raise CodingEngineError("Invalid method class scope")
        identity = (path, class_name, name) if kind == "method" else (path, None, name)
        if identity in seen or any(not isinstance(scope[k], int) or scope[k] < 0 for k in ("nodes","loops","branches")):
            raise CodingEngineError("Duplicate or invalid scope")
        seen.add(identity); paths.append(path)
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
