"""Construct exact patches from complete marked module/class/function replacements."""
from __future__ import annotations

import ast
import difflib
import re

from .pipeline import PatchValidationError, validate_editable_paths
from .client import CodingEngineError, assert_public_text

END = "# VINCENT_REPLACEMENTS_END"
BLOCK_END = "# VINCENT_EDIT_END"


def _error(code, message):
    return PatchValidationError(code, message)


def _header(scope):
    name = (
        scope["class_name"] + "." + scope["name"]
        if scope["kind"] == "method" else (scope["name"] or "-")
    )
    return "# VINCENT_EDIT " + scope["path"] + " " + scope["kind"] + " " + name


def instruction(scopes):
    if len(scopes) == 1 and scopes[0]["kind"] != "module":
        scope = scopes[0]
        name = (
            scope["class_name"] + "." + scope["name"]
            if scope["kind"] == "method" else scope["name"]
        )
        return ("Return only the COMPLETE Python " + scope["kind"] + " source for " +
                scope["path"] + ((" named " + name) if name else "") +
                ". Preserve the exact original declaration and signatures. No prose or diff headers. " +
                "For a method, return the complete method as an unindented function declaration; the trusted engine restores class indentation. " +
                "Plain Python or a single Python code fence is accepted; scope is assigned by the trusted engine. " +
                "No partial functions, omitted lines, imports outside allowed scope, or test edits.")
    rows = [_header(scope) for scope in scopes]
    return ("Return one or more exact approved edit blocks, no prose or diff headers. "
            "Each block begins with one approved header below, followed by the COMPLETE Python declaration "
            "or module source, followed by the separate literal line " + BLOCK_END +
            ". End the entire response with the separate literal line " + END +
            ". Preserve public signatures, do not omit lines, and never change independent tests. "
            "Approved headers:\\n" + "\\n".join(rows))


def _named(tree, scope):
    if scope["kind"] == "method":
        classes = [
            n for n in tree.body
            if isinstance(n, ast.ClassDef) and n.name == scope["class_name"]
        ]
        if len(classes) != 1:
            raise _error("PATCH_STRUCTURED_DECLARATION_INVALID", "Approved method class missing or duplicated")
        nodes = [
            n for n in classes[0].body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == scope["name"]
        ]
    else:
        cls = (ast.ClassDef,) if scope["kind"] == "class" else (ast.FunctionDef, ast.AsyncFunctionDef)
        nodes = [n for n in tree.body if isinstance(n, cls) and n.name == scope["name"]]
    if len(nodes) != 1:
        raise _error("PATCH_STRUCTURED_DECLARATION_INVALID", "Approved declaration missing or duplicated")
    return nodes[0]


def _parse_method(source):
    import textwrap

    normalized = textwrap.dedent(source).strip("\\n")
    if not normalized:
        raise _error("PATCH_STRUCTURED_FORMAT_INVALID", "Empty method replacement")
    wrapped = "class _VincentMethodScope:\\n" + textwrap.indent(normalized, "    ") + "\\n"
    tree = _parse(wrapped)
    if (len(tree.body) != 1 or not isinstance(tree.body[0], ast.ClassDef)
            or len(tree.body[0].body) != 1
            or not isinstance(tree.body[0].body[0], (ast.FunctionDef, ast.AsyncFunctionDef))):
        raise _error("PATCH_STRUCTURED_DECLARATION_INVALID", "Replacement must contain exactly one complete method")
    return tree.body[0].body[0], normalized + "\\n"


def _signature(node):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return (type(node).__name__, node.name, ast.dump(node.args, include_attributes=False),
                ast.dump(node.returns, include_attributes=False) if node.returns else None,
                [ast.dump(x, include_attributes=False) for x in node.decorator_list])
    return (type(node).__name__, node.name, [ast.dump(x, include_attributes=False) for x in node.bases],
            [ast.dump(x, include_attributes=False) for x in node.keywords],
            [ast.dump(x, include_attributes=False) for x in node.decorator_list])


def _parse(source):
    try:
        return ast.parse(source)
    except SyntaxError:
        raise _error("PATCH_STRUCTURED_FORMAT_INVALID", "Complete replacement Python source is invalid") from None


def validate_scope(before, after, scopes):
    """Independently enforce scope from trusted admission, even on exchanged patch."""
    # Prevent new test-harness or process/introspection imports from being
    # introduced by an otherwise authorized research module.
    def imported(source):
        result = set()
        for n in ast.walk(_parse(source)):
            if isinstance(n, ast.Import):
                result.update(a.name.split(".")[0] for a in n.names)
            elif isinstance(n, ast.ImportFrom) and n.module:
                result.add(n.module.split(".")[0])
        return result
    banned = {"pytest","unittest","builtins","sys","os","atexit","inspect","importlib",
              "socket","subprocess","ctypes","resource","signal","runpy","multiprocessing"}
    if (imported(after)-imported(before)) & banned:
        raise CodingEngineError("Security validation rejected new test-harness or system import")
    if not scopes:
        raise CodingEngineError("Missing approved declaration scope")
    if any(s["kind"] == "module" for s in scopes):
        if len(scopes) != 1:
            raise CodingEngineError("Overlapping module and declaration scope")
        return
    def mask(source):
        tree = _parse(source)
        for scope in scopes:
            node = _named(tree, scope)
            if node.decorator_list:
                raise CodingEngineError("Decorated declaration scope unsupported")
            node.body = [ast.Pass()]
        return ast.dump(tree, include_attributes=False)
    if mask(before) != mask(after):
        raise CodingEngineError("Patch changes outside trusted structured declaration scope")


def construct(text, sources, scopes, finish_reason="stop"):
    """Never reconstruct missing output. Exact block markers, complete AST and known paths."""
    assert_public_text(text, "structured replacements")
    allowed = validate_editable_paths([s["path"] for s in scopes])
    if set(sources) != set(allowed):
        raise CodingEngineError("Structured source scope mismatch")
    headers = {_header(scope): scope for scope in scopes}
    if len(headers) != len(scopes):
        raise CodingEngineError("Duplicate approval scope")
    value = text.strip()
    wrapped = re.fullmatch(r"```(?:python|py)?[ \t]*\n(.*?)\n```", value, flags=re.DOTALL | re.IGNORECASE)
    if wrapped:
        value = wrapped.group(1).strip()
    lines = value.splitlines()
    # A provider-final, complete single declaration does not need a redundant
    # invented filename/header. Its scope is already fixed by trusted admission.
    # Do not repair/truncate incomplete source, or accept unmarked multi-file output.
    if len(scopes) == 1 and scopes[0]["kind"] != "module" and not any(l.startswith("# VINCENT_EDIT") or l == END for l in lines):
        if finish_reason not in ("stop", "end_turn"):
            raise _error("PATCH_TRUNCATED_RESPONSE", "Provider did not complete single-source response")
        if lines and lines[-1] == "# VINCENT_FUNCTION_END":
            lines = lines[:-1]
        header = next(iter(headers))
        value = "\n".join([header, *lines, BLOCK_END, END])
        lines = value.splitlines()
    if not lines or lines[-1] != END:
        raise _error("PATCH_TRUNCATED_RESPONSE", "Structured response end marker absent")
    edits = {}
    i = 0
    while i < len(lines)-1:
        header = lines[i]
        if header not in headers or header in edits:
            raise _error("PATCH_STRUCTURED_HEADER_INVALID", "Unknown or duplicate edit header")
        i += 1; start = i
        while i < len(lines)-1 and lines[i] != BLOCK_END:
            if lines[i].startswith("# VINCENT_EDIT ") or lines[i] == END:
                raise _error("PATCH_TRUNCATED_RESPONSE", "Structured edit block is incomplete")
            i += 1
        if i >= len(lines)-1:
            raise _error("PATCH_TRUNCATED_RESPONSE", "Structured edit block end absent")
        source = "\n".join(lines[start:i]).rstrip() + "\n"
        if not source.strip():
            raise _error("PATCH_STRUCTURED_FORMAT_INVALID", "Empty replacement")
        edits[header] = source; i += 1
    if not edits:
        raise _error("PATCH_EMPTY", "No complete structured replacement")
    patches = []
    for path in allowed:
        original = sources[path]
        chosen = [(headers[h], s) for h,s in edits.items() if headers[h]["path"] == path]
        if not chosen:
            continue
        if not original.endswith("\n"):
            raise _error("PATCH_STRUCTURED_FORMAT_INVALID", "Source lacks final newline")
        tree = _parse(original)
        chunks = []
        for scope, source in chosen:
            if scope["kind"] == "module":
                if len(chosen) != 1:
                    raise _error("PATCH_STRUCTURED_SCOPE_INVALID", "Overlapping module replacements")
                _parse(source)
                chunks.append((0, len(original.splitlines()), source)); continue
            old = _named(tree, scope)
            if scope["kind"] == "method":
                new, replacement_source = _parse_method(source)
                expected_start = 2
                expected_end = len(replacement_source.splitlines()) + 1
                import textwrap
                replacement_source = textwrap.indent(
                    replacement_source.rstrip("\\n"), " " * old.col_offset
                ) + "\\n"
            else:
                nt = _parse(source)
                new = _named(nt, scope)
                replacement_source = source
                expected_start = 1
                expected_end = len(source.splitlines())
                if len(nt.body) != 1:
                    raise _error("PATCH_STRUCTURED_DECLARATION_INVALID", "Replacement must contain exactly one declaration")
            if (_signature(old) != _signature(new)
                    or new.lineno != expected_start or new.end_lineno != expected_end
                    or old.decorator_list or new.decorator_list):
                raise _error("PATCH_STRUCTURED_DECLARATION_INVALID", "Incomplete or altered declaration signature")
            chunks.append((old.lineno-1, old.end_lineno, replacement_source))
        output = original.splitlines(keepends=True)
        last = len(output)
        for start, end, source in sorted(chunks, reverse=True):
            if end > last:
                raise _error("PATCH_STRUCTURED_SCOPE_INVALID", "Overlapping replacements")
            output[start:end] = source.splitlines(keepends=True); last = start
        replacement = "".join(output)
        validate_scope(original, replacement, [s for s in scopes if s["path"] == path])
        diff = "".join(difflib.unified_diff(original.splitlines(keepends=True), output,
                                             fromfile="a/"+path, tofile="b/"+path))
        if diff:
            patches.append(f"diff --git a/{path} b/{path}\n" + diff)
    if not patches:
        raise _error("PATCH_EMPTY", "Replacement is unchanged")
    return "".join(patches)
