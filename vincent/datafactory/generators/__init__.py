"""Registry of verified programmatic generators (see :mod:`.base` for the correctness contract).

Each entry maps ``<domain>.<family>`` to a :class:`Generator` whose ``check`` names an independent checker in
:mod:`.checks`. No generator calls a model or the network.
"""
from __future__ import annotations

from typing import Dict

from . import agentic, coding, instruction, logic_puzzles, long_context, math_reasoning, multilingual, science, structured
from .base import Generator

_SPECS = [
    ("math.word_problem", "math", "math.word", math_reasoning.word_problem, "multi-step word problems, step-checked"),
    ("math.algebra", "math", "math.algebra_sympy", math_reasoning.algebra, "algebra re-solved with sympy"),
    ("math.number_theory", "math", "math.nt_sympy", math_reasoning.number_theory, "number theory via sympy.ntheory"),
    ("science.unit_conversion", "science", "sci.units", science.conversion, "unit conversion with dimension check"),
    ("science.physics", "science", "sci.physics_dim", science.physics, "physics formulas, mixed units, dimensional analysis"),
    ("science.stoichiometry", "science", "sci.stoich", science.stoichiometry, "stoichiometry, balanced by nullspace"),
    ("code.synthesis", "code", "code.sandbox", coding.synthesis, "function synthesis with sandboxed unit tests"),
    ("code.bugfix", "code", "code.sandbox", coding.bugfix, "AST-mutation bug fixing, buggy must fail"),
    ("logic.knights_knaves", "logic", "logic.kk_bruteforce", logic_puzzles.knights_knaves, "knights and knaves"),
    ("logic.zebra", "logic", "logic.zebra_bruteforce", logic_puzzles.zebra, "zebra-lite constraint puzzles"),
    ("logic.sudoku4", "logic", "logic.sudoku_solver", logic_puzzles.sudoku4, "4x4 sudoku with unique solution"),
    ("multilingual.word_problem", "multilingual", "ml.langid_math", multilingual.multilingual, "9-language word problems + language ID"),
    ("long_context.ledger", "long_context", "lc.reparse", long_context.long_context, "needle / multi-needle / aggregation"),
    ("instruction.multi_constraint", "instruction", "if.constraints", instruction.instruction, "multi-constraint IF"),
    ("agentic.fs_calc", "agentic", "agent.replay", agentic.agentic, "tool trajectories over simulated FS + calculator"),
    ("tool_use.function_call", "tool_use", "tool.schema", agentic.tool_use, "function calling with schema validation"),
    ("structured.json_schema", "structured", "struct.jsonschema", structured.structured, "JSON-schema-valid extraction"),
]

GENERATORS: Dict[str, Generator] = {n: Generator(n, "1.0.0", d, c, f, description=desc) for n, d, c, f, desc in _SPECS}
