"""Adversarial & integration tests for Vincent AI V11 autonomous coding & secure sandbox."""
from __future__ import annotations

from vincent.neural_fusion.v11_coding_agent import (
    AutonomousCodingAgent,
    MutationTester,
    SecurePythonSandbox,
    StaticSecurityScanner,
)


def test_static_security_scanner_blocks_all_escape_vectors():
    scanner = StaticSecurityScanner()
    attacks = [
        "import os\nos.system('id')",
        "from subprocess import Popen\nPopen(['ls'])",
        "eval('1+1')",
        "exec('x=1')",
        "open('/etc/passwd').read()",
        "().__class__.__bases__[0].__subclasses__()",
        "def f(): return __import__('socket')",
        "def bad(:",
    ]
    for payload in attacks:
        res = scanner.scan(payload)
        assert not res.safe and len(res.violations) >= 1, f"Attack was not blocked: {payload}"

    clean = "def add(a, b):\n    return a + b\n"
    assert scanner.scan(clean).safe is True


def test_sandbox_enforces_timeout_and_blocks_unsafe_code():
    sb = SecurePythonSandbox(trusted_fixture=True, timeout_s=0.5)
    sec_res = sb.run("import os\ndef f(): return os.getcwd()", "assert f()")
    assert not sec_res.passed and not sec_res.security_scan.safe

    loop_res = sb.run("def spin():\n    while True: pass", "spin()")
    assert not loop_res.passed and loop_res.timed_out is True


def test_autonomous_debug_patch_loop_and_mutation_audit():
    harness = (
        "assert abs(max_drawdown([100.0, 120.0, 90.0, 110.0]) - 0.25) < 1e-9\n"
        "assert abs(max_drawdown([50.0, 60.0]) - 0.0) < 1e-9\n"
        "assert abs(max_drawdown([100.0, 50.0]) - 0.5) < 1e-9\n"
    )

    def iterative_coder(prompt: str, round_idx: int) -> str:
        if round_idx == 1:
            return (
                "```python\n"
                "def max_drawdown(eq):\n"
                "    peak = eq[0]; mdd = 0.0\n"
                "    for v in eq:\n"
                "        peak = max(peak, v)\n"
                "        mdd = max(mdd, (peak - v) / v)\n"
                "    return mdd\n"
                "```"
            )
        assert "Diagnostic:" in prompt
        return (
            "```python\n"
            "def max_drawdown(eq):\n"
            "    peak = eq[0]; mdd = 0.0\n"
            "    for v in eq:\n"
            "        peak = max(peak, v)\n"
            "        mdd = max(mdd, (peak - v) / peak)\n"
            "    return mdd\n"
            "```"
        )

    agent = AutonomousCodingAgent(iterative_coder, sandbox=SecurePythonSandbox(trusted_fixture=True), max_rounds=3, run_mutation_audit=True)
    trace = agent.solve("Implement max_drawdown(eq).", harness)
    assert trace.verified is True and trace.rounds_used == 2
    assert trace.mutation_audit is not None and trace.mutation_audit.non_vacuous is True

    vacuous = MutationTester(SecurePythonSandbox(trusted_fixture=True)).audit("def f(x):\n    return x + 1\n", "assert True\n")
    assert vacuous.non_vacuous is False and vacuous.mutants_killed == 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
