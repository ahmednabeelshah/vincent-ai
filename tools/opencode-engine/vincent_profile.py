"""Managed v2.6.7 configuration, shared by the CLI and installer."""
from pathlib import Path

from models import CANDIDATES, PRIMARY

ROOT = Path(__file__).resolve().parent
ROLES = {
    "plan": "Decompose work into verifiable steps, explicit prerequisites and independent tasks.",
    "research": "Check prior evidence, form falsifiable hypotheses and preregister matched controls.",
    "code": "Propose a small reviewable patch. Preserve existing behavior and protected research assets.",
    "debug": "Localize the root cause. Compare distinct hypotheses and explain how tests discriminate.",
    "verify": "Independently check the supplied change and evidence. Treat every claimed result as unverified until supported.",
}


def profile(automated=False, allowed=CANDIDATES):
    permissions = [{"action": "*", "resource": "*", "effect": "deny"}]
    if not automated:
        permissions.extend({"action": name, "resource": "*", "effect": "allow"}
                           for name in ("read", "glob", "grep", "skill"))
    return {
        "$schema": "https://opencode.ai/config.json",
        "model": PRIMARY,
        "default_agent": "vincent-plan",
        "update": "disable",
        "share": "disabled",
        "automations": False,
        "compaction": {"auto": True, "background": False, "keep": {"tokens": 4000}},
        "plugins": [{"package": str(ROOT / "plugin"),
                     "options": {"models": list(allowed), "automated": automated}}],
        "skills": [str(ROOT / "skills")],
        "policies": [
            {"action": "provider.use", "resource": "*", "effect": "deny"},
            {"action": "provider.use", "resource": "opencode", "effect": "allow"},
            {"action": "experimental.server.pair", "resource": "*", "effect": "deny"},
        ] + ([{"action": "mcp.use", "resource": "*", "effect": "deny"}] if automated else []),
        "permissions": permissions,
        "agents": {
            f"vincent-{role}": {"description": instruction, "mode": "all",
                                "system": instruction, "steps": 6, "permissions": permissions}
            for role, instruction in ROLES.items()
        },
    }
