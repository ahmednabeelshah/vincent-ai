"""Managed OpenCode v2.6.7 profiles for interactive work and proposal workers."""
from pathlib import Path

from models import CANDIDATES

ROOT = Path(__file__).resolve().parent
ROLES = {
    "plan": "Decompose work into verifiable steps, explicit prerequisites and independent tasks.",
    "research": "Check prior evidence, form falsifiable hypotheses and preregister matched controls.",
    "code": "Implement a small reviewable patch. Preserve existing behavior and protected research assets.",
    "debug": "Localize the root cause. Compare distinct hypotheses and explain how tests discriminate.",
    "verify": "Independently check the supplied change and evidence. Treat every claimed result as unverified until supported.",
}
READ_TOOLS = ("read", "glob", "grep", "skill")
PROBE = "vincent_vincent_general_connection_probe"
READ_COMMANDS = (
    "pwd", "ls", "ls -al", "ls -la", "git rev-parse --show-toplevel",
    "git status *", "git diff *", "git log *", "git show *", "git branch --show-current",
    "gh auth status", "gh auth status --hostname github.com",
    "gh repo view *", "gh issue view *", "gh issue list *", "gh pr view *", "gh pr list *",
    "gh pr diff *", "gh pr checks *", "gh run view *", "gh run list *", "gh run watch *",
)
TEST_COMMANDS = ("python3 -m unittest *", "python -m unittest *", "pytest *", "node --test *", "npm test *")
DELEGATES = {
    "plan": ("research", "code", "debug", "verify"),
    "research": ("verify",),
    "code": ("research", "debug", "verify"),
    "debug": ("research", "verify"),
    "verify": (),
}
PRIVATE_NAMES = (".env*", ".git", ".git/*", ".ssh/*", ".config/*", ".local/share/*",
                 ".netrc", ".git-credentials", "auth.json", "credentials.json", "*.pem",
                 "*.safetensors", "*.ckpt", "checkpoints/*")
PROTECTED_EDITS = (".github/workflows/*", ".opencode/*", "opencode.json*", "vercel.json")


def rule(action, effect, resource="*"):
    return {"action": action, "resource": resource, "effect": effect}


def profile(automated=False, allowed=CANDIDATES, allow_edits=False, workspace=None):
    permissions = [rule("*", "deny")]
    role_tools, agents = {}, {}
    for role, instruction in ROLES.items():
        rules = permissions.copy()
        tools = []
        if not automated:
            tools = [*READ_TOOLS, "shell", PROBE]
            rules.extend(rule(name, "allow") for name in (*READ_TOOLS, PROBE))
            rules.extend(rule("shell", "ask", command) for command in READ_COMMANDS)
            if workspace:
                rules.append(rule("external_directory", "ask", f"{workspace}/*"))
            if role in {"code", "debug", "verify"}:
                rules.extend(rule("shell", "ask", command) for command in TEST_COMMANDS)
            if allow_edits and role == "code":
                rules.extend(rule("shell", "ask", command)
                             for command in ("vincent-git add *", "vincent-git commit *", "vincent-git push"))
            if allow_edits and role in {"code", "debug"}:
                rules.append(rule("edit", "ask"))
                tools.extend(("edit", "patch", "write"))
            if DELEGATES[role]:
                tools.append("subagent")
                rules.extend(rule("subagent", "allow", f"vincent-{name}") for name in DELEGATES[role])
        name = f"vincent-{role}"
        role_tools[name] = tools
        agents[name] = {"description": instruction, "mode": "all", "system": instruction,
                        "steps": 10 if not automated else 6, "permissions": rules}
    policies = [
        rule("provider.use", "deny"), rule("provider.use", "allow", "opencode"),
        rule("experimental.server.pair", "deny"), rule("mcp.use", "deny"),
    ]
    if not automated:
        policies.append(rule("mcp.use", "allow", "vincent"))
        for scope in ("shell:*", "edit:*", "external_directory:*"):
            policies.append(rule("experimental.tool.auto", "deny", scope))
            policies.append(rule("experimental.permission.save", "deny", scope))
        for action, names in (("read", PRIVATE_NAMES), ("edit", PRIVATE_NAMES + PROTECTED_EDITS)):
            for name in names:
                for pattern in (name, f"*/{name}"):
                    policies.append(rule("tool.use", "deny", f"{action}:{pattern}"))
        policies.append(rule("tool.use", "deny", "external_directory:*"))
        if workspace:
            policies.append(rule("tool.use", "allow", f"external_directory:{workspace}/*"))
    return {
        "$schema": "https://opencode.ai/config.json",
        "model": allowed[0],
        "default_agent": "vincent-plan",
        "update": "disable",
        "share": "disabled",
        "automations": False,
        "compaction": {"auto": True, "background": False, "keep": {"tokens": 4000}},
        "experimental": {"full_codemode": False, "subagent_depth": 1},
        "plugins": [{"package": str(ROOT / "plugin"),
                     "options": {"models": list(allowed), "automated": automated, "roleTools": role_tools, "workspace": workspace}}],
        "skills": [str(ROOT / "skills")],
        "policies": policies,
        "permissions": permissions,
        "agents": agents,
    }
