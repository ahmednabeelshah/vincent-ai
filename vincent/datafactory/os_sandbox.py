"""Genuine OS-level sandbox via bubblewrap (Linux namespaces).
Fail-closed: if bubblewrap is unavailable, code is NOT run unsandboxed."""
from __future__ import annotations
import os, shutil, subprocess

class SandboxUnavailable(RuntimeError): pass

def sandbox_mechanism() -> str:
    return "bubblewrap" if shutil.which("bwrap") else "unavailable"

def build_os_sandbox_command(command: list[str]) -> list[str]:
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise SandboxUnavailable("bubblewrap (bwrap) not available; refusing to run unsandboxed")
    args = [bwrap, "--unshare-all", "--die-with-parent", "--new-session",
            "--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
            "--setenv", "PYTHONNOUSERSITE", "1", "--setenv", "HOME", "/tmp",
            "--uid", "65534", "--gid", "65534",
            "--ro-bind", "/usr", "/usr",
            "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
            "--symlink", "usr/lib64", "/lib64", "--symlink", "usr/sbin", "/sbin",
            "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
            "--chdir", "/tmp"]
    # Map the interpreter if it lives outside /usr (e.g. /usr/local is under /usr; venvs are not)
    exe = command[0]
    if os.path.isabs(exe) and not exe.startswith("/usr/"):
        root = os.path.dirname(os.path.dirname(os.path.realpath(exe)))
        args += ["--ro-bind", root, root]
        command = [os.path.realpath(exe)] + command[1:]
    return args + ["--"] + command

def run_os_sandboxed(command: list[str], timeout: float = 10.0) -> subprocess.CompletedProcess:
    return subprocess.run(build_os_sandbox_command(command), capture_output=True,
                          text=True, timeout=timeout, env={})
