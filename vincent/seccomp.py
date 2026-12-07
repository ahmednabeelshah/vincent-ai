"""Pure-Python classic-BPF seccomp filter for the shared sandbox launcher (``bwrap --seccomp``).

Deny-list policy, applied by Bubblewrap to the sandboxed interpreter just before exec:

* foreign architectures (anything but x86_64 and aarch64, including the x32 ABI) kill the process;
* kernel-attack-surface and isolation-escape syscalls (ptrace, mount family, namespaces, keyrings,
  bpf, perf, userfaultfd, io_uring, module/kexec/reboot, process_vm_*, handle-based opens, ...)
  fail with EPERM;
* ``socket`` is allowed only for AF_UNIX; ``clone`` with any namespace flag fails with EPERM;
  ``clone3`` (whose flags cannot be inspected) fails with ENOSYS so libc falls back to ``clone``;
  ``ioctl(TIOCSTI)`` fails with EPERM.

This is a deny-list on top of namespaces, rlimits and an unprivileged uid; it narrows the kernel
surface but is not an allow-list and does not stop every possible kernel exploit.
"""
from __future__ import annotations

import os
import struct
import tempfile
from contextlib import contextmanager

AUDIT_ARCH_X86_64 = 0xC000003E
AUDIT_ARCH_AARCH64 = 0xC00000B7
RET_KILL_PROCESS = 0x80000000
RET_ALLOW = 0x7FFF0000
RET_ERRNO = 0x00050000
EPERM, ENOSYS = 1, 38
AF_UNIX = 1
TIOCSTI = 0x5412
# CLONE_NEWNS, NEWUTS, NEWIPC, NEWUSER, NEWPID, NEWNET, NEWCGROUP, NEWTIME
CLONE_NAMESPACES = (0x00020000 | 0x04000000 | 0x08000000 | 0x10000000 | 0x20000000
                    | 0x40000000 | 0x02000000 | 0x00000080)

DENIED = (
    "ptrace", "mount", "umount2", "pivot_root", "chroot", "unshare", "setns", "keyctl", "add_key",
    "request_key", "bpf", "perf_event_open", "userfaultfd", "kexec_load", "kexec_file_load",
    "init_module", "finit_module", "delete_module", "reboot", "swapon", "swapoff", "personality",
    "io_uring_setup", "io_uring_enter", "io_uring_register", "process_vm_readv",
    "process_vm_writev", "open_by_handle_at", "name_to_handle_at", "acct", "settimeofday",
    "quotactl", "syslog", "vhangup", "kcmp", "pidfd_getfd", "open_tree", "move_mount", "fsopen",
    "fsconfig", "fsmount", "fspick", "mount_setattr", "lookup_dcookie",
)
SYSCALLS = {
    "x86_64": {
        "ptrace": 101, "mount": 165, "umount2": 166, "pivot_root": 155, "chroot": 161,
        "unshare": 272, "setns": 308, "keyctl": 250, "add_key": 248, "request_key": 249,
        "bpf": 321, "perf_event_open": 298, "userfaultfd": 323, "kexec_load": 246,
        "kexec_file_load": 320, "init_module": 175, "finit_module": 313, "delete_module": 176,
        "reboot": 169, "swapon": 167, "swapoff": 168, "personality": 135, "io_uring_setup": 425,
        "io_uring_enter": 426, "io_uring_register": 427, "process_vm_readv": 310,
        "process_vm_writev": 311, "open_by_handle_at": 304, "name_to_handle_at": 303,
        "acct": 163, "settimeofday": 164, "quotactl": 179, "syslog": 103, "vhangup": 153,
        "kcmp": 312, "pidfd_getfd": 438, "open_tree": 428, "move_mount": 429, "fsopen": 430,
        "fsconfig": 431, "fsmount": 432, "fspick": 433, "mount_setattr": 442,
        "lookup_dcookie": 212, "socket": 41, "clone": 56, "clone3": 435, "ioctl": 16,
        "iopl": 172, "ioperm": 173, "uselib": 134,
    },
    "aarch64": {
        "ptrace": 117, "mount": 40, "umount2": 39, "pivot_root": 41, "chroot": 51,
        "unshare": 97, "setns": 268, "keyctl": 219, "add_key": 217, "request_key": 218,
        "bpf": 280, "perf_event_open": 241, "userfaultfd": 282, "kexec_load": 104,
        "kexec_file_load": 294, "init_module": 105, "finit_module": 273, "delete_module": 106,
        "reboot": 142, "swapon": 224, "swapoff": 225, "personality": 92, "io_uring_setup": 425,
        "io_uring_enter": 426, "io_uring_register": 427, "process_vm_readv": 270,
        "process_vm_writev": 271, "open_by_handle_at": 265, "name_to_handle_at": 264,
        "acct": 89, "settimeofday": 170, "quotactl": 60, "syslog": 116, "vhangup": 58,
        "kcmp": 272, "pidfd_getfd": 438, "open_tree": 428, "move_mount": 429, "fsopen": 430,
        "fsconfig": 431, "fsmount": 432, "fspick": 433, "mount_setattr": 442,
        "lookup_dcookie": 18, "socket": 198, "clone": 220, "clone3": 435, "ioctl": 29,
    },
}
_EXTRA = {"x86_64": ("iopl", "ioperm", "uselib"), "aarch64": ()}

_LD_ABS_W, _JEQ, _JGE, _JSET, _RET = 0x20, 0x15, 0x35, 0x45, 0x06
_NR, _ARCH, _ARG0, _ARG1 = 0, 4, 16, 24  # struct seccomp_data offsets (low word, little endian)


def _assemble(program: list) -> bytes:
    labels, flat = {}, []
    for item in program:
        if isinstance(item, str):
            labels[item] = len(flat)
        else:
            flat.append(item)
    out = []
    for pc, (code, k, jt, jf) in enumerate(flat):
        offsets = []
        for target in (jt, jf):
            if isinstance(target, str):
                target = labels[target] - pc - 1
            if not 0 <= target <= 255:
                raise ValueError("BPF jump out of range")
            offsets.append(target)
        out.append(struct.pack("=HBBI", code, offsets[0], offsets[1], k))
    return b"".join(out)


def build_filter() -> bytes:
    """Return the filter as a ``struct sock_filter`` array (native byte order)."""
    program = [
        (_LD_ABS_W, _ARCH, 0, 0),
        (_JEQ, AUDIT_ARCH_X86_64, "x86_64", 0),
        (_JEQ, AUDIT_ARCH_AARCH64, "aarch64", 0),
        (_RET, RET_KILL_PROCESS, 0, 0),
    ]
    for arch in ("x86_64", "aarch64"):
        table = SYSCALLS[arch]
        program += [arch, (_LD_ABS_W, _NR, 0, 0)]
        if arch == "x86_64":
            program.append((_JGE, 0x40000000, "kill", 0))  # x32 ABI
        for name in DENIED + _EXTRA[arch]:
            program.append((_JEQ, table[name], "eperm", 0))
        program += [(_JEQ, table["socket"], "socket", 0), (_JEQ, table["clone"], "clone", 0),
                    (_JEQ, table["clone3"], "enosys", 0), (_JEQ, table["ioctl"], "ioctl", 0),
                    (_RET, RET_ALLOW, 0, 0)]
    program += [
        "socket", (_LD_ABS_W, _ARG0, 0, 0), (_JEQ, AF_UNIX, "allow", "eperm"),
        "clone", (_LD_ABS_W, _ARG0, 0, 0), (_JSET, CLONE_NAMESPACES, "eperm", "allow"),
        "ioctl", (_LD_ABS_W, _ARG1, 0, 0), (_JEQ, TIOCSTI, "eperm", "allow"),
        "allow", (_RET, RET_ALLOW, 0, 0),
        "eperm", (_RET, RET_ERRNO | EPERM, 0, 0),
        "enosys", (_RET, RET_ERRNO | ENOSYS, 0, 0),
        "kill", (_RET, RET_KILL_PROCESS, 0, 0),
    ]
    return _assemble(program)


@contextmanager
def filter_fd():
    """Yield a readable fd holding the compiled filter, for ``bwrap --seccomp FD`` + ``pass_fds``.

    Raises OSError if the filter cannot be prepared; callers must treat that as isolation
    unavailable (fail closed), never run without it.
    """
    try:
        data = build_filter()
    except (ValueError, KeyError, struct.error) as error:
        raise OSError(f"seccomp filter unavailable: {error}") from error
    with tempfile.TemporaryFile() as stream:
        stream.write(data)
        stream.flush()
        fd = os.dup(stream.fileno())
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            yield fd
        finally:
            os.close(fd)
