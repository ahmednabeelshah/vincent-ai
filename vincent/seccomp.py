"""Pure-Python classic-BPF seccomp filters for the shared sandbox launcher (``bwrap --seccomp``).

Default policy: a DEFAULT-DENY ALLOW-LIST (``build_filter``). Only the syscalls CPython needs to start
``python3 -IBS``, import the stdlib, compute, use threads and write its result are allowed; everything
else fails with EPERM. The set was derived empirically (``strace -f`` of the worker and of the real
test suite) and from CPython's documented needs, for x86_64 and aarch64 (generic syscall table).

* foreign architectures (anything but x86_64 and aarch64, including the x32 ABI) kill the process;
* ``clone`` is allowed only without namespace flags, ``clone3`` (flags not inspectable) fails with
  ENOSYS so libc falls back to ``clone``; ``ioctl(TIOCSTI)`` fails; ``prctl`` is limited to
  PR_SET_NO_NEW_PRIVS / PR_SET_SECCOMP (which can only add restrictions);
* sockets of every family, ptrace, mount, namespaces, keyrings, bpf, perf, io_uring, personality,
  memfd, file creation/removal etc. are simply not on the list;
* ``execve``/``execveat`` must stay on the stage-1 list because Bubblewrap installs the filter and then
  execs the interpreter. The trusted worker therefore stacks a second filter (``exec_lock_prelude``)
  before any candidate code runs, making execve/execveat/fork/vfork fail, so candidates cannot exec
  other binaries. Stacked filters can only add restrictions.

``VINCENT_SECCOMP_MODE=denylist`` selects the previous deny-list filter (``build_denylist_filter``) as an
operator fallback only; the allow-list is the default and all real-sandbox tests run under it.
This narrows the kernel surface on top of namespaces, rlimits and an unprivileged uid; it does not
stop every possible kernel exploit through an allowed syscall.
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


def build_denylist_filter() -> bytes:
    """Legacy deny-list filter (operator fallback only, ``VINCENT_SECCOMP_MODE=denylist``)."""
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


# ----------------------------------------------------------------------------- allow-list (default)
PR_SET_NO_NEW_PRIVS, PR_SET_SECCOMP = 38, 22
CLONE_THREAD = 0x00010000
ALLOWED = (
    "read", "write", "openat", "close", "fstat", "newfstatat", "statx", "lseek", "mmap", "mprotect",
    "munmap", "mremap", "brk", "madvise", "mincore", "msync", "rt_sigaction", "rt_sigprocmask",
    "rt_sigreturn", "rt_sigpending", "rt_sigtimedwait", "rt_sigsuspend", "sigaltstack", "pread64",
    "pwrite64", "readv", "writev", "faccessat", "faccessat2", "readlinkat", "getdents64", "getcwd",
    "fcntl", "flock", "fsync", "fdatasync", "ftruncate", "fadvise64", "dup", "dup3", "pipe2",
    "futex", "set_robust_list", "get_robust_list", "set_tid_address", "rseq", "membarrier",
    "getrandom", "gettid", "getpid", "getppid", "getuid", "geteuid", "getgid", "getegid", "getgroups",
    "getresuid", "getresgid", "getpgid", "getsid", "prlimit64", "getrlimit", "getrusage", "times",
    "sysinfo", "uname", "umask", "statfs", "fstatfs", "getpriority", "getcpu", "sched_yield",
    "sched_getaffinity", "sched_getparam", "sched_getscheduler", "sched_get_priority_max",
    "sched_get_priority_min", "clock_gettime", "clock_getres", "clock_nanosleep", "nanosleep",
    "gettimeofday", "getitimer", "setitimer", "pselect6", "ppoll", "epoll_create1", "epoll_ctl",
    "epoll_pwait", "eventfd2", "wait4", "kill", "tgkill", "tkill", "exit", "exit_group",
    "restart_syscall", "close_range", "execve", "execveat",
)
ALLOWED_X86_ONLY = ("open", "stat", "lstat", "access", "readlink", "getdents", "poll", "select", "pipe",
                    "dup2", "alarm", "getpgrp", "arch_prctl", "time", "epoll_wait")
ALLOW_TABLE = {
    "x86_64": {
        "read": 0, "write": 1, "open": 2, "close": 3, "stat": 4, "fstat": 5, "lstat": 6, "poll": 7,
        "lseek": 8, "mmap": 9, "mprotect": 10, "munmap": 11, "brk": 12, "rt_sigaction": 13,
        "rt_sigprocmask": 14, "rt_sigreturn": 15, "pread64": 17, "pwrite64": 18, "readv": 19,
        "writev": 20, "access": 21, "pipe": 22, "select": 23, "sched_yield": 24, "mremap": 25,
        "msync": 26, "mincore": 27, "madvise": 28, "dup": 32, "dup2": 33, "nanosleep": 35,
        "getitimer": 36, "alarm": 37, "setitimer": 38, "getpid": 39, "execve": 59, "exit": 60,
        "wait4": 61, "kill": 62, "uname": 63, "fcntl": 72, "flock": 73, "fsync": 74, "fdatasync": 75,
        "ftruncate": 77, "getdents": 78, "getcwd": 79, "readlink": 89, "umask": 95,
        "gettimeofday": 96, "getrlimit": 97, "getrusage": 98, "sysinfo": 99, "times": 100,
        "getuid": 102, "getgid": 104, "geteuid": 107, "getegid": 108, "getppid": 110, "getpgrp": 111,
        "getgroups": 115, "getresuid": 118, "getresgid": 120, "getpgid": 121, "getsid": 124,
        "rt_sigpending": 127, "rt_sigtimedwait": 128, "rt_sigsuspend": 130, "sigaltstack": 131,
        "statfs": 137, "fstatfs": 138, "getpriority": 140, "sched_getparam": 143,
        "sched_getscheduler": 145, "sched_get_priority_max": 146, "sched_get_priority_min": 147,
        "prctl": 157, "arch_prctl": 158, "gettid": 186, "tkill": 200, "time": 201, "futex": 202,
        "sched_getaffinity": 204, "getdents64": 217, "set_tid_address": 218, "restart_syscall": 219,
        "fadvise64": 221, "clock_gettime": 228, "clock_getres": 229, "clock_nanosleep": 230,
        "exit_group": 231, "epoll_wait": 232, "epoll_ctl": 233, "tgkill": 234, "openat": 257,
        "newfstatat": 262, "readlinkat": 267, "faccessat": 269, "pselect6": 270, "ppoll": 271,
        "set_robust_list": 273, "get_robust_list": 274, "epoll_pwait": 281, "eventfd2": 290,
        "epoll_create1": 291, "dup3": 292, "pipe2": 293, "prlimit64": 302, "getcpu": 309,
        "getrandom": 318, "execveat": 322, "membarrier": 324, "statx": 332, "rseq": 334,
        "close_range": 436, "faccessat2": 439, "clone": 56, "clone3": 435, "ioctl": 16,
        "fork": 57, "vfork": 58,
    },
    "aarch64": {
        "getcwd": 17, "eventfd2": 19, "epoll_create1": 20, "epoll_ctl": 21, "epoll_pwait": 22,
        "dup": 23, "dup3": 24, "fcntl": 25, "ioctl": 29, "flock": 32, "statfs": 43, "fstatfs": 44,
        "ftruncate": 46, "faccessat": 48, "openat": 56, "close": 57, "pipe2": 59, "getdents64": 61,
        "lseek": 62, "read": 63, "write": 64, "readv": 65, "writev": 66, "pread64": 67,
        "pwrite64": 68, "pselect6": 72, "ppoll": 73, "readlinkat": 78, "newfstatat": 79, "fstat": 80,
        "fsync": 82, "fdatasync": 83, "exit": 93, "exit_group": 94, "set_tid_address": 96,
        "futex": 98, "set_robust_list": 99, "get_robust_list": 100, "nanosleep": 101,
        "getitimer": 102, "setitimer": 103, "clock_gettime": 113, "clock_getres": 114,
        "clock_nanosleep": 115, "sched_getscheduler": 120, "sched_getparam": 121,
        "sched_getaffinity": 123, "sched_yield": 124, "sched_get_priority_max": 125,
        "sched_get_priority_min": 126, "restart_syscall": 128, "kill": 129, "tkill": 130,
        "tgkill": 131, "sigaltstack": 132, "rt_sigsuspend": 133, "rt_sigaction": 134,
        "rt_sigprocmask": 135, "rt_sigpending": 136, "rt_sigtimedwait": 137, "rt_sigreturn": 139,
        "getpriority": 141, "getresuid": 148, "getresgid": 150, "times": 153, "getpgid": 155,
        "getsid": 156, "getgroups": 158, "uname": 160, "getrlimit": 163, "getrusage": 165,
        "umask": 166, "prctl": 167, "getcpu": 168, "gettimeofday": 169, "getpid": 172,
        "getppid": 173, "getuid": 174, "geteuid": 175, "getgid": 176, "getegid": 177, "gettid": 178,
        "sysinfo": 179, "brk": 214, "munmap": 215, "mremap": 216, "clone": 220, "execve": 221,
        "mmap": 222, "fadvise64": 223, "mprotect": 226, "msync": 227, "mincore": 232, "madvise": 233,
        "wait4": 260, "prlimit64": 261, "getrandom": 278, "execveat": 281, "membarrier": 283,
        "statx": 291, "rseq": 293, "clone3": 435, "close_range": 436, "faccessat2": 439,
    },
}


def build_filter() -> bytes:
    """Default-deny allow-list filter as a ``struct sock_filter`` array (native byte order)."""
    program = [
        (_LD_ABS_W, _ARCH, 0, 0),
        (_JEQ, AUDIT_ARCH_X86_64, "x86_64", 0),
        (_JEQ, AUDIT_ARCH_AARCH64, "aarch64", 0),
        (_RET, RET_KILL_PROCESS, 0, 0),
    ]
    for arch in ("x86_64", "aarch64"):
        table = ALLOW_TABLE[arch]
        names = ALLOWED + (ALLOWED_X86_ONLY if arch == "x86_64" else ())
        a = arch + "."
        program += [arch, (_LD_ABS_W, _NR, 0, 0)]
        if arch == "x86_64":
            program.append((_JGE, 0x40000000, a + "kill", 0))  # x32 ABI
        program += [(_JEQ, table[name], a + "allow", 0) for name in names]
        program += [
            (_JEQ, table["clone"], a + "clone", 0), (_JEQ, table["clone3"], a + "enosys", 0),
            (_JEQ, table["ioctl"], a + "ioctl", 0), (_JEQ, table["prctl"], a + "prctl", 0),
            (_RET, RET_ERRNO | EPERM, 0, 0),
            a + "clone", (_LD_ABS_W, _ARG0, 0, 0), (_JSET, CLONE_NAMESPACES, a + "eperm", a + "allow"),
            a + "ioctl", (_LD_ABS_W, _ARG1, 0, 0), (_JEQ, TIOCSTI, a + "eperm", a + "allow"),
            a + "prctl", (_LD_ABS_W, _ARG0, 0, 0), (_JEQ, PR_SET_SECCOMP, a + "allow", 0),
            (_JEQ, PR_SET_NO_NEW_PRIVS, a + "allow", a + "eperm"),
            a + "allow", (_RET, RET_ALLOW, 0, 0),
            a + "eperm", (_RET, RET_ERRNO | EPERM, 0, 0),
            a + "enosys", (_RET, RET_ERRNO | ENOSYS, 0, 0),
            a + "kill", (_RET, RET_KILL_PROCESS, 0, 0),
        ]
    return _assemble(program)


def build_exec_lock_filter() -> bytes:
    """Stage-2 filter stacked by the trusted worker before candidate code: no execve/execveat/fork/vfork."""
    program = [(_LD_ABS_W, _ARCH, 0, 0), (_JEQ, AUDIT_ARCH_X86_64, "x86_64", 0),
               (_JEQ, AUDIT_ARCH_AARCH64, "aarch64", 0), (_RET, RET_KILL_PROCESS, 0, 0)]
    for arch in ("x86_64", "aarch64"):
        table = ALLOW_TABLE[arch]
        program += [arch, (_LD_ABS_W, _NR, 0, 0)]
        program += [(_JEQ, table[name], "eperm", 0) for name in ("execve", "execveat", "fork", "vfork")
                    if name in table]
        program += [(_JEQ, table["clone"], "clone", 0), (_RET, RET_ALLOW, 0, 0)]
    # Threads only: a clone without CLONE_THREAD is a fork and fails (independent of RLIMIT_NPROC).
    program += ["clone", (_LD_ABS_W, _ARG0, 0, 0), (_JSET, CLONE_THREAD, "allow", "eperm"),
                "allow", (_RET, RET_ALLOW, 0, 0), "eperm", (_RET, RET_ERRNO | EPERM, 0, 0)]
    return _assemble(program)


def exec_lock_prelude() -> str:
    """Python source the trusted worker runs first: stacks ``build_exec_lock_filter`` via prctl, or exits 4
    with a ``seccomp-stage2:`` marker on stderr (callers treat that as isolation unavailable)."""
    data = build_exec_lock_filter()
    return (
        "import ctypes as _c, os as _o\n"
        f"_f = _c.create_string_buffer({data!r}, {len(data)})\n"
        "class _P(_c.Structure):\n    _fields_ = [('len', _c.c_ushort), ('filter', _c.c_void_p)]\n"
        f"_p = _P({len(data) // 8}, _c.addressof(_f))\n"
        "_l = _c.CDLL(None, use_errno=True)\n"
        f"if (_l.prctl({PR_SET_NO_NEW_PRIVS}, 1, 0, 0, 0) != 0\n"
        f"        or _l.prctl({PR_SET_SECCOMP}, 2, _c.byref(_p), 0, 0) != 0):\n"
        "    _o.write(2, b'seccomp-stage2: unavailable\\n')\n    _o._exit(4)\n"
        "del _c, _o, _f, _P, _p, _l\n"
    )


@contextmanager
def filter_fd():
    """Yield a readable fd holding the compiled filter, for ``bwrap --seccomp FD`` + ``pass_fds``.

    Raises OSError if the filter cannot be prepared; callers must treat that as isolation
    unavailable (fail closed), never run without it.
    """
    try:
        data = build_denylist_filter() if os.environ.get("VINCENT_SECCOMP_MODE") == "denylist" else build_filter()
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
