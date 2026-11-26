"""Who holds the SQLite write lock on state.db right now (Linux ``/proc/locks``, macOS ``F_GETLK``).

The "database is locked for over Ns" failure names the victim but not the holder, and the
open-descriptor scan (``holders``) cannot tell a reader from the one writer: every
Hermes process has the DB open. SQLite's unix VFS takes ``fcntl`` byte-range locks whose offsets
encode the lock kind, and the kernel exports them with the owning pid, so the holder can be named
at the moment the deadline passes.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

logger = logging.getLogger("hermes_state_lockowners")

# sqlite/src/os_unix.c: UNIX_SHM_BASE = (22 + SQLITE_SHM_NLOCK) * 4 = 120; WAL lock i sits at BASE + i.
_SHM_LOCK_NAMES = {
    120: "WAL write",
    121: "WAL checkpoint",
    122: "WAL recover",
    128: "shm dead-man switch",
}
# Rollback-journal / exclusive locks on the main file live in the pending-byte page (1 GiB).
_PENDING_BYTE = 0x40000000
_MAIN_LOCK_NAMES = {
    _PENDING_BYTE: "PENDING",
    _PENDING_BYTE + 1: "RESERVED",
}
_ROLLBACK_READER = "(reader, rollback journal)"


def _describe_range(sidecar: str, start: int, end: int) -> str:
    if sidecar == "-shm":
        if start in _SHM_LOCK_NAMES and end == start:
            return _SHM_LOCK_NAMES[start]
        if 123 <= start <= 127 and end == start:
            return f"WAL read slot {start - 123}"
        return f"shm bytes {start}-{end}"
    if start == end and start in _MAIN_LOCK_NAMES:
        return _MAIN_LOCK_NAMES[start]
    if start == _PENDING_BYTE + 2:
        return "SHARED range"
    return f"db bytes {start}-{end}"


def parse_proc_locks(
    text: str, inodes: dict[tuple[int, int], str], rollback: bool = False
) -> list[tuple[int, str, str]]:
    """``(pid, lock kind, sidecar)`` for every WRITE lock on one of ``inodes``.

    ``inodes`` maps ``(st_dev, st_ino)`` to ``""`` (main file), ``"-wal"`` or ``"-shm"``. Read locks
    are dropped: they never block a writer in WAL mode. In a ``rollback``-journal database a reader's
    SHARED lock on the main file does keep writers out, so that one is kept. An OFD lock is reported
    with pid ``-1`` (the kernel does not export its owner).
    """
    found: list[tuple[int, str, str]] = []
    for line in text.splitlines():
        fields = line.split()
        # "N: POSIX ADVISORY WRITE <pid> MAJ:MIN:INO <start> <end|EOF>"; a blocked waiter is "N: -> POSIX ...".
        if len(fields) < 8 or fields[1] == "->":
            continue
        _, _kind, _cls, access, pid_s, ident, start_s, end_s = fields[:8]
        if access != "WRITE" and not (rollback and access == "READ" and start_s == str(_PENDING_BYTE + 2)):
            continue
        try:
            major_s, minor_s, ino_s = ident.split(":")
            dev = os.makedev(int(major_s, 16), int(minor_s, 16))
            key = (dev, int(ino_s))
            pid = int(pid_s)
            start = int(start_s)
            end = start if end_s == "EOF" else int(end_s)
        except ValueError:
            continue
        sidecar = inodes.get(key)
        if sidecar is None:
            continue
        kind = _describe_range(sidecar, start, end)
        if access == "READ":
            if sidecar:
                continue
            kind = f"{kind} {_ROLLBACK_READER}"
        found.append((pid, kind, sidecar))
    return found


# macOS exports no lock table, but F_GETLK on a byte names the pid whose lock conflicts with a write
# lock there. It runs in a child: closing a descriptor drops every POSIX lock the closing process
# holds on that file, so probing from a process with state.db open would release its own SQLite locks.
# Darwin ``struct flock`` is ``off_t l_start, off_t l_len, pid_t l_pid, short l_type, short l_whence``.
# Without a -shm file the database is in rollback-journal mode, where a reader's SHARED lock also
# keeps a writer out, so a read lock on the SHARED range is reported there too.
_DARWIN_PROBE = """
import fcntl, os, struct, sys
base, fmt = sys.argv[1], "qqihh"
rollback = not os.path.exists(base + "-shm")
for sidecar, offsets in (("", (0x40000000, 0x40000001, 0x40000002)), ("-shm", range(120, 129))):
    try:
        fd = os.open(base + sidecar, os.O_RDWR)
    except OSError:
        continue
    for start in offsets:
        req = struct.pack(fmt, start, 1, 0, fcntl.F_WRLCK, os.SEEK_SET)
        _s, _l, pid, kind, _w = struct.unpack(fmt, fcntl.fcntl(fd, fcntl.F_GETLK, req))
        reader = rollback and not sidecar and start == 0x40000002 and kind == fcntl.F_RDLCK
        if kind == fcntl.F_WRLCK or reader:
            print(pid, sidecar or "main", start, "read" if reader else "write")
"""


def _darwin_write_locks(base: str) -> list[tuple[int, str, str]]:
    try:
        out = subprocess.run(
            [sys.executable, "-I", "-c", _DARWIN_PROBE, base], capture_output=True, text=True, timeout=30, check=False
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    held: list[tuple[int, str, str]] = []
    for line in out.splitlines():
        pid_s, sidecar, start_s, access = line.split()
        sidecar = "" if sidecar == "main" else sidecar
        start = int(start_s)
        kind = _describe_range(sidecar, start, start)
        held.append((int(pid_s), f"{kind} {_ROLLBACK_READER}" if access == "read" else kind, sidecar))
    return held


def state_db_write_lock_holders(db_path) -> list[str]:
    """Operator-facing lines naming the processes that hold a write-class lock on ``db_path``.

    Empty when nothing is held or the platform exports no lock owners (neither Linux nor macOS).
    """
    base = os.path.realpath(os.fspath(db_path))
    if sys.platform == "darwin":
        return _holder_lines(base, _darwin_write_locks(base))
    if not sys.platform.startswith("linux"):
        return []
    inodes: dict[tuple[int, int], str] = {}
    for sidecar in ("", "-wal", "-shm"):
        try:
            st = os.stat(base + sidecar)
        except OSError:
            continue
        inodes[(st.st_dev, st.st_ino)] = sidecar
    # /proc/locks is host-wide and served over several read()s: lock churn in other processes
    # shifts it mid-read and can skip the holder. A skip rarely repeats, so union three passes.
    held: list[tuple[int, str, str]] = []
    for _ in range(3):
        try:
            with open("/proc/locks", encoding="ascii", errors="replace") as handle:
                text = handle.read()
        except OSError:
            return []
        rollback = "-shm" not in inodes.values()
        held.extend(entry for entry in parse_proc_locks(text, inodes, rollback) if entry not in held)
    return _holder_lines(base, held)


def _holder_lines(base: str, held: list[tuple[int, str, str]]) -> list[str]:
    from persistence.sqlite._state.holders import describe_holder_pid

    lines = []
    for pid, kind, sidecar in held:
        who = describe_holder_pid(pid) if pid > 0 else "OFD lock, owner pid not exported by the kernel"
        lines.append(f"{who} holds {kind} lock on {Path(base + sidecar).name}")
    return lines


def log_write_lock_holders(db_path, patience_s: float) -> None:
    """One WARNING naming the write-lock holders at the moment a writer gave up waiting."""
    holders = state_db_write_lock_holders(db_path)
    if holders:
        detail = " | ".join(holders)
    else:
        detail = "no write-class lock held at the deadline (the holder released just before it)"
    logger.warning(
        "state.db write lock unavailable for %.0fs (%s): %s", patience_s, Path(db_path).name, detail
    )
