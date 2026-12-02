"""Who is on the other end of a local socket, as the kernel reports it.

The daemon serves exactly one user, and the uid the kernel attaches to a
connected AF_UNIX socket is the only fact that ties a request to a person
(DESIGN.md, "Sockets 0600, directories 0700, peer uid checked on every
accept"). Each platform names that fact differently:

- Linux: ``getsockopt(SOL_SOCKET, SO_PEERCRED)`` returns ``struct ucred``
  (pid, uid, gid).
- FreeBSD: ``getsockopt(SOL_LOCAL, LOCAL_PEERCRED)`` returns ``struct xucred``.
  Its ``cr_version`` must be ``XUCRED_VERSION`` (0); ``cr_uid`` is the peer's
  effective uid as of connect(2). FreeBSD 13 and later also fill ``cr_pid``.

Anything else is unsupported, and callers refuse to serve rather than guess.
Every unexpected answer (wrong length, wrong version) is an error, never a
default uid.
"""

from __future__ import annotations

import ctypes
import socket
import struct
import sys
from typing import NamedTuple


class PeerCredentialError(OSError):
    """The peer's credentials could not be read or did not make sense."""


class PeerCredentials(NamedTuple):
    uid: int
    pid: int | None      # None where the platform does not report one


_LINUX_UCRED = struct.Struct("iII")     # pid_t pid; uid_t uid; gid_t gid

# FreeBSD <sys/ucred.h>. SOL_LOCAL is 0 in <sys/un.h>; Python exposes
# LOCAL_PEERCRED but not SOL_LOCAL.
_SOL_LOCAL = 0
_XUCRED_VERSION = 0
_XU_NGROUPS = 16


class _XucredPid(ctypes.Union):
    _fields_ = [("_cr_unused1", ctypes.c_void_p), ("cr_pid", ctypes.c_int32)]


class _Xucred(ctypes.Structure):
    _fields_ = [("cr_version", ctypes.c_uint),
                ("cr_uid", ctypes.c_uint32),
                ("cr_ngroups", ctypes.c_short),
                ("cr_groups", ctypes.c_uint32 * _XU_NGROUPS),
                ("_cr", _XucredPid)]


def _platform() -> str | None:
    if sys.platform.startswith("linux") and hasattr(socket, "SO_PEERCRED"):
        return "linux"
    if sys.platform.startswith("freebsd") and hasattr(socket, "LOCAL_PEERCRED"):
        return "freebsd"
    return None


def supported() -> bool:
    """Return whether this platform can attribute a local socket to a uid."""
    return _platform() is not None


def mechanism() -> str:
    """Name the kernel interface in use, for messages: what a person can look up."""
    return {"linux": "SO_PEERCRED", "freebsd": "LOCAL_PEERCRED"}.get(
        _platform() or "", "none")


def parse_xucred(raw: bytes) -> PeerCredentials:
    """Return the credentials in a FreeBSD ``struct xucred`` reply."""
    size = ctypes.sizeof(_Xucred)
    if len(raw) != size:
        raise PeerCredentialError(
            f"LOCAL_PEERCRED returned {len(raw)} bytes; struct xucred is {size}")
    cred = _Xucred.from_buffer_copy(raw)
    if cred.cr_version != _XUCRED_VERSION:
        raise PeerCredentialError(
            f"LOCAL_PEERCRED returned xucred version {cred.cr_version}; "
            f"only version {_XUCRED_VERSION} is understood")
    pid = cred._cr.cr_pid
    return PeerCredentials(uid=cred.cr_uid, pid=pid if pid > 0 else None)


def parse_ucred(raw: bytes) -> PeerCredentials:
    """Return the credentials in a Linux ``struct ucred`` reply."""
    if len(raw) != _LINUX_UCRED.size:
        raise PeerCredentialError(
            f"SO_PEERCRED returned {len(raw)} bytes; struct ucred is "
            f"{_LINUX_UCRED.size}")
    pid, uid, _gid = _LINUX_UCRED.unpack(raw)
    return PeerCredentials(uid=uid, pid=pid if pid > 0 else None)


def peer_credentials(conn: socket.socket) -> PeerCredentials:
    """Return the uid (and pid, where reported) of the peer of ``conn``.

    Raises PeerCredentialError when the platform has no such interface or the
    kernel's answer is not one this module understands.
    """
    kind = _platform()
    if kind == "linux":
        try:
            raw = conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED,
                                  _LINUX_UCRED.size)
        except OSError as error:
            raise PeerCredentialError(error.errno, f"SO_PEERCRED: {error}") from error
        return parse_ucred(raw)
    if kind == "freebsd":
        try:
            raw = conn.getsockopt(_SOL_LOCAL, socket.LOCAL_PEERCRED,
                                  ctypes.sizeof(_Xucred))
        except OSError as error:
            raise PeerCredentialError(error.errno, f"LOCAL_PEERCRED: {error}") from error
        return parse_xucred(raw)
    raise PeerCredentialError(
        f"{sys.platform} offers neither SO_PEERCRED nor LOCAL_PEERCRED")
