"""The `ready` handshake: room for a request larger than one unaided record.

DESIGN.md, "Requests larger than one unaided record". In short:

- A request smaller than protocol.UNAIDED_RECORD_BYTES is sent as before: one
  record straight after connect(). Nothing here runs for it.
- One of that size or more (up to MAX_REQUEST_BYTES) is announced first. The client sends
  ``{"op": "ready", "bytes": N}``; the daemon raises SO_RCVBUF on the accepted
  socket (make_room) and answers ``{"ok": true, "ready": true}``; only then does
  the client send the request, on the same connection. The daemon reads exactly
  N bytes: FreeBSD keeps no record boundaries, so it may take several reads.
- A daemon older than minor 3 answers `ready` with the `unsupported` code and
  hangs up, as it does for any unknown op. announce() reports that as False and
  the caller sends the request on a new connection, the old way. Such daemons
  run only on Linux, where the large record arrives whole.
- A client older than minor 3 that sends a large record unannounced to a new
  daemon on a host that cuts records: the record arrives exactly as long as
  the receive buffer. The daemon refuses it (record_may_be_cut) rather than
  parsing a cut request.
"""

from __future__ import annotations

import socket

from . import protocol

# What the daemon asks for: the largest request it reads plus one byte (its
# own recv size) and room for the SCM_RIGHTS descriptors a request may carry.
ROOM_BYTES = protocol.MAX_REQUEST_BYTES + 1 + 4096


class HandshakeError(OSError):
    """The handshake could not be completed; the message says why."""


def receive_space(conn: socket.socket) -> int | None:
    """Return the accepted socket's receive buffer, before anything is read.

    On FreeBSD a SOCK_SEQPACKET record longer than this is cut to exactly this
    length; on Linux it is far above MAX_REQUEST_BYTES. None when ``conn``
    cannot say (a stand-in that is not a kernel socket).
    """
    try:
        value = conn.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)
    except (OSError, AttributeError, TypeError):
        return None
    return value if type(value) is int else None


def record_may_be_cut(length: int, space: int | None) -> bool:
    """Whether a record of ``length`` read through ``space`` bytes may be cut."""
    return space is not None and length >= space


def make_room(conn: socket.socket) -> int:
    """Raise SO_RCVBUF on an accepted connection so a full request fits.

    Returns the receive space the kernel granted. Raises HandshakeError when it
    granted less than a full request needs (FreeBSD caps it at
    kern.ipc.maxsockbuf), naming that limit.
    """
    try:
        if (receive_space(conn) or 0) < ROOM_BYTES:
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, ROOM_BYTES)
        granted = receive_space(conn) or 0
    except OSError as error:
        raise HandshakeError(
            error.errno, f"cannot raise the connection's receive buffer to "
            f"{ROOM_BYTES} bytes: {error.strerror or error}. On FreeBSD "
            "kern.ipc.maxsockbuf limits it.") from error
    if granted < ROOM_BYTES:
        raise HandshakeError(
            f"the kernel granted a {granted}-byte receive buffer, below the "
            f"{ROOM_BYTES} bytes a full request needs. On FreeBSD raise "
            "kern.ipc.maxsockbuf.")
    return granted


def needs_announcement(packet: bytes) -> bool:
    """Whether ``packet`` must be announced with `ready` before it is sent."""
    return len(packet) >= protocol.UNAIDED_RECORD_BYTES


def announce(endpoint: socket.socket, size: int, request_id: str = "",
             reply_bytes: int = protocol.MAX_REPLY_BYTES + 1) -> bool:
    """Ask the daemon on ``endpoint`` for room for a ``size``-byte request.

    True: the daemon is ready, send the request on this connection. False: the
    daemon predates the handshake (it answered `unsupported` and has closed
    this connection), so send the request on a new connection, unannounced.
    Any other answer raises HandshakeError carrying the daemon's own words.
    """
    endpoint.send(protocol.encode(protocol.ready_request(request_id, size)))
    raw = endpoint.recv(reply_bytes)
    if not raw:
        raise HandshakeError("kilix-voiced closed the connection instead of "
                             "answering the ready handshake.")
    try:
        reply = protocol.decode(raw)
    except protocol.ProtocolError as error:
        raise HandshakeError(f"kilix-voiced answered the ready handshake with "
                             f"something unreadable: {error}") from error
    if reply.get("ok") is True and reply.get("ready") is True:
        return True
    if reply.get("ok") is False and reply.get("code") == protocol.ERR_UNSUPPORTED:
        return False
    raise HandshakeError(f"kilix-voiced refused the ready handshake: "
                         f"{reply.get('error') or reply!r}")
