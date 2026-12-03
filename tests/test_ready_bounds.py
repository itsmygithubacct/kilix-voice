"""Bounds of an announced request, served by the daemon's real accept loop.

From the independent 15b review (lanes/15ab/REVIEW-15b-opus-20261203.md): each
test here failed on e8aa197. The live tests drive the real Daemon._accept_one
(as tests/test_daemon_descriptors does), with only _dispatch replaced by a
recorder, so every byte the daemon reads goes through its own read path.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import shutil
import socket
import struct
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_loader(
    "kilix_voiced_ready_bounds", importlib.machinery.SourceFileLoader(
        "kilix_voiced_ready_bounds", os.path.join(ROOT, "kilix-voiced")))
voiced = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(voiced)

from voicelib import audiofd, handshake, protocol  # noqa: E402

# What FreeBSD 15.1 reports for SO_RCVBUF on an accepted local SOCK_SEQPACKET
# connection (net.local.seqpacket.recvspace).
FREEBSD_RECEIVE_SPACE = 65536


def packet_of(size: int) -> bytes:
    """A valid status request whose encoded frame is exactly ``size`` bytes."""
    base = len(protocol.encode({"op": "status", "id": "r", "pad": ""}))
    packet = protocol.encode({"op": "status", "id": "r", "pad": "x" * (size - base)})
    assert len(packet) == size, len(packet)
    return packet


class ServedByTheRealAcceptLoop(unittest.TestCase):
    def setUp(self) -> None:
        self.session = os.path.realpath(tempfile.mkdtemp(prefix="kv-bounds-", dir="/tmp"))
        self.addCleanup(shutil.rmtree, self.session, True)
        self.path = os.path.join(self.session, "c.sock")
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.addCleanup(self.listener.close)
        self.listener.bind(self.path)
        self.listener.listen(4)
        self.listener.setblocking(False)
        self.dispatched: list[tuple[int, int, bool]] = []
        d = object.__new__(voiced.Daemon)
        d._socket = self.listener
        d._session_dir = self.session
        d._stopping = threading.Event()
        d._lock = threading.RLock()
        d._speech = None
        d._player = None
        d._arbiter = mock.Mock()
        d._touch = lambda: None
        d._warn = lambda *a, **k: None
        d._debug = lambda *a, **k: None

        def dispatch(raw, fds=(), truncated=False):
            self.dispatched.append((len(raw), len(fds), truncated))
            return protocol.reply_ok("r")
        d._dispatch = dispatch
        self.daemon = d

    def connect(self) -> socket.socket:
        client = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.addCleanup(client.close)
        client.settimeout(30)
        client.connect(self.path)
        return client

    def serve_one(self) -> float:
        started = time.monotonic()
        self.daemon._accept_one()
        return time.monotonic() - started

    def test_a_current_client_can_send_a_request_of_exactly_64_KiB_where_records_are_cut(self):
        packet = packet_of(protocol.UNAIDED_RECORD_BYTES)
        # Whatever a current client decides about this size, the daemon must accept it.
        announce = handshake.needs_announcement(packet)
        real_space = handshake.receive_space
        calls = []

        def freebsd_space(conn):
            # The first look is the one _answer takes before its first read: what
            # FreeBSD reports for a fresh accepted connection. Later looks
            # (make_room) see the real socket.
            calls.append(1)
            return FREEBSD_RECEIVE_SPACE if len(calls) == 1 else real_space(conn)

        result = {}
        connected = threading.Event()

        def client_side():
            client = self.connect()
            connected.set()
            try:
                if announce and not handshake.announce(client, len(packet), "r"):
                    result["reply"] = "older daemon"
                    return
                self.assertEqual(client.send(packet), len(packet))
                result["reply"] = protocol.decode(client.recv(1 << 20))
            except Exception as error:      # surfaced below
                result["reply"] = repr(error)

        sender = threading.Thread(target=client_side, daemon=True)
        sender.start()
        self.assertTrue(connected.wait(10))
        # The record arrives whole (it fits a 64 KiB receive space exactly), but the
        # daemon sees FreeBSD's receive space and cannot tell it from a cut one.
        with mock.patch.object(voiced.handshake, "receive_space", side_effect=freebsd_space):
            self.serve_one()
        sender.join(30)
        reply = result.get("reply")
        self.assertIsInstance(reply, dict, reply)
        self.assertTrue(reply["ok"], f"a current client's {len(packet)}-byte request, "
                        f"neither announceable nor accepted unannounced: {reply}")

    def test_an_announced_request_is_read_within_one_request_timeout(self):
        packet = packet_of(150_000)
        parts = 5
        gap = voiced.REQUEST_TIMEOUT_S * 0.6
        connected = threading.Event()
        replies = []

        def client_side():
            client = self.connect()
            connected.set()
            if not handshake.announce(client, len(packet), "r"):
                return
            step = len(packet) // parts + 1
            try:
                for start in range(0, len(packet), step):
                    client.send(packet[start:start + step])
                    time.sleep(gap)
            except OSError:
                pass                # the daemon gave up on the body and hung up
            try:
                replies.append(protocol.decode(client.recv(1 << 20)))
            except (OSError, ValueError):
                pass

        sender = threading.Thread(target=client_side, daemon=True)
        sender.start()
        self.assertTrue(connected.wait(10))
        took = self.serve_one()
        sender.join(30)
        # The accept loop answers one connection at a time (_accept_one runs inline),
        # so this is how long every other client -- a `stop`, a `status` -- waited.
        self.assertLessEqual(
            took, voiced.REQUEST_TIMEOUT_S + 1.0,
            f"one same-uid connection held the serve loop for {took:.1f} s "
            f"(REQUEST_TIMEOUT_S = {voiced.REQUEST_TIMEOUT_S}); dispatched: {self.dispatched}")
        self.assertEqual(self.dispatched, [])
        if replies:     # refused, never served, when the peer is still there to hear it
            self.assertEqual(replies[0]["code"], protocol.ERR_MALFORMED, replies[0])

    def test_a_short_body_without_eof_is_refused_when_its_time_is_up(self):
        packet = packet_of(150_000)
        connected = threading.Event()
        replies = []

        def client_side():
            client = self.connect()
            connected.set()
            if not handshake.announce(client, len(packet), "r"):
                return
            client.send(packet[:1000])          # and then nothing, connection open
            try:
                replies.append(protocol.decode(client.recv(1 << 20)))
            except (OSError, ValueError) as error:
                replies.append(repr(error))

        sender = threading.Thread(target=client_side, daemon=True)
        sender.start()
        self.assertTrue(connected.wait(10))
        self.serve_one()
        sender.join(30)
        self.assertEqual(self.dispatched, [])
        self.assertIsInstance(replies[0], dict, replies)
        self.assertEqual(replies[0]["code"], protocol.ERR_MALFORMED, replies[0])

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux keeps the three records apart")
    def test_one_request_never_holds_more_than_MAX_INBOUND_FDS_descriptors(self):
        packet = packet_of(150_000)
        connected = threading.Event()
        opened: list[int] = []

        def client_side():
            client = self.connect()
            connected.set()
            if not handshake.announce(client, len(packet), "r"):
                return
            third = len(packet) // 3 + 1
            for start in range(0, len(packet), third):
                fds = [os.open(os.devnull, os.O_RDONLY) for _ in range(audiofd.MAX_INBOUND_FDS)]
                opened.extend(fds)
                client.sendmsg([packet[start:start + third]], [(
                    socket.SOL_SOCKET, socket.SCM_RIGHTS,
                    struct.pack(f"{len(fds)}i", *fds))])
            try:
                client.recv(1 << 20)
            except OSError:
                pass

        sender = threading.Thread(target=client_side, daemon=True)
        sender.start()
        self.assertTrue(connected.wait(10))
        self.serve_one()
        sender.join(30)
        for fd in opened:
            os.close(fd)
        self.assertEqual(len(self.dispatched), 1, self.dispatched)
        _size, held, truncated = self.dispatched[0]
        self.assertLessEqual(held, audiofd.MAX_INBOUND_FDS, self.dispatched)
        self.assertTrue(truncated, "descriptors past the cap were dropped without saying so")



class _ScriptedSocket(socket.socket):
    """A real socket object whose recvmsg replays scripted (data, descriptors) reads."""

    def __init__(self, reads):
        super().__init__(socket.AF_UNIX, socket.SOCK_STREAM)
        self.reads = list(reads)

    def recvmsg(self, size, ancillary_size=0, flags=0):
        data, fds = self.reads.pop(0)
        ancillary = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, struct.pack(f"{len(fds)}i", *fds))] if fds else []
        return data, ancillary, 0, None


class DescriptorCapAcrossReads(unittest.TestCase):
    def test_the_cap_holds_for_the_connection_and_extras_are_closed_at_once(self):
        # Kernel-independent: FreeBSD merges the live test's records into one read.
        cap = audiofd.MAX_INBOUND_FDS
        batches = [[os.open(os.devnull, os.O_RDONLY) for _ in range(cap)] for _ in range(3)]
        conn = _ScriptedSocket([(b"part", batch) for batch in batches])
        self.addCleanup(conn.close)
        inbound = voiced._ReceivingConnection(conn, cap)
        self.addCleanup(inbound.close_descriptors)
        for _ in batches:
            self.assertEqual(inbound.recv(16), b"part")
        self.assertEqual(inbound.fds, batches[0])
        self.assertTrue(inbound.truncated)
        for fd in batches[1] + batches[2]:
            with self.assertRaises(OSError, msg=f"descriptor {fd} past the cap was kept open"):
                os.fstat(fd)

class SkipGuard(unittest.TestCase):
    def test_daemon_tests_skip_where_peer_credentials_are_unsupported(self):
        path = os.path.join(ROOT, "tests", "test_daemon.py")
        spec = importlib.util.spec_from_file_location("test_daemon_skip_guard", path)
        module = importlib.util.module_from_spec(spec)
        with mock.patch("voicelib.peercred.supported", return_value=False):
            spec.loader.exec_module(module)
        self.assertTrue(
            getattr(module.DaemonTestCase, "__unittest_skip__", False),
            "DaemonTestCase is not skipped without peer credentials")
        self.assertFalse(hasattr(module._seqpacket_merges_writes, "__unittest_skip__"),
                         "the skip guard decorates a helper instead of the class")


if __name__ == "__main__":
    unittest.main()
