"""Protocol 1.3 `ready`: requests larger than one unaided record (DESIGN.md)."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import os
import pathlib
import shutil
import socket
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from tests.livedaemon import LiveDaemonTestCase, MAX_REPLY_BYTES, REPLY_TIMEOUT_S
from voicelib import handshake, protocol

ROOT = pathlib.Path(__file__).resolve().parent.parent


def large_status(size: int = 150_000) -> bytes:
    """A valid request well over one unaided record: status with a dropped field."""
    packet = protocol.encode({"op": "status", "id": "big", "pad": "x" * size})
    assert len(packet) > protocol.UNAIDED_RECORD_BYTES
    return packet


def load_tts():
    loader = importlib.machinery.SourceFileLoader("kilix_tts_handshake_test",
                                                  str(ROOT / "kilix-tts"))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    sys.modules[loader.name] = module
    loader.exec_module(module)
    return module


class LiveHandshake(LiveDaemonTestCase):
    def connect(self) -> socket.socket:
        client = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        client.settimeout(REPLY_TIMEOUT_S)
        client.connect(self.control)
        return client

    def test_an_announced_large_request_arrives_whole(self):
        packet = large_status()
        with self.connect() as client:
            self.assertTrue(handshake.announce(client, len(packet), "big"),
                            self.log_tail())
            self.assertEqual(client.send(packet), len(packet))
            reply = protocol.decode(client.recv(MAX_REPLY_BYTES))
        self.assertTrue(reply["ok"], reply)
        self.assertEqual(reply["id"], "big")
        self.assert_still_serving()

    def test_an_announced_request_is_read_to_its_announced_size_in_parts(self):
        # FreeBSD keeps no record boundaries, so the announced request can
        # arrive over several reads. Sent here in two writes with a pause, as
        # two records on Linux and as two partial reads on FreeBSD; either
        # way the daemon must read up to the announced size, not one recv.
        packet = large_status()
        half = len(packet) // 2
        with self.connect() as client:
            self.assertTrue(handshake.announce(client, len(packet), "big"), self.log_tail())
            self.assertEqual(client.send(packet[:half]), half)
            time.sleep(0.3)
            self.assertEqual(client.send(packet[half:]), len(packet) - half)
            reply = protocol.decode(client.recv(MAX_REPLY_BYTES))
        self.assertTrue(reply["ok"], reply)
        self.assertEqual(reply["id"], "big")
        self.assert_still_serving()

    def test_an_announced_request_of_another_size_is_refused_unread(self):
        packet = large_status()
        for label, body, stop_writing in (("short", packet[:-10], True),
                                          ("long", packet + b" " * 10, False)):
            with self.subTest(body=label), self.connect() as client:
                self.assertTrue(handshake.announce(client, len(packet), "big"))
                client.send(body)
                if stop_writing:
                    client.shutdown(socket.SHUT_WR)
                reply = protocol.decode(client.recv(MAX_REPLY_BYTES))
                self.assertFalse(reply["ok"], reply)
                self.assertEqual(reply["code"], protocol.ERR_MALFORMED, reply)
                self.assertIn("announced", reply["error"])
        self.assert_still_serving()

    def test_ready_reply_names_the_limit(self):
        with self.connect() as client:
            client.send(protocol.encode(protocol.ready_request("r", 100_000)))
            reply = protocol.decode(client.recv(MAX_REPLY_BYTES))
        self.assertEqual(reply, {"ok": True, "id": "r", "ready": True,
                                 "max_request_bytes": protocol.MAX_REQUEST_BYTES})

    def test_an_unannounced_large_request_is_served_whole_or_refused_never_cut(self):
        packet = large_status()
        with self.connect() as client:
            sent = client.send(packet)
            reply = protocol.decode(client.recv(MAX_REPLY_BYTES))
        if sent == len(packet):
            # Linux: the record arrives whole, as it always did.
            self.assertTrue(reply["ok"], reply)
        else:
            # FreeBSD: the record was cut to the receive space; never parsed.
            self.assertEqual(reply["code"], protocol.ERR_TOO_LARGE, reply)
            self.assertIn("ready handshake", reply["error"])
        self.assert_still_serving()

    def test_small_requests_need_no_handshake(self):
        self.assertTrue(self.request({"op": "status", "pad": "x" * 60_000})["ok"])

    def test_ready_sizes_outside_the_window_are_refused(self):
        for size, code in ((100, protocol.ERR_MALFORMED),
                           (protocol.MAX_REQUEST_BYTES + 1, protocol.ERR_TOO_LARGE)):
            with self.subTest(size=size), self.connect() as client:
                client.send(json.dumps({"op": "ready", "id": "r", "bytes": size}).encode() + b"\n")
                reply = protocol.decode(client.recv(MAX_REPLY_BYTES))
                self.assertFalse(reply["ok"])
                self.assertEqual(reply["code"], code, reply)
        self.assert_still_serving()

    def test_a_ready_record_too_big_to_be_a_handshake_is_an_unknown_op(self):
        # A handshake is one small first record; anything else is a request.
        reply = self.request({"op": "ready", "id": "r", "bytes": 100_000,
                              "pad": "x" * 2000})
        self.assertEqual(reply["code"], protocol.ERR_UNSUPPORTED, reply)

    def test_kilix_tts_control_sends_a_large_request_through_the_handshake(self):
        tts = load_tts()
        with mock.patch.object(tts.paths, "control_socket", return_value=self.control):
            reply = tts.control({"op": "status", "id": "kilix-tts", "pad": "y" * 150_000})
        self.assertTrue(reply["ok"], reply)


class OlderDaemon(threading.Thread):
    """A minor-2 daemon: `ready` is an unknown op; one record per connection."""

    def __init__(self, path: str) -> None:
        super().__init__(daemon=True)
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.server.bind(path)
        self.server.listen(4)
        self.records: list[bytes] = []

    def run(self) -> None:
        for _ in range(2):
            conn, _ = self.server.accept()
            with conn:
                raw = conn.recv(protocol.MAX_REQUEST_BYTES + 1)
                self.records.append(raw)
                message = json.loads(raw)
                if message.get("op") == "ready":
                    reply = protocol.reply_error("unknown op 'ready'.", protocol.ERR_UNSUPPORTED)
                else:
                    reply = protocol.reply_ok(message.get("id", ""))
                conn.send(protocol.encode_reply(reply))


class ClientAgainstAnOlderDaemon(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="kv-old-", dir="/tmp")
        self.addCleanup(shutil.rmtree, self.root, True)
        self.path = os.path.join(self.root, "c.sock")

    def test_announce_reports_an_older_daemon(self):
        left, right = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        with left, right:
            right.send(protocol.encode_reply(
                protocol.reply_error("unknown op 'ready'.", protocol.ERR_UNSUPPORTED)))
            self.assertFalse(handshake.announce(left, 100_000, "x"))
            self.assertEqual(json.loads(right.recv(4096))["op"], "ready")

    def test_announce_surfaces_any_other_refusal(self):
        left, right = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        with left, right:
            right.send(protocol.encode_reply(
                protocol.reply_error("no room", protocol.ERR_UNAVAILABLE)))
            with self.assertRaises(handshake.HandshakeError):
                handshake.announce(left, 100_000, "x")

    @unittest.skipUnless(sys.platform.startswith("linux"),
                         "an older daemon only ever served Linux")
    def test_kilix_tts_falls_back_to_one_unannounced_record(self):
        server = OlderDaemon(self.path)
        server.start()
        tts = load_tts()
        with mock.patch.object(tts.paths, "control_socket", return_value=self.path):
            reply = tts.control({"op": "status", "id": "kilix-tts", "pad": "z" * 150_000})
        server.join(timeout=10)
        self.assertTrue(reply["ok"], reply)
        self.assertEqual([json.loads(r)["op"] for r in server.records], ["ready", "status"])
        self.assertGreater(len(server.records[1]), protocol.UNAIDED_RECORD_BYTES)


class Thresholds(unittest.TestCase):
    def test_records_from_the_unaided_size_up_are_announced(self):
        self.assertFalse(handshake.needs_announcement(b"x" * (protocol.UNAIDED_RECORD_BYTES - 1)))
        self.assertTrue(handshake.needs_announcement(b"x" * protocol.UNAIDED_RECORD_BYTES))

    def test_the_client_announces_every_record_the_daemon_could_take_for_cut(self):
        # A record that fills the receive space may have been cut. Where that space is
        # UNAIDED_RECORD_BYTES (FreeBSD), every size the daemon would refuse unannounced
        # must be one the client announces, and one validate_ready accepts.
        space = protocol.UNAIDED_RECORD_BYTES
        for size in (space - 1, space, space + 1):
            with self.subTest(size=size):
                cut = handshake.record_may_be_cut(size, space)
                self.assertEqual(handshake.needs_announcement(b"x" * size), cut)
                if cut:
                    self.assertEqual(protocol.validate_ready(
                        {"op": "ready", "id": "r", "bytes": size})["bytes"], size)

    def test_a_record_that_fills_the_receive_space_may_be_cut(self):
        self.assertTrue(handshake.record_may_be_cut(65536, 65536))
        self.assertFalse(handshake.record_may_be_cut(65535, 65536))
        self.assertFalse(handshake.record_may_be_cut(10**6, None))

    def test_receive_space_ignores_stand_ins(self):
        self.assertIsNone(handshake.receive_space(mock.Mock()))


if __name__ == "__main__":
    unittest.main()
