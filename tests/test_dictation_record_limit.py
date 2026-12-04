"""A dictation message larger than one local datagram, on a host that caps datagrams.

FreeBSD refuses a local datagram over net.local.dgram.maxdgram (8,192 bytes by
default) with EMSGSIZE, whatever buffer sizes either end sets, while a receiver
message may be up to MAX_REPLY_BYTES. Kilix's receivers were datagram sockets,
so on FreeBSD a final over 8 KiB was lost: _send took the EMSGSIZE as a
receiver that had gone, and the caller waited for its timeout. A partial over
8 KiB, which is meant to be droppable, ended the turn the same way.

Now an old datagram receiver is told why (a `too_large` terminal, before the
final settles), progress it cannot carry is dropped, and a seqpacket receiver,
which Kilix now creates, carries the whole message. The Linux tests model the
FreeBSD host with an endpoint that refuses records over 8,192 bytes as
FreeBSD's kernel does; the FreeBSD tests use real sockets.
"""
from __future__ import annotations

import errno
import importlib.machinery
import importlib.util
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_loader(
    "kilix_voiced_record_limit", importlib.machinery.SourceFileLoader(
        "kilix_voiced_record_limit", os.path.join(ROOT, "kilix-voiced")))
voiced = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(voiced)

from voicelib import protocol  # noqa: E402

FRAME = b"\x00" * 320
MAXDGRAM = 8192
FREEBSD = sys.platform.startswith("freebsd")
# About 4,000 words: 20 KB of transcript, more than two FreeBSD datagrams.
LONG = " ".join(f"w{n}" for n in range(4000))


class _Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


class _SmallDatagrams:
    """A connected datagram endpoint that refuses a record over 8,192 bytes, as FreeBSD's kernel does."""

    type = socket.SOCK_DGRAM

    def __init__(self):
        self.records = []
        self._timeout = 1.0

    def send(self, frame):
        if len(frame) > MAXDGRAM:
            raise OSError(errno.EMSGSIZE, os.strerror(errno.EMSGSIZE))
        self.records.append(bytes(frame))
        return len(frame)

    def gettimeout(self):
        return self._timeout

    def settimeout(self, value):
        self._timeout = value

    def close(self):
        pass

    def messages(self):
        return [json.loads(record) for record in self.records]


class RecordLimitTestCase(unittest.TestCase):

    def run_turn(self, receiver, *, partials=(), final="short words"):
        """Run one turn to `receiver` with the real _send: `partials` while it records, then `final`."""
        clock = _Clock()
        turn = voiced._DictationTurn("listen-1", receiver, deadline=clock() + 60, clock=clock)
        self.aborted = []
        d = object.__new__(voiced.Daemon)
        d._cfg = {"stt": {"engine": "vosk", "model_path": "/nonexistent",
                          "max_seconds": 120}, "vad": {"silence_ms": 900}}
        d._stopping = threading.Event()
        self.warnings = []
        d._warn = lambda text, *a, **k: self.warnings.append(text)
        d._debug = lambda *a, **k: None
        d._clear_dictation = lambda t: None
        d._touch = lambda: None
        d._require_capture_consent = lambda resolved=None: None
        d._abort_lost_receiver = lambda t: self.aborted.append(t.id)
        texts = list(partials)
        reads = []

        def read(*_a, **_k):
            reads.append(1)
            if len(reads) > len(texts):
                turn.stop.set()              # the user pressed stop
            return FRAME

        capture = mock.Mock(rate=16000, frame_bytes=320, overruns=0, error="")
        capture.read.side_effect = read
        engine = mock.Mock(supports_partials=bool(texts))
        engine.feed.side_effect = lambda frame: texts[len(reads) - 1] if len(reads) <= len(texts) else None
        engine.provisional.return_value = True
        engine.end_utterance.return_value = final
        with mock.patch.object(voiced.audio, "MicCapture", lambda cfg: capture), \
             mock.patch.object(voiced.stt_lib, "make_stt", lambda *a, **k: engine), \
             mock.patch.object(voiced, "Vad", lambda cfg: types.SimpleNamespace(
                 feed=lambda frame: "")):
            voiced.Daemon._run_dictation(d, turn)


class ModelledFreeBsdTests(RecordLimitTestCase):
    """The FreeBSD host modelled on any system: 8,192-byte datagrams."""

    def setUp(self):
        # create=True: before the fix the daemon had no such function, and
        # these tests must fail on their assertions there, not on the patch.
        patcher = mock.patch.object(voiced, "_host_datagram_limit",
                                    return_value=MAXDGRAM, create=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_a_final_over_one_datagram_is_refused_as_too_large(self):
        receiver = _SmallDatagrams()
        self.run_turn(receiver, final=LONG)
        messages = receiver.messages()
        self.assertEqual(len(messages), 1, messages)
        refusal = messages[0]
        self.assertNotIn("final", refusal)
        self.assertEqual(refusal["code"], protocol.ERR_TOO_LARGE)
        self.assertEqual(refusal["segment"], "listen-1")
        # The prose names the limit and the remedy.
        self.assertIn(str(MAXDGRAM), refusal["error"])
        self.assertIn("net.local.dgram.maxdgram", refusal["error"])
        self.assertIn("seqpacket", refusal["error"])
        self.assertIn("Update Kilix", refusal["error"])

    def test_a_final_within_one_datagram_is_delivered(self):  # control
        receiver = _SmallDatagrams()
        self.run_turn(receiver, final="short words")
        self.assertEqual([m.get("final") for m in receiver.messages()], ["short words"])

    def test_a_partial_over_one_datagram_is_dropped_and_the_turn_goes_on(self):
        receiver = _SmallDatagrams()
        self.run_turn(receiver, partials=("small start", LONG), final="short words")
        messages = receiver.messages()
        self.assertEqual(self.aborted, [])
        self.assertEqual([m.get("partial") for m in messages if "partial" in m], ["small start"])
        self.assertEqual(messages[-1].get("final"), "short words", messages)

    def test_a_seqpacket_receiver_has_no_datagram_limit(self):
        # Only a datagram receiver is held to the host's datagram size.
        receiver = _SmallDatagrams()
        receiver.type = socket.SOCK_SEQPACKET
        receiver.send = lambda frame: receiver.records.append(bytes(frame)) or len(frame)
        self.run_turn(receiver, final=LONG)
        self.assertEqual([m.get("final") for m in receiver.messages()], [LONG])


class UnreadLimitTests(RecordLimitTestCase):
    """A host whose limit the daemon did not read: the EMSGSIZE itself drops a partial."""

    def test_an_emsgsize_on_a_partial_drops_it_and_keeps_the_turn(self):
        with mock.patch.object(voiced, "_host_datagram_limit", return_value=None, create=True):
            receiver = _SmallDatagrams()
            self.run_turn(receiver, partials=(LONG,), final="short words")
        self.assertEqual(self.aborted, [])
        self.assertEqual([m.get("final") for m in receiver.messages()], ["short words"])


class RealSocketTests(RecordLimitTestCase):
    """Real receivers, connected by _connect_dictation as for a real turn."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(dir="/tmp")
        self.addCleanup(self.directory.cleanup)
        self.path = os.path.join(self.directory.name, "r.sock")

    def receiver(self, kind):
        listener = socket.socket(socket.AF_UNIX, kind)
        self.addCleanup(listener.close)
        listener.bind(self.path)
        if kind != socket.SOCK_DGRAM:
            listener.listen(1)
        endpoint = voiced._connect_dictation(self.path)
        self.addCleanup(endpoint.close)
        if kind == socket.SOCK_DGRAM:
            return endpoint, listener
        peer, _address = listener.accept()
        self.addCleanup(peer.close)
        return endpoint, peer

    @staticmethod
    def read_all(peer):
        """Every message until the turn's connection ends, taken by line.

        Each frame is one line of JSON. FreeBSD 15 reads queued seqpacket
        records as one byte stream, joined or split at any byte.
        """
        peer.settimeout(1.0)
        data = b""
        while True:
            try:
                record = peer.recv(1 << 17)
            except socket.timeout:
                break
            if not record:
                break
            data += record
        return [json.loads(line) for line in data.split(b"\n") if line]

    def test_a_final_near_the_message_limit_reaches_a_seqpacket_receiver(self):
        endpoint, peer = self.receiver(socket.SOCK_SEQPACKET)
        self.assertEqual(endpoint.type, socket.SOCK_SEQPACKET)
        text = "w" * (protocol.MAX_REPLY_BYTES - 200)
        self.run_turn(endpoint, final=text)
        self.assertEqual([m.get("final") for m in self.read_all(peer)], [text])

    @unittest.skipUnless(FREEBSD, "FreeBSD's local datagram limit")
    def test_freebsd_a_long_final_to_a_datagram_receiver_is_refused_as_too_large(self):
        endpoint, peer = self.receiver(socket.SOCK_DGRAM)
        self.assertEqual(endpoint.type, socket.SOCK_DGRAM)
        self.run_turn(endpoint, final=LONG)
        messages = self.read_all(peer)
        self.assertEqual([m.get("code") for m in messages], [protocol.ERR_TOO_LARGE], messages)
        self.assertIn("seqpacket", messages[0]["error"])

    @unittest.skipUnless(FREEBSD, "FreeBSD's local datagram limit")
    def test_freebsd_a_long_final_reaches_a_seqpacket_receiver(self):
        endpoint, peer = self.receiver(socket.SOCK_SEQPACKET)
        self.run_turn(endpoint, final=LONG)
        self.assertEqual([m.get("final") for m in self.read_all(peer)], [LONG])


class HostLimitTests(unittest.TestCase):

    def test_the_host_limit_is_read_from_the_system(self):
        voiced._MAXDGRAM_CACHE.clear()
        self.addCleanup(voiced._MAXDGRAM_CACHE.clear)
        if FREEBSD:
            expected = int(subprocess.run(
                ["/sbin/sysctl", "-n", "net.local.dgram.maxdgram"],
                capture_output=True, text=True, check=True).stdout)
            self.assertEqual(voiced._host_datagram_limit(), expected)
        else:
            self.assertIsNone(voiced._host_datagram_limit())


if __name__ == "__main__":
    unittest.main()
