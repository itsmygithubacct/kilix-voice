"""Peer credentials: the uid check every daemon connection depends on."""

from __future__ import annotations

import ctypes
import os
import socket
import struct
import unittest
from unittest import mock

from voicelib import peercred


def xucred(version=0, uid=1001, pid=4242, size=None) -> bytes:
    cred = peercred._Xucred()
    cred.cr_version = version
    cred.cr_uid = uid
    cred.cr_ngroups = 1
    cred.cr_groups[0] = uid
    cred._cr.cr_pid = pid
    raw = bytes(cred)
    return raw if size is None else (raw + bytes(size))[:size]


class ParsersRefuseWhatTheyDoNotUnderstand(unittest.TestCase):
    def test_xucred_layout_is_the_lp64_kernel_struct(self):
        # Measured on FreeBSD 15.1 amd64 (and the same on arm64): 88 bytes.
        if ctypes.sizeof(ctypes.c_void_p) == 8:
            self.assertEqual(ctypes.sizeof(peercred._Xucred), 88)
            self.assertEqual(peercred._Xucred._cr.offset, 80)

    def test_xucred_gives_uid_and_pid(self):
        self.assertEqual(peercred.parse_xucred(xucred(uid=1001, pid=4242)),
                         peercred.PeerCredentials(1001, 4242))

    def test_xucred_without_pid_reports_none(self):
        self.assertIsNone(peercred.parse_xucred(xucred(pid=0)).pid)

    def test_xucred_unknown_version_is_refused(self):
        with self.assertRaises(peercred.PeerCredentialError):
            peercred.parse_xucred(xucred(version=1))

    def test_xucred_wrong_length_is_refused(self):
        for size in (0, 12, ctypes.sizeof(peercred._Xucred) - 1,
                     ctypes.sizeof(peercred._Xucred) + 8):
            with self.subTest(size=size), self.assertRaises(peercred.PeerCredentialError):
                peercred.parse_xucred(xucred(size=size))

    def test_ucred_gives_uid_and_pid(self):
        raw = struct.pack("iII", 77, 1001, 1001)
        self.assertEqual(peercred.parse_ucred(raw), peercred.PeerCredentials(1001, 77))

    def test_ucred_wrong_length_is_refused(self):
        with self.assertRaises(peercred.PeerCredentialError):
            peercred.parse_ucred(b"\0" * 8)

    def test_unsupported_platform_is_an_error_never_a_default(self):
        with mock.patch.object(peercred.sys, "platform", "sunos5"):
            self.assertFalse(peercred.supported())
            self.assertEqual(peercred.mechanism(), "none")
            left, right = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
            with left, right, self.assertRaises(peercred.PeerCredentialError):
                peercred.peer_credentials(left)


@unittest.skipUnless(peercred.supported(), "no peer-credential interface on this host")
class TheKernelAnswer(unittest.TestCase):
    def test_a_connected_seqpacket_peer_is_this_process(self):
        left, right = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        with left, right:
            cred = peercred.peer_credentials(left)
        self.assertEqual(cred.uid, os.geteuid())
        self.assertIn(cred.pid, (os.getpid(), None))

    def test_an_accepted_connection_names_the_connecting_process(self):
        import tempfile
        with tempfile.TemporaryDirectory(prefix="kv-pc-", dir="/tmp") as tmp:
            path = os.path.join(tmp, "s")
            server = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
            server.bind(path)
            server.listen(1)
            client = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
            client.connect(path)
            conn, _ = server.accept()
            with server, client, conn:
                cred = peercred.peer_credentials(conn)
        self.assertEqual(cred.uid, os.geteuid())
        self.assertIn(cred.pid, (os.getpid(), None))


if __name__ == "__main__":
    unittest.main()
