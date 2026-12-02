"""Peer credentials: the uid check every daemon connection depends on."""

from __future__ import annotations

import ctypes
import importlib.machinery
import importlib.util
import os
import pathlib
import pwd
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from voicelib import peercred, protocol

ROOT = pathlib.Path(__file__).resolve().parent.parent
LP64 = ctypes.sizeof(ctypes.c_void_p) == 8


def xucred(version=0, uid=1001, pid=4242, size=None) -> bytes:
    cred = peercred._Xucred()
    cred.cr_version = version
    cred.cr_uid = uid
    cred.cr_ngroups = 1
    cred.cr_groups[0] = uid
    cred._cr.cr_pid = pid
    raw = bytes(cred)
    return raw if size is None else (raw + bytes(size))[:size]


def lp64_xucred(version=0, uid=1001, groups=(3003, 4004), pid=4242) -> bytes:
    """A FreeBSD LP64 ``struct xucred`` packed from the C layout by hand, not
    from peercred._Xucred, so a layout error in the module cannot hide in the
    fixture: u_int cr_version @0, uid_t cr_uid @4, short cr_ngroups @8 (+2),
    gid_t cr_groups[16] @12..76 (+4), union {void *; pid_t cr_pid} @80; 88 bytes.
    The uid differs from every group so a uid read from the wrong field shows."""
    padded = list(groups) + [0] * (16 - len(groups))
    raw = struct.pack("=IIh2x16I4xi4x", version, uid, len(groups), *padded, pid)
    assert len(raw) == 88
    return raw


class ParsersRefuseWhatTheyDoNotUnderstand(unittest.TestCase):
    @unittest.skipUnless(LP64, "the measured layout is LP64")
    def test_xucred_layout_is_the_lp64_kernel_struct(self):
        # Measured on FreeBSD 15.1 amd64 (and the same on arm64): 88 bytes.
        self.assertEqual(ctypes.sizeof(peercred._Xucred), 88)
        self.assertEqual(peercred._Xucred.cr_version.offset, 0)
        self.assertEqual(peercred._Xucred.cr_uid.offset, 4)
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
        # uid, gid and pid all differ: a uid read from the gid field shows.
        raw = struct.pack("iII", 77, 1001, 2002)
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


@unittest.skipUnless(LP64, "the measured layout is LP64")
class XucredReadFromTheCLayout(unittest.TestCase):
    """Independent review of 15a, S1: the fixture is not built from _Xucred."""

    def test_uid_comes_from_cr_uid_not_a_group(self):
        self.assertEqual(peercred.parse_xucred(lp64_xucred(uid=1001, groups=(3003, 4004), pid=4242)),
                         peercred.PeerCredentials(1001, 4242))

    def test_version_comes_from_offset_0(self):
        with self.assertRaises(peercred.PeerCredentialError):
            peercred.parse_xucred(lp64_xucred(version=1, uid=0))

    def test_a_root_peer_is_root_not_absent(self):
        self.assertEqual(peercred.parse_xucred(lp64_xucred(uid=0, groups=(0,))).uid, 0)


def load_daemon():
    loader = importlib.machinery.SourceFileLoader("kilix_voiced_peercred_test",
                                                  str(ROOT / "kilix-voiced"))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def daemon_stand_in(voiced):
    """A Daemon whose own uid check is the real one; everything else is a Mock."""
    daemon = mock.Mock()
    daemon._peer_uid = lambda conn: voiced.Daemon._peer_uid(daemon, conn)
    return daemon


class TheDaemonRefusesWhenCredentialsFail(unittest.TestCase):
    """Independent review of 15a, S2: an unreadable peer is never served as the owner."""

    def test_the_request_is_never_read(self):
        voiced = load_daemon()
        for error in (peercred.PeerCredentialError("xucred version 1"),
                      OSError(57, "ENOTCONN"), ValueError("odd")):
            with self.subTest(error=type(error).__name__):
                daemon = daemon_stand_in(voiced)
                conn = mock.Mock()
                conn.recv.return_value = protocol.encode({"op": "status"})
                with mock.patch.object(voiced.peercred, "peer_credentials", side_effect=error):
                    try:
                        reply = voiced.Daemon._answer(daemon, conn)
                    except Exception:      # _accept_one hangs up on anything raised
                        reply = None
                self.assertIsNone(reply)
                conn.recv.assert_not_called()
                daemon._dispatch.assert_not_called()


def as_another_uid():
    """(argv prefix, Popen keywords) that run a command as a uid other than ours, or None.

    As root (the FreeBSD VM run): the account `nobody`. Otherwise on Linux: a
    subordinate uid through an unprivileged user namespace, when /etc/subuid
    grants one.
    """
    if os.geteuid() == 0:
        try:
            nobody = pwd.getpwnam("nobody")
        except KeyError:
            return None
        return [], {"user": nobody.pw_uid, "group": nobody.pw_gid, "extra_groups": []}
    if not sys.platform.startswith("linux"):
        return None
    if not all(shutil.which(tool) for tool in ("unshare", "setpriv", "newuidmap")):
        return None
    prefix = ["unshare", "--map-root-user", "--map-auto", "--",
              "setpriv", "--reuid=1", "--regid=1", "--clear-groups"]
    if subprocess.run(prefix + ["true"], capture_output=True).returncode != 0:
        return None
    return prefix, {}


@unittest.skipUnless(peercred.supported(), "no peer-credential interface on this host")
class AConnectionFromAnotherUid(unittest.TestCase):
    """BRIEF.md: a connection from another uid is refused, on Linux and FreeBSD.

    The peer really is another uid; the kernel's answer goes through the
    daemon's own check, and the request it sent is never read.
    """

    def test_is_refused_by_the_daemon_without_reading_the_request(self):
        runner = as_another_uid()
        if runner is None:
            self.skipTest("cannot run a process as another uid here (root, or Linux subuids)")
        prefix, keywords = runner
        tmp = tempfile.mkdtemp(prefix="kv-xuid-", dir="/tmp")
        try:
            os.chmod(tmp, 0o755)
            path = os.path.join(tmp, "s")
            server = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
            server.bind(path)
            os.chmod(path, 0o777)
            server.listen(1)
            server.settimeout(10)
            client = subprocess.Popen(prefix + [
                sys.executable, "-I", "-c",
                "import socket,sys,time;s=socket.socket(socket.AF_UNIX,socket.SOCK_SEQPACKET);"
                "s.connect(sys.argv[1]);s.send(b'{\"op\":\"status\"}\\n');time.sleep(3)", path],
                **keywords)
            try:
                conn, _ = server.accept()
                with server, conn:
                    foreign = peercred.peer_credentials(conn).uid
                    voiced = load_daemon()
                    reply = voiced.Daemon._answer(daemon_stand_in(voiced), conn)
                    conn.settimeout(5)
                    unread = conn.recv(4096, socket.MSG_PEEK)
            finally:
                client.wait(10)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        self.assertNotEqual(foreign, os.geteuid())
        self.assertEqual(reply["code"], protocol.ERR_DENIED, reply)
        self.assertIn(f"you are uid {foreign}", reply["error"])
        self.assertEqual(unread, b'{"op":"status"}\n')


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
