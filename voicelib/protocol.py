"""Wire format for the control socket and the dictation datagrams.

Line-delimited JSON: one object per line, one message per send.  JSON escapes
every newline inside a string, so a message can never span lines however odd
the text being spoken is.

This module is also where a request stops being caller-supplied data and starts
being something the daemon acts on — see ``validate_request``.
"""

from __future__ import annotations

import json
import os
import re

from . import models

OP_SPEAK = "speak"
OP_STOP_SPEECH = "stop-speech"
OP_DICTATE = "dictate"
OP_STOP_DICTATION = "stop-dictation"
OP_STATUS = "status"
# A01/A08: caller-facing audio input, handed over as a descriptor.
OP_INGEST_AUDIO = "ingest-audio"
# Not in OPS: `ready` is valid only as the first record on a connection, and
# the daemon answers it before reading the request it announces.
OP_READY = "ready"

OWNED_OPS = ("owned-speak", "owned-status", "owned-stop", "owned-dictate",
             "owned-dictation-status", "owned-stop-dictation", "owned-volume")
OPS = (OP_SPEAK, OP_STOP_SPEECH, OP_DICTATE, OP_STOP_DICTATION, OP_STATUS,
       OP_INGEST_AUDIO)

# ingest-audio's declarations. Every one is optional: the V19 contract vector
# requires each op to validate with nothing but {op, deadline_ms}, so what
# must be present is decided by the handler, which answers with a code.
SAMPLE_FORMATS = ("s16le",)
CHANNEL_COUNTS = (1,)
CONTAINERS = ("wav", "raw")
MIN_SAMPLE_RATE = 8000
MAX_SAMPLE_RATE = 48000
MAX_INGEST_DURATION_MS = 10 * 60 * 1000

# Protocol identity. A caller MAY declare the wire contract it was written
# against; omitting it means "whatever the daemon speaks", which is what every
# existing client does and must keep working.
#
# Major is the compatibility boundary: same major = the request shapes this
# module validates are unchanged, so a newer minor may add optional fields and
# an older client still parses every reply it understands. A different major
# means a shape it validates has changed meaning, and guessing is worse than
# refusing -- the caller learns immediately instead of having a field silently
# reinterpreted.
PROTOCOL_SCHEMA = "kilix.voice.protocol/v1"
PROTOCOL_MAJOR = 1
# Minor 2 adds only optional fields and opt-in messages, which is what a minor
# may do. Status and the unsupported refusal carry `protocol`, and refusal
# codes other than `internal` are actually sent. Status reports job outcomes.
# A chunk subscriber that declares minor 2 or later receives one terminal
# message after its last descriptor. A client that declares nothing, or minor
# 1, parses every reply and datagram it understood before.
# Minor 3 adds the opt-in `ready` handshake (DESIGN.md, "Requests larger than
# one unaided record"): a client about to send a request larger than
# UNAIDED_RECORD_BYTES first asks for room. Smaller requests, and every client
# that never sends `ready`, are served exactly as under minor 2.
PROTOCOL_MINOR = 3
PROTOCOL_VERSION = f"{PROTOCOL_MAJOR}.{PROTOCOL_MINOR}"
_VERSION_TOKEN = re.compile(r"^(\d{1,3})(?:\.(\d{1,3}))?$")

# P11: how a job ended. One vocabulary for the wire and the ledger alike.
JOB_OUTCOMES = ("completed", "cancelled", "deadline", "failed")


def protocol_identity() -> dict:
    """Return the wire contract this module speaks, as a caller can read it.

    Without this a client learned the daemon's protocol major only from the
    prose of a refusal: status reported the PACKAGE version and nothing named
    the protocol at all.
    """
    return {"schema": PROTOCOL_SCHEMA, "version": PROTOCOL_VERSION,
            "major": PROTOCOL_MAJOR, "minor": PROTOCOL_MINOR}


def declared_minor(request: dict) -> int | None:
    """Return the protocol minor a normalised request declared, if any.

    None when the caller declared no version; 0 when it named only a major. A
    message a newer minor adds is sent only to a caller that asked for it by
    declaring that minor, so a legacy stream stays exactly what it was.
    """
    raw = request.get("v")
    if raw is None:
        return None
    match = _VERSION_TOKEN.fullmatch(str(raw))
    if match is None:
        return None
    return int(match.group(2)) if match.group(2) is not None else 0


def job_terminal(outcome) -> dict:
    """Return the one terminal message a protocol-1.2 chunk subscriber receives.

    Built from the job's settled outcome, the same record status reports, so
    the stream and status cannot disagree about how a job ended. It carries
    no spoken or recognised text.
    """
    if outcome.outcome not in JOB_OUTCOMES:
        raise ProtocolError(f"unknown job outcome {outcome.outcome!r}.")
    message: dict = {"terminal": True, "job": outcome.job, "kind": outcome.kind,
                     "outcome": outcome.outcome, "chunks": outcome.chunks_published}
    if outcome.code is not None:
        if outcome.code not in ERROR_CODES:
            raise ProtocolError(f"unknown error code {outcome.code!r}.")
        message["code"] = outcome.code
        message["error"] = _cut_prose(
            outcome.message or f"the job ended: {outcome.outcome}",
            MAX_ERROR_PROSE_CHARS)
    if outcome.subscriber_lost:
        message["subscriber_lost"] = True
    return message

MAX_ID_CHARS = 64
# AF_UNIX/SOCK_SEQPACKET has a platform message ceiling below the daemon's old
# one-megabyte read guard.  This conservative bound is shared by clients and
# the daemon so an oversized request is rejected explicitly instead of failing
# at send(2) with an opaque EMSGSIZE.
MAX_REQUEST_BYTES = 192 * 1024
# The largest record every supported host delivers whole without help. Linux
# carries a MAX_REQUEST_BYTES record as it is. FreeBSD's local SOCK_SEQPACKET
# receive space is 64 KiB (net.local.seqpacket.recvspace), and a larger
# record is silently cut to it unless the receiver raises SO_RCVBUF on the
# accepted socket before the record is sent: the `ready` handshake.
UNAIDED_RECORD_BYTES = 64 * 1024

# Every reply and every dictation datagram fits the SMALLEST receive buffer a
# shipped client uses. kilix-tts, kilix-stt and the kitty fork read 1 << 16;
# kilix-avatar's speech.c reads 65535 and treats a full buffer as truncated.
# A reply bounded only by MAX_REQUEST_BYTES would still be cut off at every one
# of them and fail to decode there.
MAX_REPLY_BYTES = 64 * 1024 - 1

# Error prose is for a human. No message the daemon writes comes near this, so
# only text a caller inflated -- a quoted value, an exception carrying one --
# is ever cut.
MAX_ERROR_PROSE_CHARS = 4096
_TRUNCATED = " …[truncated]"

# A caller may bound how long it is willing to wait.  Relative milliseconds,
# not an absolute instant: the two ends do not share a clock, and a monotonic
# offset cannot be invalidated by a wall-clock step.  The ceiling keeps a typo
# from parking a job for a day.
MAX_DEADLINE_MS = 24 * 60 * 60 * 1000

# A06: a DECLARED audio byte limit that REFUSES. The capture path bounds a live
# stream by truncating it, which is right for a microphone and wrong for a
# request: silently handing back a prefix of what the caller asked about is a
# wrong answer wearing a success reply.
#
# The ceiling is INCLUSIVE: exactly this many bytes is accepted, one more is
# refused. An earlier comment here said "at or over this is refused", which
# contradicted the `>` in the code; the tests check both endpoints.
MAX_AUDIO_BYTES = 32 * 1024 * 1024

# A07: large audio is never embedded in JSON. A JSON message may carry a short
# preview or a descriptor, never a payload -- base64 in a control frame both
# blows the frame budget and forces the whole clip into memory to parse.
MAX_EMBEDDED_AUDIO_BYTES = 4 * 1024

# Errors cross the boundary as a CODE from this closed set plus prose.  The
# prose is for a human and may change; the code is the contract and may not.
# Without a code every caller ends up matching on message text, which makes the
# text load-bearing and unfixable -- and invites internals onto the wire.
ERR_MALFORMED = "malformed"
ERR_UNSUPPORTED = "unsupported"
ERR_BUSY = "busy"
ERR_DEADLINE = "deadline"
ERR_CANCELLED = "cancelled"
ERR_NOT_FOUND = "not-found"
ERR_DENIED = "denied"
ERR_TOO_LARGE = "too-large"
ERR_UNAVAILABLE = "unavailable"
ERR_INTERNAL = "internal"
ERROR_CODES = (ERR_MALFORMED, ERR_UNSUPPORTED, ERR_BUSY, ERR_DEADLINE,
               ERR_CANCELLED, ERR_NOT_FOUND, ERR_DENIED, ERR_TOO_LARGE,
               ERR_UNAVAILABLE, ERR_INTERNAL)

TTS_RATE_CHOICES = (120, 150, 170, 200, 240)
_VOICE_TOKEN = re.compile(r"^[A-Za-z0-9_+-]{1,32}$")

# Linux PATH_MAX, counting the terminating NUL: a longer path cannot name a
# socket, and resolving one only produces a longer error.
_PATH_MAX = 4096
# Paths are quoted back at more length than other values: a refusal that cut
# the session directory off at 80 characters would hide the one thing a user
# needs to see, and PATH_MAX already bounds them.
_PATH_ECHO_CHARS = 512


class ProtocolError(ValueError):
    """A malformed or unsafe message; the text says what to send instead.

    The base carries NO code. A ProtocolError can also be raised inside a
    worker -- building a descriptor, say -- where the adapter's default of
    `unavailable` is the right reading; a code on the base would silently turn
    every one of those into `malformed`. The daemon's request-validation arm
    supplies `malformed` as ITS default instead.

    A raise site that knows the cause better passes ``code=`` for that one
    instance. It is an instance attribute rather than a subclass on purpose:
    the refusal of an incompatible protocol major is pinned by a frozen
    contract vector as exactly ProtocolError, so its code cannot come from a
    new type.
    """

    code: str | None = None
    # Extra fields for the refusal reply, e.g. the protocol identity on an
    # incompatible-major refusal. None on the base, for the same reason as
    # `code`: only a raise site that knows what to add adds it.
    fields: dict | None = None

    def __init__(self, message: str = "", *, code: str | None = None,
                 fields: dict | None = None) -> None:
        super().__init__(message)
        if code is not None:
            if code not in ERROR_CODES:
                raise ValueError(
                    f"unknown error code {code!r}. Use one of: "
                    f"{', '.join(ERROR_CODES)}.")
            self.code = code
        if fields is not None:
            self.fields = dict(fields)


class MessageTooLarge(ProtocolError):
    """The frame exceeds MAX_REQUEST_BYTES.

    A distinct type so a caller can substitute its own domain wording without
    matching on message text -- which is exactly the coupling the error-code
    vocabulary below exists to remove.
    """

    code = ERR_TOO_LARGE

    def __init__(self, message: str = "", *, size: int | None = None,
                 limit: int | None = None) -> None:
        super().__init__(message)
        self.size = size
        self.limit = limit


def _echo(value: object, limit: int = 80) -> str:
    """Return ``repr(value)`` cut to ``limit`` characters, for quoting in prose.

    A refusal quotes the caller's value back so it says what was wrong -- but
    the size of that quote must not be the caller's to choose. An op of 95000
    backslashes repr'd to 190000 characters, JSON-escaped again into a reply
    of 380 KB, and that reply's MessageTooLarge ended the daemon's serve loop.
    """
    if isinstance(value, str) and len(value) > limit:
        return f"{value[:limit]!r}…({len(value)} chars)"
    try:
        text = repr(value)
    except ValueError:          # an int past the interpreter's digit limit
        return f"<{type(value).__name__} too large to show>"
    return text if len(text) <= limit else f"{text[:limit]}…({len(text)} chars)"


def _cut_prose(message: object, limit: int) -> object:
    """Return error prose that encodes, cut to ``limit`` characters plus a marker.

    Refusal prose quotes names the daemon read from the filesystem: the path
    realpath resolved through a symlink, or the name an OSError reports. A
    Linux name is bytes, and one that is not UTF-8 decodes to lone surrogates,
    which no UTF-8 frame can carry. Such a refusal failed to encode, and the
    caller got `internal` in place of the refusal's own code, on the control
    reply and on the dictation datagram alike. Each lone surrogate is written
    as its backslash escape, BEFORE the cut, so the escape counts against the
    limit.
    """
    if isinstance(message, str):
        message = message.encode("utf-8", "backslashreplace").decode("utf-8")
        if len(message) > limit:
            return message[:limit] + _TRUNCATED
    return message


def encode(msg: dict, *, limit: int = MAX_REQUEST_BYTES) -> bytes:
    """Return one UTF-8 line, newline-terminated, for ``msg``.

    ``limit`` is the largest frame accepted: MAX_REQUEST_BYTES for a request,
    MAX_REPLY_BYTES for anything the daemon sends to a client.
    """
    if not isinstance(msg, dict):
        raise ProtocolError(
            f"a protocol message must be a dict, got {type(msg).__name__}. "
            "Wrap the value, for example {'op': 'status'}.")
    try:
        line = json.dumps(msg, ensure_ascii=False, separators=(",", ":"))
        frame = line.encode("utf-8") + b"\n"
    except (TypeError, ValueError, UnicodeEncodeError) as error:
        raise ProtocolError(
            f"message is not JSON-serialisable ({error}). Use only str, int, "
            "float, bool, None, list and dict values.") from error
    # Size is checked OUTSIDE the try: ProtocolError is a ValueError, so raising
    # it in there would be caught by this very handler and re-reported as
    # "not JSON-serialisable" -- a wrong diagnosis for a correct message that is
    # merely too big. The existing suite caught exactly that.
    if len(frame) > limit:
        raise MessageTooLarge(
            f"message is {len(frame)} bytes; the limit is {limit}. "
            "Send the payload as a file path or split it across messages.",
            size=len(frame), limit=limit)
    return frame


def encode_reply(reply: dict, limit: int = MAX_REPLY_BYTES) -> bytes:
    """Return ONE frame of at most ``limit`` bytes for ``reply``, always.

    A request must never be able to leave the daemon holding a reply it cannot
    send, because every reply that failed to encode used to raise straight out
    of the connection handler. So: the reply as built; failing that, an error
    reply with its prose cut far enough that it must fit (6 bytes per
    character is JSON's worst case); failing that, a constant `internal` reply
    that names the failure's type. An over-size SUCCESS reply is never
    trimmed -- a partial status is a wrong answer wearing a success -- so it
    becomes that constant as well.
    """
    try:
        return encode(reply, limit=limit)
    except ProtocolError as error:
        failure = error
    if (isinstance(failure, MessageTooLarge) and isinstance(reply, dict)
            and reply.get("ok") is False and isinstance(reply.get("error"), str)):
        shorter = dict(reply)
        shorter["error"] = _cut_prose(reply["error"], MAX_ERROR_PROSE_CHARS // 2)
        try:
            return encode(shorter, limit=limit)
        except ProtocolError as error:
            failure = error
    return encode({
        "ok": False,
        "error": (f"kilix-voiced built a reply it could not send "
                  f"({type(failure).__name__}); this is a bug, and the daemon "
                  "is still running."),
        "code": ERR_INTERNAL,
    }, limit=limit)


def decode(raw: bytes | str) -> dict:
    """Return the object encoded in one line; raise ProtocolError otherwise."""
    # Size is checked BEFORE decode and before json.loads, so an oversized
    # frame costs no UTF-8 pass and no parser allocation.
    measured = None
    if isinstance(raw, str):
        # The comment above was not true for str: measuring by encoding the
        # whole string allocated a frame-sized bytes object before the size
        # refusal, and a lone surrogate made that encode raise
        # UnicodeEncodeError, which is not a ProtocolError. Every character
        # is at least one UTF-8 byte, so a string longer than the limit in
        # CHARACTERS is refused with no allocation at all; below that, ASCII
        # is measured by its length and anything else in bounded slices.
        if len(raw) > MAX_REQUEST_BYTES:
            raise MessageTooLarge(
                f"message is at least {len(raw)} bytes; the limit is "
                f"{MAX_REQUEST_BYTES}. Refused before decoding.",
                size=len(raw), limit=MAX_REQUEST_BYTES)
        if raw.isascii():
            measured = len(raw)
        else:
            try:
                measured = sum(len(raw[start:start + 4096].encode("utf-8"))
                               for start in range(0, len(raw), 4096))
            except UnicodeEncodeError as error:
                raise ProtocolError(
                    "message contains text that is not valid UTF-8 (a lone "
                    "surrogate). Send UTF-8 text.") from error
    elif isinstance(raw, (bytes, bytearray, memoryview)):
        measured = len(raw)
    # Anything else falls through to the type handling below, which raises a
    # ProtocolError naming the bad type. Measuring it here would raise TypeError
    # instead -- the existing suite caught that.
    if measured is not None and measured > MAX_REQUEST_BYTES:
        raise MessageTooLarge(
            f"message is {measured} bytes; the limit is {MAX_REQUEST_BYTES}. "
            "Refused before decoding.", size=measured, limit=MAX_REQUEST_BYTES)
    if isinstance(raw, str):
        text = raw
    else:
        try:
            text = bytes(raw).decode("utf-8")
        except (TypeError, UnicodeDecodeError) as error:
            raise ProtocolError(
                f"message is not valid UTF-8 ({error}). Send text encoded as "
                "UTF-8; kilix-voice speaks no other encoding.") from error
    text = text.strip()
    if not text:
        raise ProtocolError(
            "empty message. Send one JSON object per line, for example "
            '{"op":"status"}.')
    try:
        msg = json.loads(text)
    except json.JSONDecodeError as error:
        raise ProtocolError(
            f"invalid JSON at column {error.colno}: {error.msg}. Send one "
            'JSON object per line, for example {"op":"status"}.') from error
    except (ValueError, RecursionError) as error:
        # Not every parser refusal is a JSONDecodeError. An integer literal
        # past the interpreter's digit limit raises a plain ValueError, and
        # nesting deeper than the scanner's recursion limit raises
        # RecursionError. Neither is a ProtocolError, so each escaped the
        # daemon's validation arm and ended its serve loop.
        raise ProtocolError(
            f"invalid JSON ({type(error).__name__}): {_echo(str(error))}. "
            'Send one JSON object per line, for example {"op":"status"}.'
        ) from error
    if not isinstance(msg, dict):
        raise ProtocolError(
            f"expected a JSON object, got {type(msg).__name__}. Send a "
            'mapping such as {"op":"speak","text":"hello"}.')
    return msg


def _request_id(raw: object) -> str:
    """Return a request id echoed back on the reply; "" when unset."""
    if raw is None:
        return ""
    if not isinstance(raw, (str, int)) or isinstance(raw, bool):
        raise ProtocolError(
            f"'id' must be a string or integer, got {type(raw).__name__}. "
            "Omit it to let the reply carry an empty id.")
    text = str(raw)
    if len(text) > MAX_ID_CHARS:
        raise ProtocolError(
            f"'id' is {len(text)} characters; the limit is {MAX_ID_CHARS}. "
            "Use a short correlation token such as a counter.")
    # The id is the one caller string every reply echoes verbatim. A lone
    # surrogate (JSON "\ud800") passed the checks above, rode out on the reply,
    # and made that reply unencodable, so encode_reply answered `internal`,
    # "this is a bug", for the caller's own input. Checked after the length,
    # so the encode is never longer than MAX_ID_CHARS characters.
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ProtocolError(
            "'id' is not valid UTF-8 text: it contains a lone surrogate. Use "
            "a short correlation token such as a counter.") from error
    return text


def _validated_socket(raw: object, session_dir: str) -> str:
    """Resolve a caller-supplied receiver path inside the session directory.

    Used by dictate and scoped stop-dictation alike. realpath's non-strict
    resolution accepts missing paths, including a receiver unlinked before
    its caller aborts, while keeping both requests in the same canonical form.

    This is a security boundary, not a tidiness check.  The daemon runs as the
    user and will connect to whatever path a request names, so an unchecked
    'sock' turns any request into "deliver everything the microphone hears to
    this path".  Both sides are therefore realpath()ed before the containment
    test: realpath resolves symlinks in every component including the last, so
    a link planted inside the session directory cannot point the daemon out of
    it.  The resolved path is what the caller gets back, so the daemon connects
    to exactly what was approved instead of re-resolving the original string.

    Containment is the perimeter, not the whole defence: the session directory
    is mode 0700 and the daemon checks the peer's uid on every accept
    (voicelib/peercred.py), so an attacker who could plant a link in there is
    already the user.
    """
    if not isinstance(raw, str) or not raw:
        raise ProtocolError(
            "dictate requires a 'sock' path. The kitty fork creates it as "
            "<session>/dictate-<pane>.sock; pass that path.")
    if "\x00" in raw:
        raise ProtocolError(
            "'sock' must not contain NUL bytes. Pass the plain socket path.")
    # Both checked BEFORE the path reaches the filesystem layer. A lone
    # surrogate made os.path.realpath raise UnicodeEncodeError, which is not a
    # ProtocolError and ended the serve loop; a path longer than PATH_MAX
    # cannot name a socket and only grows the refusal that quotes it.
    try:
        encoded = raw.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ProtocolError(
            "'sock' is not a valid UTF-8 path: it contains a lone surrogate. "
            "Pass the socket path as UTF-8 text.") from error
    if len(encoded) >= _PATH_MAX:
        raise ProtocolError(
            f"'sock' is {len(encoded)} bytes, longer than PATH_MAX "
            f"({_PATH_MAX}). Pass the <session>/dictate-<pane>.sock path.")
    shown = _echo(raw, _PATH_ECHO_CHARS)
    if not os.path.isabs(raw):
        # A relative path would be resolved against the daemon's cwd, which the
        # sender does not know; refuse rather than guess what it meant.
        raise ProtocolError(
            f"'sock' must be an absolute path, got {shown}. Pass the full "
            "<session>/dictate-<pane>.sock path.")
    try:
        root = os.path.realpath(os.path.expanduser(str(session_dir)))
        target = os.path.realpath(raw)
        contained = os.path.commonpath((root, target)) == root
    except (ValueError, OSError) as error:
        # Mixed absolute/relative roots, or a path the filesystem layer will
        # not resolve. Both inputs are checked above, so this means the
        # session directory itself was passed in unusable.
        raise ProtocolError(
            f"cannot compare {shown} against the session directory "
            f"{_echo(session_dir, _PATH_ECHO_CHARS)}: "
            f"{_echo(str(error), _PATH_ECHO_CHARS)}.") from error
    if not contained or target == root:
        raise ProtocolError(
            f"refusing 'sock' outside the session directory: {shown} resolves "
            f"to {_echo(target, _PATH_ECHO_CHARS)}, which is not a path inside "
            f"{_echo(root, _PATH_ECHO_CHARS)}. Dictation sockets are created "
            "by the kitty fork as <session>/dictate-<pane>.sock.")
    return target


def _protocol_version(raw: object) -> str:
    """Return the caller's declared version, or raise on an incompatible major.

    Accepts "1", "1.0", "1.7" and the integer 1. Refuses a different major.
    """
    if isinstance(raw, bool) or not isinstance(raw, (str, int)):
        raise ProtocolError(
            f"'v' must be a version string such as {PROTOCOL_VERSION!r}, got "
            f"{type(raw).__name__}. Omit it to accept whatever this daemon "
            "speaks.")
    text = str(raw)
    match = _VERSION_TOKEN.fullmatch(text)
    if match is None:
        raise ProtocolError(
            f"'v' is {_echo(text)}; expected MAJOR or MAJOR.MINOR, for example "
            f"{PROTOCOL_VERSION!r}.")
    major = int(match.group(1))
    if major != PROTOCOL_MAJOR:
        # Well-formed, and refused because this daemon does not speak it: that
        # is `unsupported`, not `malformed`. A token that is not a version at
        # all (above) stays malformed.
        raise ProtocolError(
            f"protocol major {major} is not supported; this daemon speaks "
            f"{PROTOCOL_SCHEMA} (major {PROTOCOL_MAJOR}, current "
            f"{PROTOCOL_VERSION}). A different major means a request shape "
            "changed meaning; upgrade the client rather than retrying.",
            code=ERR_UNSUPPORTED,
            # The refusal names what the daemon DOES speak as data, so a
            # client can choose without parsing the sentence above.
            fields={"protocol": protocol_identity()})
    return text


def _deadline_ms(raw: object) -> int:
    """Return a positive relative deadline in milliseconds, or raise."""
    if not isinstance(raw, int) or isinstance(raw, bool):
        raise ProtocolError(
            f"'deadline_ms' must be an integer number of milliseconds, got "
            f"{type(raw).__name__}. Send for example 5000 for five seconds.")
    if raw <= 0:
        raise ProtocolError(
            f"'deadline_ms' must be greater than zero, got {_echo(raw)}. A "
            "deadline that has already passed cannot be met; omit it to wait "
            "indefinitely.")
    if raw > MAX_DEADLINE_MS:
        raise ProtocolError(
            f"'deadline_ms' is {_echo(raw)}; the ceiling is {MAX_DEADLINE_MS} "
            "(24 hours). Use a shorter bound.")
    return raw


# A07 on every op: the closed set of keys a caller might put audio samples
# under. Their size is measured and refused BEFORE the request is otherwise
# interpreted, as decode refuses an over-size frame before parsing it. A short
# preview at or under MAX_EMBEDDED_AUDIO_BYTES is still accepted, and dropped
# like any other field the op does not use.
EMBEDDED_AUDIO_KEYS = frozenset({
    "audio", "pcm", "wav", "samples", "audio_data", "pcm_data", "wav_data",
    "audio_b64", "pcm_b64", "wav_b64"})
_BASE64 = re.compile(
    r"^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$")
_BASE64_URL = re.compile(
    r"^(?:[A-Za-z0-9_-]{4})*(?:[A-Za-z0-9_-]{2}==|[A-Za-z0-9_-]{3}=)?$")


def _embedded_audio_length(value: object) -> int | None:
    """Return how many bytes of audio ``value`` embeds, or None when it cannot.

    Base64 is measured by its DECODED length, computed without decoding: a
    3,244-byte WAV is 4,328 characters of base64, so counting characters would
    refuse a preview well under the limit. Other text is measured in UTF-8
    bytes, and a list as s16 samples of two bytes each. Any other JSON value
    carries no samples and is not measured.
    """
    if isinstance(value, str):
        if _BASE64.fullmatch(value) or _BASE64_URL.fullmatch(value):
            return len(value) * 3 // 4 - value.count("=", -2)
        return len(value.encode("utf-8", "surrogatepass"))
    if isinstance(value, list):
        return 2 * len(value)
    return None


# P09: how stop-dictation ends a turn. `finish` delivers the words heard so
# far, as every existing caller expects; `abort` discards them.
# Optional `sock` scopes either mode to the current turn's normalised receiver
# pathname, not its generation. A later turn reusing that pathname matches;
# use distinct paths when late stops must not affect a successor.
# A missing path is valid. No turn or a different receiver is an ok reply
# with stopped:false and the mode echoed. Without `sock`, stop the current turn.
# Capture/Whisper/Whistle cleanup signals their private process groups. It
# covers descendants only while they stay in those groups: setsid()/setpgid()
# can escape, retaining a microphone or pipe. No shipped provider does this,
# but custom capture commands/provider wrappers must not daemonise. This
# protocol promises no containment for escaped groups.
# SIGKILL of a daemon or meter owner bypasses cleanup. A recorder stalled
# without writing can outlive that owner even in its original group: no
# independent owner-death supervisor exists, and no write detects the closed
# pipe. Acoustic silence normally still produces PCM; it is not this stall.
STOP_MODE_FINISH = "finish"
STOP_MODE_ABORT = "abort"
STOP_MODES = (STOP_MODE_FINISH, STOP_MODE_ABORT)


def ready_request(request_id: str, size: int) -> dict:
    """Return the `ready` record announcing a request of ``size`` bytes."""
    return {"op": OP_READY, "id": request_id, "v": PROTOCOL_VERSION, "bytes": size}


def validate_ready(msg: dict) -> dict:
    """Normalise a `ready` record: ``{"id": ..., "bytes": N}``.

    ``bytes`` is the encoded size of the request that follows, from more than
    UNAIDED_RECORD_BYTES (smaller requests need no handshake) to
    MAX_REQUEST_BYTES (larger ones are refused before anything is sent).
    """
    if not isinstance(msg, dict) or msg.get("op") != OP_READY:
        raise ProtocolError("a ready record must be an object with op 'ready'.")
    request: dict = {"id": _request_id(msg.get("id"))}
    if "v" in msg:
        _protocol_version(msg.get("v"))
    size = msg.get("bytes")
    if isinstance(size, bool) or not isinstance(size, int):
        raise ProtocolError("'bytes' must be the integer size of the request "
                            "that follows the ready record.")
    if not UNAIDED_RECORD_BYTES < size <= MAX_REQUEST_BYTES:
        raise ProtocolError(
            f"'bytes' must be more than {UNAIDED_RECORD_BYTES} (smaller requests "
            f"are sent without ready) and at most {MAX_REQUEST_BYTES}, got "
            f"{_echo(size)}.", code=ERR_TOO_LARGE if size > MAX_REQUEST_BYTES
            else ERR_MALFORMED)
    request["bytes"] = size
    return request


def validate_request(msg: dict, session_dir: str) -> dict:
    """Return a normalised copy of a control request, or raise ProtocolError.

    Only the fields an op actually uses survive, so nothing a caller invents can
    reach the daemon's dispatch as a surprise keyword.
    """
    if not isinstance(msg, dict):
        raise ProtocolError(
            f"a request must be a JSON object, got {type(msg).__name__}. "
            'Send for example {"op":"status"}.')
    # V22: this used to drop a 16 KiB base64 'audio' silently and start the
    # speech anyway. A size refusal precedes every other question about the
    # request, so it is too-large whatever else is wrong with it.
    for key in sorted(EMBEDDED_AUDIO_KEYS & msg.keys()):
        length = _embedded_audio_length(msg[key])
        if length is not None:
            check_audio_bytes(length, embedded=True, key=key)
    op = msg.get("op")
    if op in OWNED_OPS:
        owner = msg.get("owner")
        if not isinstance(owner, str) or re.fullmatch(r"[a-f0-9]{32}", owner) is None:
            raise ProtocolError("Owned requests require a 32-character hexadecimal owner")
        base_op = {"owned-speak": OP_SPEAK, "owned-dictate": OP_DICTATE}.get(op, OP_STATUS)
        request = validate_request(dict(msg, op=base_op), session_dir)
        request.update(op=op, owner=owner)
        if op in ("owned-speak", "owned-status"):
            value=msg.get("utterance")
            if not isinstance(value,str) or re.fullmatch(r"[a-f0-9]{32}",value) is None:
                raise ProtocolError("Owned speech requires an utterance token")
            request["utterance"]=value
        if op in ("owned-stop", "owned-volume"):
            value=msg.get("turn")
            if not isinstance(value,str) or re.fullmatch(r"speak-[0-9a-f]{16}-[0-9]+",value) is None:
                raise ProtocolError("Owned stop requires a speech turn")
            request["turn"]=value
        if op == "owned-volume" or (op == "owned-speak" and "volume" in msg):
            volume = msg.get("volume")
            if type(volume) is not int or not 0 <= volume <= 100:
                raise ProtocolError("Owned speech volume must be an integer from 0 to 100")
            request["volume"] = volume
        if op == "owned-speak" and len(request["text"].encode("utf-8")) > 4096:
            raise ProtocolError("Owned speech is limited to 4096 bytes")
        if op == "owned-dictate":
            if type(msg.get("hold",False)) is not bool:
                raise ProtocolError("hold must be boolean")
            request["hold"]=msg.get("hold",False)
            value=msg.get("silence_ms",3000)
            if type(value) is not int or not 300 <= value <= 10000:
                raise ProtocolError("silence_ms must be an integer from 300 to 10000")
            request["silence_ms"]=value
        return request

    # Two different refusals that used to share one message and, on the wire,
    # the code `internal`. A missing or non-string op is a request that is not
    # shaped like one: malformed. A string this daemon does not implement is a
    # well-formed request for something it does not support.
    if not isinstance(op, str):
        raise ProtocolError(
            f"'op' is required and must be a string, got "
            f"{type(op).__name__}. Use one of: {', '.join(OPS)}.")
    if op not in OPS:
        raise ProtocolError(
            f"unknown op {_echo(op)}. Use one of: {', '.join(OPS)}.",
            code=ERR_UNSUPPORTED)
    request: dict = {"op": op, "id": _request_id(msg.get("id"))}
    if "v" in msg:
        request["v"] = _protocol_version(msg.get("v"))
    if "deadline_ms" in msg:
        request["deadline_ms"] = _deadline_ms(msg.get("deadline_ms"))
    if op == OP_SPEAK:
        text = msg.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ProtocolError(
                'speak requires a non-empty "text" string. Send '
                '{"op":"speak","text":"…"}; the caller decides what the '
                "extent setting means before it sends.")
        request["text"] = text
        if "model" in msg:
            model = msg.get("model")
            if not isinstance(model, str) or model not in models.TTS_MODEL_IDS:
                raise ProtocolError(
                    f"'model' must be one of: {', '.join(models.TTS_MODEL_IDS)}. "
                    "It selects a registered local synthesizer; executable "
                    "paths and download URLs are never accepted.")
            request["model"] = model
        if "voice" in msg:
            voice = msg.get("voice")
            if not isinstance(voice, str) or not _VOICE_TOKEN.fullmatch(voice):
                raise ProtocolError(
                    "'voice' must be 1-32 characters from [A-Za-z0-9_+-], "
                    "such as en-us or us1.")
            request["voice"] = voice
        if "rate" in msg:
            rate = msg.get("rate")
            if (not isinstance(rate, int) or isinstance(rate, bool)
                    or rate not in TTS_RATE_CHOICES):
                raise ProtocolError(
                    f"'rate' must be one of: "
                    f"{', '.join(map(str, TTS_RATE_CHOICES))} words per minute.")
            request["rate"] = rate
        if "chunk_sock" in msg:
            # A15: streamed synthesis needs somewhere to stream TO. It reuses
            # _validated_socket, so the path containment already reviewed for
            # dictation applies unchanged rather than a second, weaker set
            # being invented.
            #
            # Deliberately NOT called "sock". The pinned regression test
            # tests/test_protocol.py:374 asserts that a speak request DROPS an
            # unused "sock" field, and speak claiming that name would change a
            # shipped behaviour -- a contract change belonging to the successor
            # seam freeze. A new capability gets a new name; the old field goes
            # on being dropped exactly as before.
            request["chunk_sock"] = _validated_socket(
                msg.get("chunk_sock"), session_dir)
    elif op == OP_DICTATE:
        request["sock"] = _validated_socket(msg.get("sock"), session_dir)
    elif op == OP_INGEST_AUDIO:
        # A01/A08: the caller's declarations about the audio it attaches.
        # Every one is optional -- V19 requires this op to validate with
        # nothing but {op, deadline_ms} -- and each is checked when sent: a
        # value of the wrong type is malformed, and a well-formed value this
        # daemon does not handle is unsupported. Inserted only when sent.
        for key, choices in (("sample_format", SAMPLE_FORMATS),
                             ("container", CONTAINERS)):
            if key in msg:
                value = msg.get(key)
                if not isinstance(value, str):
                    raise ProtocolError(
                        f"{key!r} must be a string such as {choices[0]!r}, got "
                        f"{type(value).__name__}.")
                if value not in choices:
                    raise ProtocolError(
                        f"{key!r} {_echo(value)} is not supported; use one of: "
                        f"{', '.join(choices)}.", code=ERR_UNSUPPORTED)
                request[key] = value
        for key, low, high, code, unit in (
                ("channels", min(CHANNEL_COUNTS), max(CHANNEL_COUNTS),
                 ERR_UNSUPPORTED, "channel(s)"),
                ("sample_rate", MIN_SAMPLE_RATE, MAX_SAMPLE_RATE,
                 ERR_UNSUPPORTED, "Hz"),
                ("duration_limit_ms", 1, MAX_INGEST_DURATION_MS, None, "ms"),
                ("byte_limit", 1, MAX_AUDIO_BYTES, None, "bytes")):
            if key in msg:
                value = msg.get(key)
                if not isinstance(value, int) or isinstance(value, bool):
                    raise ProtocolError(
                        f"{key!r} must be an integer, got {type(value).__name__}.")
                if not low <= value <= high:
                    raise ProtocolError(
                        f"{key!r} is {_echo(value)}; this daemon takes "
                        f"{low}-{high} {unit}.", code=code)
                request[key] = value
    elif op == OP_STOP_DICTATION:
        # Insert optional fields only when sent, preserving unscoped callers.
        if "sock" in msg:
            request["sock"] = _validated_socket(msg["sock"], session_dir)
        if "mode" in msg:
            mode = msg.get("mode")
            if not isinstance(mode, str) or mode not in STOP_MODES:
                raise ProtocolError(
                    f"'mode' must be one of: {', '.join(STOP_MODES)}, got "
                    f"{_echo(mode)}. Omit it to finish and deliver the words so far.")
            request["mode"] = mode
    elif op == OP_STATUS and "job" in msg:
        # P07/P11: ask for one job's terminal outcome by the id its request
        # was answered with. Optional, and absent from the normalised request
        # unless sent, so every status caller that sends none is unchanged.
        job = msg.get("job")
        if not isinstance(job, str) or not _JOB_ID.fullmatch(job):
            raise ProtocolError(
                f"'job' must be a job id such as 'speak-1', got {_echo(job)}. "
                "Use the 'turn' a speak or dictate reply carried.")
        request["job"] = job
    return request


def reply_ok(request_id: str = "", **fields: object) -> dict:
    """Return a success reply, optionally carrying status fields."""
    reply: dict = {"ok": True, "id": request_id}
    reply.update(fields)
    return reply


def reply_error(message: str, code: str = ERR_INTERNAL,
                **fields: object) -> dict:
    """Return a failure reply carrying a code from the closed set.

    ``message`` is prose for a human and may be reworded freely; ``code`` is the
    contract a caller may branch on.  An unknown code is refused rather than
    forwarded, so the vocabulary cannot drift open one caller at a time.

    ``fields`` add optional data to the refusal. They may not replace the three
    keys that make it a refusal: an extra ``ok`` could turn it into a success.
    ``code`` cannot arrive here, because it is the parameter above.
    """
    if code not in ERROR_CODES:
        raise ProtocolError(
            f"unknown error code {code!r}. Use one of: "
            f"{', '.join(ERROR_CODES)}.")
    clash = sorted({"ok", "error", "code"} & set(fields))
    if clash:
        raise ProtocolError(
            f"reply_error fields may not replace {', '.join(clash)}; those keys "
            "are what make the reply a refusal.")
    reply = {"ok": False, "error": _cut_prose(message, MAX_ERROR_PROSE_CHARS),
             "code": code}
    reply.update(fields)
    return reply


def check_audio_bytes(length: int, *, embedded: bool = False,
                      key: str | None = None) -> int:
    """Return ``length`` if it is a permissible audio size, else refuse.

    A06 and A07. ``embedded`` applies the much smaller in-JSON ceiling: audio
    that large belongs behind a descriptor, not inside a control message.
    ``key`` names the request field that embedded it, for the refusal.
    """
    if not isinstance(length, int) or isinstance(length, bool) or length < 0:
        raise ProtocolError(
            f"audio length must be a non-negative integer, got {length!r}.")
    limit = MAX_EMBEDDED_AUDIO_BYTES if embedded else MAX_AUDIO_BYTES
    if length > limit:
        if embedded:
            # Not "or a path": a peer-selected path is exactly what P06 rules
            # out. A descriptor carries the caller's own access and no name.
            where = f"{key!r} embeds" if key is not None else "the message embeds"
            raise MessageTooLarge(
                f"{where} {length} bytes of audio; the in-JSON limit is "
                f"{limit}. Send a descriptor instead: large audio is never "
                "embedded in JSON.", size=length, limit=limit)
        raise MessageTooLarge(
            f"audio is {length} bytes; the audio limit is {limit}. Split the "
            "clip or stream it; it is refused, not truncated.",
            size=length, limit=limit)
    return length


def _segment_id(raw: object) -> str:
    if not isinstance(raw, str) or not raw or len(raw) > MAX_ID_CHARS:
        raise ProtocolError(
            f"segment id must be 1-{MAX_ID_CHARS} characters, got {raw!r}.")
    return raw


def dictation_partial(text: str, segment: str | None = None) -> dict:
    """Return an in-progress recognition datagram.

    A09: an UNSTABLE segment id. The same id may be re-sent with revised text;
    a consumer keys on it to replace rather than append.
    """
    datagram: dict = {"partial": text}
    if segment is not None:
        datagram["segment"] = _segment_id(segment)
        datagram["stable"] = False
    return datagram


def dictation_final(text: str, segment: str | None = None,
                    words: list | None = None,
                    speaker: dict | None = None) -> dict:
    """Return the final recognition datagram for one turn.

    A09 stable segment id, A10 word timestamps, A11 speaker label with a
    confidence. Each is optional so an engine that cannot supply it omits the
    key rather than inventing a value -- a fabricated timestamp is worse than
    an absent one.
    """
    datagram: dict = {"final": text}
    if segment is not None:
        datagram["segment"] = _segment_id(segment)
        datagram["stable"] = True
    if words is not None:
        datagram["words"] = _words(words)
    if speaker is not None:
        datagram["speaker"] = _speaker(speaker)
    return datagram


def _words(raw: object) -> list:
    """A10: [{word, start_ms, end_ms}], monotonic and non-negative."""
    if not isinstance(raw, list):
        raise ProtocolError(
            f"'words' must be a list, got {type(raw).__name__}.")
    out = []
    previous_end = -1
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ProtocolError(f"word {index} must be an object.")
        word = item.get("word")
        start = item.get("start_ms")
        end = item.get("end_ms")
        if not isinstance(word, str) or not word:
            raise ProtocolError(f"word {index} needs a non-empty 'word'.")
        for name, value in (("start_ms", start), ("end_ms", end)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ProtocolError(
                    f"word {index} '{name}' must be a non-negative integer of "
                    f"milliseconds, got {value!r}.")
        if end < start:
            raise ProtocolError(
                f"word {index} ends at {end}ms before it starts at {start}ms.")
        if start < previous_end:
            raise ProtocolError(
                f"word {index} starts at {start}ms, before word {index - 1} "
                f"ended at {previous_end}ms; timestamps must not go backwards.")
        previous_end = end
        out.append({"word": word, "start_ms": start, "end_ms": end})
    return out


def _speaker(raw: object) -> dict:
    """A11: {label, confidence} with confidence in [0.0, 1.0]."""
    if not isinstance(raw, dict):
        raise ProtocolError(
            f"'speaker' must be an object, got {type(raw).__name__}.")
    label = raw.get("label")
    confidence = raw.get("confidence")
    if not isinstance(label, str) or not label or len(label) > MAX_ID_CHARS:
        raise ProtocolError(
            f"speaker label must be 1-{MAX_ID_CHARS} characters, got {label!r}.")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ProtocolError(
            "A11 requires a speaker confidence; a label without one cannot be "
            f"acted on. Got {confidence!r}.")
    if not 0.0 <= float(confidence) <= 1.0:
        raise ProtocolError(
            f"speaker confidence must be within [0.0, 1.0], got {confidence}.")
    return {"label": label, "confidence": float(confidence)}


def dictation_error(message: str, code: str | None = None,
                    segment: str | None = None) -> dict:
    """Return a dictation failure datagram, with a closed code when given.

    P12 applies to this channel too, and it was left prose-only when
    reply_error was closed. The code is OPTIONAL rather than defaulted, for one
    reason: the pinned regression test at tests/test_protocol.py:419 asserts
    that an error datagram has exactly the key {"error"}. Defaulting a code in
    would change that shipped wire shape, which is a contract change belonging
    to the successor seam freeze, not to this commit. Runtime callers pass one;
    the bare form is unchanged.

    ``segment`` is the job id, as partial and final datagrams already carry
    it. A receiver on SOCK_DGRAM has no end-of-stream to lean on, so without
    it a failure could not be joined to the dictation that failed (P11).
    """
    message = _cut_prose(message, MAX_ERROR_PROSE_CHARS)
    datagram: dict = {"error": message}
    if code is not None:
        if code not in ERROR_CODES:
            raise ProtocolError(
                f"unknown error code {code!r}. Use one of: "
                f"{', '.join(ERROR_CODES)}.")
        datagram["code"] = code
    if segment is not None:
        datagram["segment"] = _segment_id(segment)
    return datagram


def synthesis_chunk(sequence: int, *, pcm_bytes: int, sample_rate: int,
                    voice: str, model: str, seed: int | None = None,
                    final: bool = False, audio_fd: int | None = None,
                    media_type: str | None = None, byte_length: int | None = None,
                    sha256: str | None = None, **settings: object) -> dict:
    """Return one streamed synthesis chunk descriptor.

    A12 sequence, A13 voice provenance, A14 seed and settings. ``seed`` is
    included only when one is given: a clip that no seed produced carries none.
    Its settings say, as `seed_consumed` and `reproducible`, whether a seed
    reached the engine and whether identical input renders identical audio.
    The samples never ride in the JSON -- only their length, which
    check_audio_bytes bounds.

    A15: the playable audio arrives WITH the descriptor, not inside it. The
    daemon attaches one sealed, read-only canonical WAV by SCM_RIGHTS, and
    the descriptor names it: ``audio_fd`` is its index in that message's
    descriptor array (always 0), ``media_type`` is audio/wav, ``byte_length``
    is the WAV's size (pcm_bytes plus its 44-byte header) and ``sha256`` its
    digest. A subscriber reading with recvmsg gets the audio, byte-identical
    to what the local player was given, before the utterance completes. One
    reading with plain recv still gets this JSON intact; the kernel closes the
    descriptor it did not take. The four are optional so a descriptor with no
    audio attached can still be built, but each is checked when given.
    """
    if not isinstance(sequence, int) or isinstance(sequence, bool) or sequence < 0:
        raise ProtocolError(
            f"chunk 'sequence' must be a non-negative integer, got {sequence!r}.")
    if not isinstance(sample_rate, int) or isinstance(sample_rate, bool) or sample_rate <= 0:
        raise ProtocolError(
            f"chunk 'sample_rate' must be greater than zero, got {sample_rate!r}.")
    if not isinstance(voice, str) or not _VOICE_TOKEN.fullmatch(voice):
        raise ProtocolError(
            "chunk 'voice' must be 1-32 characters from [A-Za-z0-9_+-].")
    if not isinstance(model, str) or not model:
        raise ProtocolError("chunk 'model' must be a non-empty string.")
    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
        raise ProtocolError(f"chunk 'seed' must be an integer, got {seed!r}.")
    chunk: dict = {
        "sequence": sequence,
        "pcm_bytes": check_audio_bytes(pcm_bytes),
        "sample_rate": sample_rate,
        "voice": voice,
        "model": model,
        "final": bool(final),
    }
    if seed is not None:
        chunk["seed"] = seed
    # A15: the attached audio, each field checked when given.
    if audio_fd is not None:
        # An index into this message's SCM_RIGHTS array, which carries exactly
        # one descriptor.
        if not isinstance(audio_fd, int) or isinstance(audio_fd, bool) or audio_fd != 0:
            raise ProtocolError(
                f"chunk 'audio_fd' must be 0, the index of the one attached "
                f"descriptor, got {_echo(audio_fd)}.")
        chunk["audio_fd"] = audio_fd
    if media_type is not None:
        if media_type != AUDIO_MEDIA_TYPE:
            raise ProtocolError(
                f"chunk 'media_type' must be {AUDIO_MEDIA_TYPE!r}, got "
                f"{_echo(media_type)}.")
        chunk["media_type"] = media_type
    if byte_length is not None:
        if (not isinstance(byte_length, int) or isinstance(byte_length, bool)
                or byte_length < 0
                or (media_type == AUDIO_MEDIA_TYPE
                    and byte_length != chunk["pcm_bytes"] + WAV_HEADER_BYTES)):
            raise ProtocolError(
                f"chunk 'byte_length' must be the attached file's size -- "
                f"pcm_bytes plus the {WAV_HEADER_BYTES}-byte header for "
                f"{AUDIO_MEDIA_TYPE} -- got {_echo(byte_length)}.")
        chunk["byte_length"] = byte_length
    if sha256 is not None:
        if not isinstance(sha256, str) or not _SHA256_HEX.fullmatch(sha256):
            raise ProtocolError(
                f"chunk 'sha256' must be 64 lowercase hex digits, got "
                f"{_echo(sha256)}.")
        chunk["sha256"] = sha256
    if settings:
        chunk["settings"] = _synthesis_settings(settings)
    size = len(encode(chunk))
    if size > MAX_SYNTHESIS_DESCRIPTOR_BYTES:
        raise ProtocolError(
            f"chunk descriptor is {size} bytes; the limit is "
            f"{MAX_SYNTHESIS_DESCRIPTOR_BYTES}. A descriptor carries provenance "
            "and length, never payload.")
    return chunk


# A14: the settings a chunk descriptor may carry, as a CLOSED vocabulary with a
# type and a range for each. Keyword arguments used to pass straight through,
# so a 150,000-character string or a nested object was accepted and then made
# the descriptor too large to send. A descriptor is also bounded as a whole,
# far below any client's receive buffer.
SYNTHESIS_SETTING_KEYS = ("turn", "rate_wpm", "seed_consumed", "reproducible")
MAX_SYNTHESIS_DESCRIPTOR_BYTES = 2048
MAX_SYNTHESIS_RATE_WPM = 1000
# A15/A08: audio handed to a caller is a canonical WAV: 16-bit mono PCM behind
# util.write_wav's fixed 44-byte header.
AUDIO_MEDIA_TYPE = "audio/wav"
WAV_HEADER_BYTES = 44
_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")
# A job id as the daemon issues them: speak-N, listen-N, ingest-N.
_JOB_ID = re.compile(r"^(speak|listen|ingest)-[1-9][0-9]{0,11}$")


def _synthesis_settings(raw: dict) -> dict:
    """Return the settings of one descriptor, or raise on any key or value."""
    settings: dict = {}
    for key, value in raw.items():
        if key not in SYNTHESIS_SETTING_KEYS:
            raise ProtocolError(
                f"unknown synthesis setting {_echo(key)}. A chunk descriptor "
                f"carries only: {', '.join(SYNTHESIS_SETTING_KEYS)}.")
        if key == "turn":
            if not isinstance(value, str) or not _JOB_ID.fullmatch(value):
                raise ProtocolError(
                    f"synthesis setting 'turn' must be a job id such as "
                    f"'speak-1', got {_echo(value)}.")
        elif key == "rate_wpm":
            if (not isinstance(value, int) or isinstance(value, bool)
                    or not 0 <= value <= MAX_SYNTHESIS_RATE_WPM):
                raise ProtocolError(
                    f"synthesis setting 'rate_wpm' must be an integer from 0 "
                    f"to {MAX_SYNTHESIS_RATE_WPM}, got {_echo(value)}.")
        elif not isinstance(value, bool):
            raise ProtocolError(
                f"synthesis setting {key!r} must be true or false, got "
                f"{_echo(value)}.")
        settings[key] = value
    return settings
