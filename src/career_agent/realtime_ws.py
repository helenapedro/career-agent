"""Minimal synchronous WebSocket client for the Realtime API.

The provider code in this service deliberately uses only the standard
library (``urllib`` for HTTP), and the Realtime API is WebSocket-only
for server-to-server use, so this module implements the small subset
of RFC 6455 the synthesis call needs: the HTTP upgrade handshake,
masked client text frames, server text frames (including fragmented
messages), ping/pong, and close. No extensions, no compression, no
binary messages.

Failures raise ``WebSocketHandshakeError`` (HTTP status and body,
for provider error mapping) or ``WebSocketError``. Message content
is never logged here.
"""

from __future__ import annotations

import base64
import os
import socket
import ssl
import struct
from urllib.parse import urlparse


class WebSocketError(Exception):
    """Transport or protocol failure on the WebSocket connection."""


class WebSocketHandshakeError(WebSocketError):
    """The upgrade handshake was rejected with an HTTP response."""
    def __init__(self, status: int, body: bytes) -> None:
        super().__init__(f"websocket handshake failed (HTTP {status})")
        self.status = status
        self.body = body


_OPCODE_CONTINUATION = 0x0
_OPCODE_TEXT = 0x1
_OPCODE_CLOSE = 0x8
_OPCODE_PING = 0x9
_OPCODE_PONG = 0xA
_MAX_FRAME_BYTES = 16 * 1024 * 1024


class WebSocketConnection:
    """One client WebSocket connection, text messages only."""
    def __init__(self, sock: socket.socket) -> None:
        self._sock = sock
        self._buffer = b""
    def __enter__(self) -> "WebSocketConnection":
        return self
    def __exit__(self, *exc: object) -> bool:
        self.close()
        return False
    def set_timeout(self, seconds: float) -> None:
        self._sock.settimeout(max(seconds, 0.001))
    def send_text(self, text: str) -> None:
        self._send_frame(_OPCODE_TEXT, text.encode("utf-8"))
    def recv_text(self) -> str:
        """The next complete text message, answering pings on the way."""
        fragments: list[bytes] = []
        while True:
            fin, opcode, payload = self._recv_frame()
            if opcode == _OPCODE_PING:
                self._send_frame(_OPCODE_PONG, payload)
                continue
            if opcode == _OPCODE_PONG:
                continue
            if opcode == _OPCODE_CLOSE:
                raise WebSocketError("websocket closed by the provider")
            if opcode == _OPCODE_TEXT or opcode == _OPCODE_CONTINUATION:
                fragments.append(payload)
                if fin:
                    try:
                        return b"".join(fragments).decode("utf-8")
                    except UnicodeDecodeError as exc:
                        raise WebSocketError(
                            "websocket message was not utf-8"
                        ) from exc
                continue
            raise WebSocketError(f"unexpected websocket opcode {opcode}")
    def close(self) -> None:
        try:
            self._send_frame(_OPCODE_CLOSE, b"")
        except (OSError, WebSocketError):
            pass
        try:
            self._sock.close()
        except OSError:
            pass
    def _send_frame(self, opcode: int, payload: bytes) -> None:
        mask = os.urandom(4)
        header = bytearray([0x80 | opcode])
        length = len(payload)
        if length < 126:
            header.append(0x80 | length)
        elif length <= 0xFFFF:
            header.append(0x80 | 126)
            header += struct.pack("!H", length)
        else:
            header.append(0x80 | 127)
            header += struct.pack("!Q", length)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        try:
            self._sock.sendall(bytes(header) + mask + masked)
        except OSError as exc:
            raise WebSocketError("websocket send failed") from exc
    def _recv_exact(self, count: int) -> bytes:
        while len(self._buffer) < count:
            try:
                chunk = self._sock.recv(65536)
            except (TimeoutError, socket.timeout) as exc:
                raise TimeoutError("websocket receive timed out") from exc
            except OSError as exc:
                raise WebSocketError("websocket receive failed") from exc
            if not chunk:
                raise WebSocketError("websocket closed by the provider")
            self._buffer += chunk
        data, self._buffer = self._buffer[:count], self._buffer[count:]
        return data
    def _recv_frame(self) -> tuple[bool, int, bytes]:
        first, second = self._recv_exact(2)
        fin = bool(first & 0x80)
        opcode = first & 0x0F
        masked = bool(second & 0x80)
        length = second & 0x7F
        if length == 126:
            length = struct.unpack("!H", self._recv_exact(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", self._recv_exact(8))[0]
        if length > _MAX_FRAME_BYTES:
            raise WebSocketError("websocket frame over the size cap")
        mask = self._recv_exact(4) if masked else None
        payload = self._recv_exact(length) if length else b""
        if mask is not None:
            payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        return fin, opcode, payload


def connect_websocket(
    url: str, *, headers: dict[str, str], timeout_seconds: float
) -> WebSocketConnection:
    """Open a client WebSocket to ``url`` (ws:// or wss://)."""
    parsed = urlparse(url)
    if parsed.scheme not in ("ws", "wss") or not parsed.hostname:
        raise WebSocketError("websocket url is not usable")
    port = parsed.port or (443 if parsed.scheme == "wss" else 80)
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    try:
        sock = socket.create_connection(
            (parsed.hostname, port), timeout=timeout_seconds
        )
        if parsed.scheme == "wss":
            sock = ssl.create_default_context().wrap_socket(
                sock, server_hostname=parsed.hostname
            )
    except (TimeoutError, socket.timeout) as exc:
        raise TimeoutError("websocket connect timed out") from exc
    except OSError as exc:
        raise WebSocketError("websocket connect failed") from exc
    sock.settimeout(timeout_seconds)
    key = base64.b64encode(os.urandom(16)).decode("ascii")
    lines = [
        f"GET {path} HTTP/1.1",
        f"Host: {parsed.hostname}",
        "Upgrade: websocket",
        "Connection: Upgrade",
        f"Sec-WebSocket-Key: {key}",
        "Sec-WebSocket-Version: 13",
    ]
    lines += [f"{name}: {value}" for name, value in headers.items()]
    try:
        sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("ascii"))
        response = b""
        while b"\r\n\r\n" not in response:
            chunk = sock.recv(65536)
            if not chunk:
                raise WebSocketError("websocket handshake closed early")
            response += chunk
            if len(response) > _MAX_FRAME_BYTES:
                raise WebSocketError("websocket handshake over the size cap")
    except (TimeoutError, socket.timeout) as exc:
        sock.close()
        raise TimeoutError("websocket handshake timed out") from exc
    except (OSError, WebSocketError):
        sock.close()
        raise
    head, _, rest = response.partition(b"\r\n\r\n")
    status_line = head.split(b"\r\n", 1)[0].decode("ascii", "replace")
    parts = status_line.split(" ", 2)
    status = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
    if status != 101:
        sock.close()
        raise WebSocketHandshakeError(status, rest)
    connection = WebSocketConnection(sock)
    connection._buffer = rest
    return connection
