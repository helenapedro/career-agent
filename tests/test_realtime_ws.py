"""Frame-level tests for the minimal WebSocket client.

A socketpair stands in for the provider: server frames are built
by hand (unmasked, as RFC 6455 requires of servers) and client
frames are parsed back, including the mask.
"""

from __future__ import annotations

import socket
import struct

import pytest

from career_agent.realtime_ws import WebSocketConnection, WebSocketError


def _server_frame(opcode: int, payload: bytes, fin: bool = True) -> bytes:
    header = bytearray([(0x80 if fin else 0) | opcode])
    if len(payload) < 126:
        header.append(len(payload))
    elif len(payload) <= 0xFFFF:
        header.append(126)
        header += struct.pack("!H", len(payload))
    else:
        header.append(127)
        header += struct.pack("!Q", len(payload))
    return bytes(header) + payload


def _pair() -> tuple[WebSocketConnection, socket.socket]:
    client_sock, server_sock = socket.socketpair()
    return WebSocketConnection(client_sock), server_sock


def test_recv_text_reads_a_server_message() -> None:
    connection, server = _pair()
    server.sendall(_server_frame(0x1, b'{"type": "session.created"}'))
    assert connection.recv_text() == '{"type": "session.created"}'


def test_recv_text_reassembles_fragments_and_answers_ping() -> None:
    connection, server = _pair()
    server.sendall(_server_frame(0x9, b"hb"))
    server.sendall(_server_frame(0x1, b'{"type": ', fin=False))
    server.sendall(_server_frame(0x0, b'"x"}'))
    assert connection.recv_text() == '{"type": "x"}'
    pong = server.recv(1024)
    assert pong[0] == 0x8A  # FIN + pong opcode
    assert pong[1] & 0x80  # client frames are masked
    mask = pong[2:6]
    payload = bytes(b ^ mask[i % 4] for i, b in enumerate(pong[6:]))
    assert payload == b"hb"


def test_send_text_masks_and_frames_long_payloads() -> None:
    connection, server = _pair()
    text = "x" * 300
    connection.send_text(text)
    raw = b""
    while len(raw) < 4 + 4 + 300:
        raw += server.recv(4096)
    assert raw[0] == 0x81
    assert raw[1] == 0x80 | 126
    assert struct.unpack("!H", raw[2:4])[0] == 300
    mask = raw[4:8]
    payload = bytes(b ^ mask[i % 4] for i, b in enumerate(raw[8:]))
    assert payload.decode() == text


def test_close_frame_and_eof_are_errors() -> None:
    connection, server = _pair()
    server.sendall(_server_frame(0x8, b""))
    with pytest.raises(WebSocketError):
        connection.recv_text()

    connection, server = _pair()
    server.close()
    with pytest.raises(WebSocketError):
        connection.recv_text()
