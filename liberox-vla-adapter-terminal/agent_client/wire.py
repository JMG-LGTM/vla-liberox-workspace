"""Framed messages between the platform and an external agent policy.

A frame is a 4-byte big-endian header length, a UTF-8 JSON object and then the
raw bytes of the arrays that the header lists. There is no pickle on purpose: the
other end runs generated code and must never be able to execute anything here.
"""
from __future__ import annotations

import json
import math
import select
import socket
import struct
import time
from typing import Any, Callable, Mapping

import numpy as np

PROTOCOL_VERSION = 1
MAX_HEADER_BYTES = 1 << 20
ARRAY_DTYPES = ("uint8", "float32", "float64")
POLL_SECONDS = 0.1


class WireError(ValueError):
    """The peer sent something that is not a valid message."""


class PeerClosed(ConnectionError):
    """The peer closed the connection."""


def _reject_constant(value: str):
    raise WireError(f"JSON constant {value} is not allowed")


def encode(message: Mapping[str, Any], arrays: Mapping[str, np.ndarray] | None = None) -> bytes:
    specs, buffers = [], []
    for name, value in (arrays or {}).items():
        array = np.ascontiguousarray(value)
        if array.dtype.name not in ARRAY_DTYPES:
            raise WireError(f"Array {name!r} has unsupported dtype {array.dtype}")
        specs.append({"name": name, "dtype": array.dtype.name, "shape": list(array.shape)})
        buffers.append(array.tobytes())
    header = json.dumps({**message, "arrays": specs}, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if len(header) > MAX_HEADER_BYTES:
        raise WireError("Message header is too large")
    return b"".join((struct.pack(">I", len(header)), header, *buffers))


def _decode_header(raw: bytes, max_payload: int) -> tuple[dict[str, Any], list[tuple[str, np.dtype, tuple[int, ...], int]]]:
    try:
        message = json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise WireError(f"Invalid message header: {exc}") from exc
    if not isinstance(message, dict) or not isinstance(message.get("type"), str):
        raise WireError("A message must be a JSON object with a type")
    specs = message.pop("arrays", [])
    if not isinstance(specs, list):
        raise WireError("arrays must be a list")
    layout, names, total = [], set(), 0
    for spec in specs:
        if (not isinstance(spec, dict) or not isinstance(spec.get("name"), str) or spec["name"] in names
                or spec.get("dtype") not in ARRAY_DTYPES or not isinstance(spec.get("shape"), list)
                or len(spec["shape"]) > 4
                or any(type(size) is not int or size < 0 for size in spec["shape"])):
            raise WireError(f"Invalid array description: {spec!r}"[:200])
        names.add(spec["name"])
        dtype = np.dtype(spec["dtype"])
        size = math.prod(spec["shape"]) * dtype.itemsize
        total += size
        if total > max_payload:
            raise WireError(f"Message payload exceeds {max_payload} bytes")
        layout.append((spec["name"], dtype, tuple(spec["shape"]), size))
    return message, layout


class Channel:
    """Message transport over a connected stream socket.

    Waiting is sliced so that ``should_stop`` is honoured within ``POLL_SECONDS``.
    """

    def __init__(self, sock: socket.socket, *, max_payload: int):
        self.sock = sock
        self.max_payload = max_payload
        self._buffer = bytearray()
        sock.setblocking(False)

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass

    def _wait(self, *, write: bool, deadline: float | None, should_stop: Callable[[], bool] | None) -> bool:
        """Return False when a stop was requested; raise TimeoutError past the deadline."""
        while True:
            if should_stop is not None and should_stop():
                return False
            remaining = POLL_SECONDS if deadline is None else min(POLL_SECONDS, deadline - time.monotonic())
            if remaining <= 0:
                raise TimeoutError
            ready = select.select([] if write else [self.sock], [self.sock] if write else [], [], remaining)
            if ready[0] or ready[1]:
                return True

    def send(self, message: Mapping[str, Any], arrays: Mapping[str, np.ndarray] | None = None, *,
             timeout: float | None = None, should_stop: Callable[[], bool] | None = None) -> bool:
        view = memoryview(encode(message, arrays))
        deadline = None if timeout is None else time.monotonic() + timeout
        while view:
            if not self._wait(write=True, deadline=deadline, should_stop=should_stop):
                return False
            try:
                view = view[self.sock.send(view[:1 << 18]):]
            except (BlockingIOError, InterruptedError):
                continue
            except OSError as exc:
                raise PeerClosed(f"Connection closed while sending: {exc}") from exc
        return True

    def _fill(self, size: int, deadline: float | None, should_stop: Callable[[], bool] | None) -> bool:
        while len(self._buffer) < size:
            if not self._wait(write=False, deadline=deadline, should_stop=should_stop):
                return False
            try:
                data = self.sock.recv(1 << 18)
            except (BlockingIOError, InterruptedError):
                continue
            except OSError as exc:
                raise PeerClosed(f"Connection lost: {exc}") from exc
            if not data:
                raise PeerClosed("Connection closed by the peer")
            self._buffer += data
        return True

    def receive(self, *, timeout: float | None = None, should_stop: Callable[[], bool] | None = None,
                ) -> tuple[dict[str, Any], dict[str, np.ndarray]] | None:
        """Return the next message, or None when a stop was requested while waiting."""
        deadline = None if timeout is None else time.monotonic() + timeout
        if not self._fill(4, deadline, should_stop):
            return None
        header_size = struct.unpack(">I", self._buffer[:4])[0]
        if not 2 <= header_size <= MAX_HEADER_BYTES:
            raise WireError(f"Invalid message header size: {header_size}")
        if not self._fill(4 + header_size, deadline, should_stop):
            return None
        message, layout = _decode_header(bytes(self._buffer[4:4 + header_size]), self.max_payload)
        end = 4 + header_size + sum(size for *_, size in layout)
        if not self._fill(end, deadline, should_stop):
            return None
        arrays, offset = {}, 4 + header_size
        for name, dtype, shape, size in layout:
            arrays[name] = np.frombuffer(bytes(self._buffer[offset:offset + size]), dtype=dtype).reshape(shape)
            offset += size
        del self._buffer[:end]
        return message, arrays
