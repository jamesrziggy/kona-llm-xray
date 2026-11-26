"""
kipc.py - Zero-copy Python IPC client for real C Kona (`k -i <port> script.k`).

Wire protocol (C Kona src/ts.h M1 header + _bd/_db binary format):
  - 16-byte header: [1 = little-endian, 0 x6, d = 0 set / 1 get / 2 reply, int64 payload length]
  - int64 atom (1, v) | float64 atom (2, v) | symbol (4, name + NUL, padded to 8) | nil (6, 0)
  - int64 vector (-1, n, ...) | float64 vector (-2, n, ...) | char vector (-3, n, bytes + NUL, padded to 8)
  - general list (0, n, items...) | dictionary (5, n, entries) where each entry is (key_sym; val; nil)

Important C Kona rule:
  Every symbol / dict key MUST be <= 7 ASCII characters (C Kona writes longer symbols unpadded on wire).
"""
import socket
import struct
import time
import numpy as np


def _pad(n: int) -> int:
    return (n + 7) // 8 * 8


def _sym(s: str) -> bytes:
    b = s.encode("ascii") + b"\0"
    return b + b"\0" * (_pad(len(b)) - len(b))


def _enc(x, out: list):
    """Encode Python/NumPy object in C Kona's binary wire format (zero-copy memoryviews for arrays)."""
    if isinstance(x, (bool, np.bool_)):
        x = int(x)
    if isinstance(x, (int, np.integer)):
        out.append(struct.pack("<qq", 1, int(x)))
    elif isinstance(x, (float, np.floating)):
        out.append(struct.pack("<qd", 2, float(x)))
    elif isinstance(x, str):
        if len(x) > 7:
            raise ValueError(f"C Kona symbol {x!r} is longer than 7 characters")
        out.append(struct.pack("<q", 4) + _sym(x))
    elif isinstance(x, np.ndarray):
        a = np.ascontiguousarray(x.reshape(-1), dtype="<i8" if x.dtype.kind in "iub" else "<f8")
        out.append(struct.pack("<qq", -1 if a.dtype.kind == "i" else -2, len(a)))
        out.append(memoryview(a).cast("B"))
    elif isinstance(x, dict):
        out.append(struct.pack("<qq", 5, len(x)))
        for k, v in x.items():
            out.append(struct.pack("<qq", 0, 3))
            _enc(str(k), out)
            _enc(v, out)
            out.append(struct.pack("<qq", 6, 0))
    elif isinstance(x, (list, tuple)):
        out.append(struct.pack("<qq", 0, len(x)))
        for v in x:
            _enc(v, out)
    else:
        raise TypeError(f"Unsupported type for C Kona IPC: {type(x)}")
    return out


def enc(x) -> bytes:
    return b"".join(_enc(x, []))


def dec(b: bytes, i: int = 0):
    t = struct.unpack_from("<q", b, i)[0]
    if t == 1:
        return struct.unpack_from("<q", b, i + 8)[0], i + 16
    if t == 2:
        return struct.unpack_from("<d", b, i + 8)[0], i + 16
    if t == 4:
        e = b.index(b"\0", i + 8)
        return b[i + 8:e].decode("ascii"), i + 8 + max(8, e + 1 - (i + 8))
    if t == 6:
        return None, i + 16
    n = struct.unpack_from("<q", b, i + 8)[0]
    if t == -1:
        return np.frombuffer(b, "<i8", n, i + 16).copy(), i + 16 + 8 * n
    if t == -2:
        return np.frombuffer(b, "<f8", n, i + 16).copy(), i + 16 + 8 * n
    if t == -3:
        return b[i + 16:i + 16 + n].decode("utf-8", "replace"), i + 16 + _pad(n + 1)
    if t == 0:
        out, j = [], i + 16
        for _ in range(n):
            v, j = dec(b, j)
            out.append(v)
        return out, j
    if t == 5:
        out, j = {}, i + 16
        for _ in range(n):
            e, j = dec(b, j)
            out[e[0]] = e[1]
        return out, j
    raise ValueError(f"Unknown C Kona wire type tag: {t}")


class KonaError(Exception):
    pass


class Kona:
    """Blocking localhost TCP client for a C Kona server started with `k -i <port> script.k`."""

    def __init__(self, port: int, timeout: float = 30.0, tries: int = 120):
        for _ in range(tries):
            try:
                self.s = socket.create_connection(("127.0.0.1", port), timeout=timeout)
                break
            except OSError:
                time.sleep(0.1)
        else:
            raise KonaError(f"Could not reach C Kona on 127.0.0.1:{port}")
        self.s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.timeout = timeout

    def _recv(self, n: int) -> bytes:
        buf = bytearray(n)
        view, got = memoryview(buf), 0
        while got < n:
            chunk = self.s.recv_into(view[got:])
            if chunk == 0:
                raise KonaError("C Kona closed the IPC connection")
            got += chunk
        return bytes(buf)

    def get(self, payload, timeout: float = None):
        """Send payload to C Kona (.m.g handler) and return decoded reply."""
        parts = _enc(payload, [])
        self.s.settimeout(timeout or self.timeout)
        try:
            total_len = sum(len(q) if isinstance(q, bytes) else q.nbytes for q in parts)
            self.s.sendall(struct.pack("<B6xBq", 1, 1, total_len))
            for q in parts:
                self.s.sendall(q)
            hdr = self._recv(16)
            reply, _ = dec(self._recv(struct.unpack_from("<q", hdr, 8)[0]))
        except socket.timeout:
            raise KonaError(f"C Kona timed out after {timeout or self.timeout:.0f}s")
        except OSError as e:
            raise KonaError(f"Socket error talking to C Kona: {e}")
        if not isinstance(reply, list) or len(reply) != 2:
            raise KonaError(f"Unexpected C Kona reply structure: {reply!r}")
        if reply[0]:
            raise KonaError(f"C Kona runtime error: {reply[1]}")
        if reply[1] is None:
            raise KonaError("C Kona returned nil (unhandled error inside K; dropped to debug prompt)")
        if isinstance(reply[1], dict) and "bad" in reply[1]:
            raise KonaError(f"C Kona door refused payload: {reply[1]['bad']}")
        return reply[1]

    def close(self):
        try:
            self.s.close()
        except Exception:
            pass
