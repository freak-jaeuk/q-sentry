"""Minimal RTSP server that imitates an IP camera, for tests (H.264 only).

Serves an MP4 file in real time over RTSP with RTP over TCP (interleaved), looping forever.
It implements just what an FFmpeg/PyAV client needs: OPTIONS, DESCRIBE (SDP with
sprop-parameter-sets), SETUP (TCP interleaved only), PLAY, GET_PARAMETER/SET_PARAMETER
keep-alives and TEARDOWN, plus optional HTTP Basic authentication.

Fault injection for tests: ``pause_media(s)`` stops sending media (a hung camera),
``drop_clients()`` closes all client connections, ``stop()`` / ``start()`` takes the camera
off the network and brings it back on the same port, ``corrupt_next(n)`` damages payloads.

This is test infrastructure written for this project; it is not part of the product.

CLI:  python3 tools/rtsp_sim_camera.py --file clip.mp4 --port 8554 [--user u --password p]
"""

from __future__ import annotations

import argparse
import base64
import itertools
import logging
import random
import socket
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import av

log = logging.getLogger("rtsp_sim")
MTU_PAYLOAD = 1400


@dataclass
class _AccessUnit:
    nals: list[bytes]
    pts_s: float
    dts_s: float
    keyframe: bool


def _parse_avcc(extradata: bytes) -> tuple[int, list[bytes], list[bytes]]:
    if not extradata or extradata[0] != 1:
        raise ValueError("expected avcC extradata (H.264 in MP4)")
    length_size = (extradata[4] & 0x03) + 1
    pos = 5
    n_sps = extradata[pos] & 0x1F
    pos += 1
    sps = []
    for _ in range(n_sps):
        (n,) = struct.unpack(">H", extradata[pos:pos + 2])
        sps.append(extradata[pos + 2:pos + 2 + n])
        pos += 2 + n
    n_pps = extradata[pos]
    pos += 1
    pps = []
    for _ in range(n_pps):
        (n,) = struct.unpack(">H", extradata[pos:pos + 2])
        pps.append(extradata[pos + 2:pos + 2 + n])
        pos += 2 + n
    return length_size, sps, pps


class _Media:
    """Reads access units from an MP4 file (decode order), looping with timestamp offsets."""

    def __init__(self, path: str) -> None:
        self.path = path
        with av.open(path) as c:
            s = c.streams.video[0]
            if s.codec_context.name != "h264":
                raise ValueError("rtsp_sim_camera serves H.264 only")
            self.length_size, self.sps, self.pps = _parse_avcc(bytes(s.codec_context.extradata))

    def access_units(self):
        offset = 0.0
        while True:
            last_end = 0.0
            with av.open(self.path) as c:
                s = c.streams.video[0]
                tb = float(s.time_base)
                for pkt in c.demux(s):
                    if pkt.size == 0 or pkt.pts is None:
                        continue
                    data = bytes(pkt)
                    nals, pos = [], 0
                    while pos + self.length_size <= len(data):
                        n = int.from_bytes(data[pos:pos + self.length_size], "big")
                        pos += self.length_size
                        nals.append(data[pos:pos + n])
                        pos += n
                    pts_s = pkt.pts * tb + offset
                    dts_s = (pkt.dts if pkt.dts is not None else pkt.pts) * tb + offset
                    dur = (pkt.duration or 0) * tb
                    last_end = max(last_end, pts_s + dur)
                    yield _AccessUnit(nals, pts_s, dts_s, bool(pkt.is_keyframe))
            offset = last_end if last_end > offset else offset + 1.0


class _Client(threading.Thread):
    def __init__(self, server: "SimCamera", sock: socket.socket, addr) -> None:
        super().__init__(daemon=True, name=f"rtsp-sim-client-{addr[1]}")
        self.server = server
        self.sock = sock
        self.addr = addr
        self.session = f"{random.getrandbits(32):08X}"
        self._send_lock = threading.Lock()
        self._playing = threading.Event()
        self._closed = threading.Event()
        self._sender: threading.Thread | None = None
        self.seq = random.getrandbits(16)
        self.ssrc = random.getrandbits(32)
        self.ts_base = random.getrandbits(32)

    # ------------------------------------------------------------ I/O helpers
    def _send(self, data: bytes) -> None:
        with self._send_lock:
            self.sock.sendall(data)

    def close(self) -> None:
        self._closed.set()
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass

    def _reply(self, code: int, reason: str, cseq: str, headers: dict | None = None, body: bytes = b"") -> None:
        lines = [f"RTSP/1.0 {code} {reason}", f"CSeq: {cseq}", "Server: qsentry-rtsp-sim"]
        for k, v in (headers or {}).items():
            lines.append(f"{k}: {v}")
        if body:
            lines.append(f"Content-Length: {len(body)}")
        self._send(("\r\n".join(lines) + "\r\n\r\n").encode() + body)

    def _authorized(self, headers: dict) -> bool:
        if not self.server.user:
            return True
        value = headers.get("authorization", "")
        if not value.lower().startswith("basic "):
            return False
        try:
            user, _, password = base64.b64decode(value[6:]).decode().partition(":")
        except Exception:
            return False
        return user == self.server.user and password == self.server.password

    # ------------------------------------------------------------ request loop
    def run(self) -> None:
        buf = b""
        try:
            while not self._closed.is_set():
                chunk = self.sock.recv(65536)
                if not chunk:
                    break
                buf += chunk
                while buf:
                    if buf[:1] == b"$":  # interleaved RTCP from the client
                        if len(buf) < 4:
                            break
                        n = struct.unpack(">H", buf[2:4])[0]
                        if len(buf) < 4 + n:
                            break
                        buf = buf[4 + n:]
                        continue
                    end = buf.find(b"\r\n\r\n")
                    if end < 0:
                        break
                    head = buf[:end].decode("utf-8", "replace")
                    headers = {}
                    lines = head.split("\r\n")
                    for line in lines[1:]:
                        k, _, v = line.partition(":")
                        headers[k.strip().lower()] = v.strip()
                    n = int(headers.get("content-length", "0") or 0)
                    if len(buf) < end + 4 + n:
                        break
                    buf = buf[end + 4 + n:]
                    self._on_request(lines[0], headers)
        except OSError:
            pass
        finally:
            self._playing.clear()
            self.close()
            self.server._forget(self)

    def _on_request(self, request_line: str, headers: dict) -> None:
        method, url = (request_line.split(" ") + ["", ""])[:2]
        cseq = headers.get("cseq", "0")
        if method == "OPTIONS":
            self._reply(200, "OK", cseq, {"Public": "OPTIONS, DESCRIBE, SETUP, PLAY, TEARDOWN, GET_PARAMETER, SET_PARAMETER"})
            return
        if method in ("DESCRIBE", "SETUP", "PLAY") and not self._authorized(headers):
            self._reply(401, "Unauthorized", cseq, {"WWW-Authenticate": 'Basic realm="qsentry-sim"'})
            return
        if method == "DESCRIBE":
            sdp = self.server.sdp().encode()
            base = url if url.endswith("/") else url + "/"
            self._reply(200, "OK", cseq, {"Content-Type": "application/sdp", "Content-Base": base}, sdp)
        elif method == "SETUP":
            transport = headers.get("transport", "")
            if "TCP" not in transport.upper():
                self._reply(461, "Unsupported Transport", cseq)
                return
            self._reply(200, "OK", cseq, {"Transport": "RTP/AVP/TCP;unicast;interleaved=0-1",
                                          "Session": f"{self.session};timeout=60"})
        elif method == "PLAY":
            self._reply(200, "OK", cseq, {"Session": self.session, "Range": "npt=0.000-",
                                          "RTP-Info": f"url={url};seq={self.seq};rtptime={self.ts_base}"})
            if self._sender is None:
                self._playing.set()
                self._sender = threading.Thread(target=self._stream, daemon=True, name="rtsp-sim-sender")
                self._sender.start()
        elif method in ("GET_PARAMETER", "SET_PARAMETER"):
            self._reply(200, "OK", cseq, {"Session": self.session})
        elif method == "TEARDOWN":
            self._reply(200, "OK", cseq, {"Session": self.session})
            self.close()
        else:
            self._reply(405, "Method Not Allowed", cseq)

    # ------------------------------------------------------------ media
    def _rtp(self, payload: bytes, ts: int, marker: bool) -> bytes:
        header = struct.pack(">BBHII", 0x80, (0x80 if marker else 0) | 96, self.seq & 0xFFFF, ts & 0xFFFFFFFF, self.ssrc)
        self.seq = (self.seq + 1) & 0xFFFF
        if self.server._take_corruption() and len(payload) > 8:
            payload = payload[:4] + bytes(b ^ 0xFF for b in payload[4:12]) + payload[12:]
        packet = header + payload
        return b"$\x00" + struct.pack(">H", len(packet)) + packet

    def _packetize(self, nal: bytes, ts: int, last_nal: bool) -> list[bytes]:
        if len(nal) <= MTU_PAYLOAD:
            return [self._rtp(nal, ts, last_nal)]
        out = []
        indicator = (nal[0] & 0xE0) | 28
        nal_type = nal[0] & 0x1F
        body = nal[1:]
        chunks = [body[i:i + MTU_PAYLOAD - 2] for i in range(0, len(body), MTU_PAYLOAD - 2)]
        for i, chunk in enumerate(chunks):
            start, end = i == 0, i == len(chunks) - 1
            header = (0x80 if start else 0) | (0x40 if end else 0) | nal_type
            out.append(self._rtp(bytes([indicator, header]) + chunk, ts, last_nal and end))
        return out

    def _stream(self) -> None:
        t0 = time.monotonic()
        first = newest = None
        media = self.server.media
        for au in media.access_units():
            if self._closed.is_set():
                return
            newest = au.pts_s if newest is None else max(newest, au.pts_s)
            due_s = newest if self.server.at_once else au.dts_s
            first = due_s if first is None else first
            while self.server.paused_until > time.monotonic() and not self._closed.is_set():
                time.sleep(0.05)
                t0 += 0.05  # a hung camera resumes later rather than bursting
            due = t0 + (due_s - first)
            delay = due - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            ts = self.ts_base + int(round(au.pts_s * 90000))
            nals = list(au.nals)
            if au.keyframe:
                nals = media.sps + media.pps + nals
            frames = []
            for i, nal in enumerate(nals):
                if nal:
                    frames.extend(self._packetize(nal, ts, i == len(nals) - 1))
            try:
                self._send(b"".join(frames))
            except OSError:
                return


class SimCamera:
    """RTSP camera simulator bound to 127.0.0.1:port.

    It sends the pictures evenly. ``at_once``: each when it has been taken, and B-frames together with the
    later picture that they need, as a camera does that encodes faster than it takes pictures.
    """

    def __init__(self, file: str, port: int = 0, user: str | None = None, password: str | None = None,
                 at_once: bool = False) -> None:
        self.media = _Media(str(file))
        self.at_once = at_once
        self.port = port
        self.user = user
        self.password = password
        self.paused_until = 0.0
        self._corrupt = 0
        self._lock = threading.Lock()
        self._clients: set[_Client] = set()
        self._listener: socket.socket | None = None
        self._accept_thread: threading.Thread | None = None
        self.connections = 0

    def sdp(self) -> str:
        sps, pps = self.media.sps[0], self.media.pps[0]
        b64 = lambda b: base64.b64encode(b).decode()
        return "\r\n".join([
            "v=0", f"o=- {random.getrandbits(31)} 1 IN IP4 127.0.0.1", "s=qsentry simulated camera",
            "c=IN IP4 0.0.0.0", "t=0 0", "a=range:npt=0-", "a=control:*",
            "m=video 0 RTP/AVP 96", "a=rtpmap:96 H264/90000",
            f"a=fmtp:96 packetization-mode=1;profile-level-id={sps[1:4].hex()};sprop-parameter-sets={b64(sps)},{b64(pps)}",
            "a=control:trackID=0", "",
        ])

    # ------------------------------------------------------------ lifecycle
    def start(self) -> "SimCamera":
        lst = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        lst.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        lst.bind(("127.0.0.1", self.port))
        lst.listen(16)
        self.port = lst.getsockname()[1]
        self._listener = lst
        self._accept_thread = threading.Thread(target=self._accept, args=(lst,), daemon=True, name="rtsp-sim-accept")
        self._accept_thread.start()
        return self

    def _accept(self, lst: socket.socket) -> None:
        while True:
            try:
                sock, addr = lst.accept()
            except OSError:
                return
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            client = _Client(self, sock, addr)
            with self._lock:
                self._clients.add(client)
                self.connections += 1
            client.start()

    def _forget(self, client: _Client) -> None:
        with self._lock:
            self._clients.discard(client)

    def url(self, path: str = "cam", with_credentials: bool = True) -> str:
        cred = f"{self.user}:{self.password}@" if (self.user and with_credentials) else ""
        return f"rtsp://{cred}127.0.0.1:{self.port}/{path}"

    def stop(self) -> None:
        """Take the camera off the network: close the listener and every client.

        ``shutdown`` is required: on Linux, closing a listening socket does not wake a thread
        blocked in ``accept()``, and the kernel keeps accepting connections until it returns.
        """
        if self._listener is not None:
            try:
                self._listener.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                self._listener.close()
            except OSError:
                pass
            self._listener = None
            if self._accept_thread is not None:
                self._accept_thread.join(timeout=2)
        self.drop_clients()

    # ------------------------------------------------------------ fault injection
    def drop_clients(self) -> None:
        with self._lock:
            clients = list(self._clients)
        for c in clients:
            c.close()

    def pause_media(self, seconds: float) -> None:
        self.paused_until = time.monotonic() + seconds

    def corrupt_next(self, n: int) -> None:
        with self._lock:
            self._corrupt += n

    def _take_corruption(self) -> bool:
        if not self._corrupt:
            return False
        with self._lock:
            if self._corrupt > 0:
                self._corrupt -= 1
                return True
        return False

    def client_count(self) -> int:
        with self._lock:
            return len(self._clients)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--file", required=True)
    ap.add_argument("--port", type=int, default=8554)
    ap.add_argument("--user")
    ap.add_argument("--password")
    args = ap.parse_args()
    cam = SimCamera(args.file, args.port, args.user, args.password).start()
    print(f"serving {Path(args.file).name} at {cam.url(with_credentials=False)} (any path)", flush=True)
    try:
        for _ in itertools.count():
            time.sleep(1)
    except KeyboardInterrupt:
        cam.stop()


if __name__ == "__main__":
    main()
