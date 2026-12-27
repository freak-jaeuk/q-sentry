"""Minimal HTTP server that imitates an IP camera, for tests.

Serves an MP4 file (H.264) in real time over HTTP, looping forever, in one of the forms cameras and
recorders use: ``mjpeg`` (multipart/x-mixed-replace, no timestamps; every 4th of the first 200 pictures
of the file, scaled to 640 x 360, ``fps`` of them a second), ``ts`` (MPEG-TS), ``flv``, ``mp4``
(fragmented), ``h264`` (bare stream, no timestamps) and ``hls`` (a playlist of 2 s MPEG-TS segments).
Every connection starts with the first picture of the file (``hls``: with the playlist of the last
10 s); the timestamps go on over connections, except those of ``mp4``, which start at 0 each time.
With a user and a password it asks for HTTP Basic authentication.

Fault injection for tests:

* ``stop()`` / ``start()`` take the camera off the network and bring it back on the same port,
  ``drop_clients()`` closes all client connections, ``status`` (401, 404, 503) answers every request
  with that error.
* ``hold()`` stops sending (a network that stalls; TCP stays open) until ``release()``. What the
  camera made meanwhile then comes at once, or with ``release(lost=True)`` never comes (``hls``: it
  stays in the playlist).
* ``freeze()`` stops the encoder of an ``hls`` camera while its server keeps answering with the last
  playlist, ``end()`` also closes that playlist (``#EXT-X-ENDLIST``), ``resume()`` starts a new one, with
  ``after_next_answer=True`` as soon as someone has got the old one once more.
* ``lead_s``: a connection starts with this much of older video at once; ``join_s``: it starts this long
  after a keyframe (``ts``; the others start with one); ``piece_s``: the video comes in pieces of this
  length; ``end_after_s``: the server closes each connection after this time; ``event``: the ``hls``
  playlist keeps every segment (type EVENT); ``cut_s``: the ``hls`` segments begin this long after a
  keyframe; ``answer_s``: an ``hls`` server takes this long to answer for a segment; ``listed``: its playlist
  names so many of them (5).
* ``sound=True`` (not for ``mjpeg`` and ``h264``) adds a sound track, and ``pictures_stop()`` ends the pictures
  of the running connections (``hls``: of the segments to come) while the sound goes on, with ``for_good=True``
  also those of all later connections.
* ``restart_encoder(mpegts_start_pid="512")`` (``ts`` and ``hls``): from the next keyframe on another encoder
  sends the video, on the same connections. These are the FFmpeg options of its muxer.

This is test infrastructure written for this project; it is not part of the product.

CLI:  python3 tools/http_sim_camera.py --file clip.mp4 --form flv --port 8080 [--user u --password p]
"""

from __future__ import annotations

import argparse
import base64
import itertools
import math
import socket
import threading
import time
from fractions import Fraction
from pathlib import Path

import av

TICKS = 90_000
SEGMENT_S = 2.0  # of the HLS camera; the clip needs a keyframe at every multiple of it
PLAYLIST_SEGMENTS = 5
SOUND_RATE, SOUND_STEP = 48_000, 1024  # samples a second and in one packet (AAC)
FORMS = {  # content type, FFmpeg muxer and its options
    "ts": ("video/mp2t", "mpegts", {"mpegts_flags": "+pat_pmt_at_frames"}),
    "flv": ("video/x-flv", "flv", {"flvflags": "no_duration_filesize"}),
    "mp4": ("video/mp4", "mp4", {"movflags": "frag_every_frame+empty_moov+default_base_moof"}),
    "h264": ("video/h264", "h264", {}),
    "mjpeg": ("multipart/x-mixed-replace; boundary=frame", None, {}),
    "hls": ("application/vnd.apple.mpegurl", "mpegts", {"mpegts_flags": "+pat_pmt_at_frames"}),
}


class _Buffer:
    """A write-only file object for a muxer; ``take()`` returns what was written since the last call."""

    def __init__(self) -> None:
        self._parts: list[bytes] = []

    def write(self, data) -> int:
        self._parts.append(bytes(data))
        return len(data)

    def take(self) -> bytes:
        out, self._parts = b"".join(self._parts), []
        return out


def read_clip(path: str) -> tuple[list[tuple[float, float, float, bool, bytes]], float]:
    """((pts_s, dts_s, duration_s, keyframe, data) of every packet, length in seconds)."""
    out = []
    with av.open(path) as c:
        s = c.streams.video[0]
        tb = float(s.time_base)
        for p in c.demux(s):
            if p.size and p.pts is not None:
                dts = p.dts if p.dts is not None else p.pts
                out.append((p.pts * tb, dts * tb, (p.duration or 0) * tb, bool(p.is_keyframe), bytes(p)))
    start = out[0][1]
    out = [(pts - start, dts - start, dur, key, data) for pts, dts, dur, key, data in out]
    return out, max(pts + dur for pts, _, dur, _, _ in out)


def encode_jpegs(path: str, n: int, size: tuple[int, int]) -> list[bytes]:
    """Every 4th picture of the clip as a JPEG, at most ``n``."""
    enc = av.CodecContext.create("mjpeg", "w")
    enc.width, enc.height = size
    enc.pix_fmt, enc.time_base = "yuvj422p", Fraction(1, 25)
    out: list[bytes] = []
    with av.open(path) as c:
        for i, frame in enumerate(c.decode(video=0)):
            if i % 4 == 0:
                picture = frame.reformat(*size, enc.pix_fmt)
                picture.pts, picture.time_base = len(out), enc.time_base
                out += [bytes(p) for p in enc.encode(picture)]
            if len(out) >= n:
                break
    return out


def encode_silence() -> bytes:
    """One packet of silent AAC (mono)."""
    enc = av.CodecContext.create("aac", "w")
    enc.sample_rate, enc.layout, enc.format = SOUND_RATE, "mono", "fltp"
    out = []
    for i in range(4):
        frame = av.AudioFrame(format="fltp", layout="mono", samples=SOUND_STEP)
        frame.planes[0].update(bytes(frame.planes[0].buffer_size))
        frame.sample_rate, frame.pts = SOUND_RATE, i * SOUND_STEP
        out += enc.encode(frame)
    return bytes(out[-1])


class HttpCamera:
    """HTTP camera simulator bound to 127.0.0.1:port."""

    def __init__(self, file: str, form: str = "mjpeg", port: int = 0, *, user: str | None = None,
                 password: str | None = None, fps: float = 10.0, chunked: bool = False,
                 lead_s: float = 0.0, join_s: float = 0.0, piece_s: float = 0.0, end_after_s: float = math.inf,
                 history_s: float = 10.0, event: bool = False, cut_s: float = 0.0, sound: bool = False,
                 answer_s: float = 0.0, listed: int | None = None) -> None:
        if sound and form in ("mjpeg", "h264"):
            raise ValueError(f"the form {form} has no sound")
        self.file, self.form, self.port = str(file), form, port
        self.user, self.password = user, password
        self.fps, self.chunked, self.lead_s, self.piece_s, self.end_after_s = fps, chunked, lead_s, piece_s, end_after_s
        self.event, self.cut_s, self.join_s, self.answer_s = event, cut_s, join_s, answer_s
        self.listed = listed or PLAYLIST_SEGMENTS
        self._silence = encode_silence() if sound else b""
        self.status = 200
        self.connections = 0  # answered with video (hls: with a playlist)
        self.requests: list[str] = []  # request lines
        self._type, self._muxer, self._options = FORMS[form]
        self._clip, self._clip_s = read_clip(self.file)
        self._jpegs = encode_jpegs(self.file, 50, (640, 360)) if form == "mjpeg" else []
        self._boot = time.monotonic() - history_s  # media time 0: the camera has run for this long
        self._lock = threading.Lock()
        self._clients: set[socket.socket] = set()
        self._listener: socket.socket | None = None
        self._accept_thread: threading.Thread | None = None
        self._held = threading.Event()
        self._lost_until = 0.0  # media made before this monotonic time is not sent
        self._frozen_at: float | None = None
        self._ended = self._back_soon = False
        self._picture_stops = 0
        self._pictures = True
        self._first_segment = 0
        self._cut_lock = threading.Lock()
        self._cutter = self._cut_segments()
        self._segments: dict[int, bytes] = {}
        self._next_segment = 0

    # ------------------------------------------------------------ media
    def _packets(self, offset_s: float):
        """The clip again and again, its timestamps going on from ``offset_s``."""
        for n in itertools.count():
            base = offset_s + n * self._clip_s
            for pts, dts, dur, key, data in self._clip:
                yield pts + base, dts + base, dur, key, data

    def _muxed(self, offset_s: float):
        """(media time, bytes) of a container stream."""
        while True:
            offset_s = yield from self._encoder(offset_s)

    def _encoder(self, offset_s: float):
        """The same from one encoder; returns the media time at which the next one begins."""
        buf, stops, options = _Buffer(), self._picture_stops, self._options
        out = av.open(buf, "w", format=self._muxer,
                      options={**options, **({"max_interleave_delta": "1"} if self._silence else {})})
        with av.open(self.file) as c:
            stream = out.add_stream_from_template(c.streams.video[0])
        sound = out.add_stream("aac", rate=SOUND_RATE, layout="mono") if self._silence else None
        n = math.ceil(offset_s * SOUND_RATE / SOUND_STEP)  # the next packet of sound
        for pts, dts, dur, key, data in self._packets(offset_s):
            if key and self._options is not options:
                return dts
            while sound is not None and n * SOUND_STEP / SOUND_RATE <= dts:
                p = av.Packet(self._silence)
                p.time_base, p.stream = Fraction(1, SOUND_RATE), sound
                p.pts = p.dts = n * SOUND_STEP
                p.duration = SOUND_STEP
                out.mux(p)
                yield n * SOUND_STEP / SOUND_RATE, buf.take()
                n += 1
            if self._picture_stops != stops or not self._pictures:
                continue
            p = av.Packet(data)
            p.time_base = Fraction(1, TICKS)
            p.pts, p.dts, p.duration = round(pts * TICKS), round(dts * TICKS), round(dur * TICKS)
            p.is_keyframe, p.stream = key, stream
            out.mux(p)
            yield dts, buf.take()

    def _parts(self):
        """(media time, bytes) from now on, for one connection."""
        now = time.monotonic() - self._boot
        if self.form != "mjpeg":
            yield from ((t, data) for t, data in self._muxed(now - self.lead_s - self.join_s) if t >= now - self.lead_s)
            return
        for i in itertools.count():
            jpeg = self._jpegs[i % len(self._jpegs)]
            head = f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n".encode()
            yield now - self.lead_s + i / self.fps, head + jpeg + b"\r\n"

    def _cut_segments(self):
        """The bytes of one ``hls`` segment after the other."""
        part, end = [], SEGMENT_S + self.cut_s
        for t, data in self._muxed(0.0):
            if t > end - 1e-6:
                yield b"".join(part)
                part, end = [], end + SEGMENT_S
            part.append(data)

    def _complete(self) -> int:
        """How many segments the camera has made."""
        now = time.monotonic() if self._frozen_at is None else self._frozen_at
        return int((now - self._boot - self.cut_s) / SEGMENT_S)

    def _segment(self, k: int) -> bytes | None:
        """Segment ``k``, or None when there is no such one (any more)."""
        with self._cut_lock:
            while self._next_segment <= k < self._complete():
                self._segments[self._next_segment] = next(self._cutter)
                if not self.event:
                    self._segments.pop(self._next_segment - 2 * self.listed, None)
                self._next_segment += 1
            return self._segments.get(k)

    def _playlist(self) -> bytes:
        done = self._complete()
        first = max(self._first_segment, 0 if self.event else done - self.listed)
        lines = ["#EXTM3U", "#EXT-X-VERSION:3", f"#EXT-X-TARGETDURATION:{math.ceil(SEGMENT_S)}",
                 f"#EXT-X-MEDIA-SEQUENCE:{first}"] + ["#EXT-X-PLAYLIST-TYPE:EVENT"] * self.event
        for k in range(first, done):
            lines += [f"#EXTINF:{SEGMENT_S:.3f},", f"segment{k}.ts"]
        if self._ended:
            lines.append("#EXT-X-ENDLIST")
        return ("\n".join(lines) + "\n").encode()

    # ------------------------------------------------------------ connections
    def _authorized(self, head: str) -> bool:
        if not self.user:
            return True
        wanted = base64.b64encode(f"{self.user}:{self.password}".encode()).decode()
        return any(line.lower().startswith("authorization: basic ") and line.split(" ", 2)[2].strip() == wanted
                   for line in head.split("\r\n"))

    def _serve(self, sock: socket.socket) -> None:
        try:
            head = b""
            while b"\r\n\r\n" not in head:
                chunk = sock.recv(4096)
                if not chunk:
                    return
                head += chunk
            text = head.decode("utf-8", "replace")
            line = text.split("\r\n")[0]
            self.requests.append(line)
            self._wait_released(sock)
            if self.status != 200 or not self._authorized(text):
                code = self.status if self.status != 200 else 401
                ask = 'WWW-Authenticate: Basic realm="camera"\r\n' if code == 401 else ""
                sock.sendall(f"HTTP/1.1 {code} Error\r\n{ask}Content-Length: 0\r\nConnection: close\r\n\r\n".encode())
            elif self.form == "hls":
                self._answer_hls(sock, line.split(" ")[1])
            else:
                self._stream(sock)
        except OSError:
            pass
        finally:
            with self._lock:
                self._clients.discard(sock)
            _close(sock)

    def _answer_hls(self, sock: socket.socket, path: str) -> None:
        name = path.split("?")[0].rsplit("/", 1)[-1]
        if name.startswith("segment"):
            time.sleep(self.answer_s)
            body, kind = self._segment(int(name[7:-3])), "video/mp2t"
            if body is None:
                sock.sendall(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                return
        else:
            body, kind = self._playlist(), self._type
            self.connections += 1
        head = f"HTTP/1.1 200 OK\r\nContent-Type: {kind}\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n"
        sock.sendall(head.encode() + body)
        if self._back_soon and not name.startswith("segment"):
            self.resume()

    def _stream(self, sock: socket.socket) -> None:
        self.connections += 1
        length = "Transfer-Encoding: chunked\r\n" if self.chunked else ""
        sock.sendall(f"HTTP/1.1 200 OK\r\nContent-Type: {self._type}\r\n{length}Connection: close\r\n\r\n".encode())
        start = time.monotonic() - self._boot
        for t, data in self._parts():
            due = t if self.piece_s <= 0 else start + (math.floor((t - start) / self.piece_s) + 1) * self.piece_s
            delay = self._boot + due - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            if t - start >= self.end_after_s:
                if self.chunked:
                    sock.sendall(b"0\r\n\r\n")
                return
            self._wait_released(sock)
            if self._boot + t < self._lost_until:
                continue
            sock.sendall(b"%x\r\n%s\r\n" % (len(data), data) if self.chunked else data)

    def _wait_released(self, sock: socket.socket) -> None:
        while self._held.is_set():
            time.sleep(0.01)
            with self._lock:
                if sock not in self._clients:
                    raise OSError("closed")

    # ------------------------------------------------------------ lifecycle
    def start(self) -> "HttpCamera":
        lst = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        lst.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        lst.bind(("127.0.0.1", self.port))
        lst.listen(16)
        self.port = lst.getsockname()[1]
        self._listener = lst
        self._accept_thread = threading.Thread(target=self._accept, args=(lst,), daemon=True, name="http-sim-accept")
        self._accept_thread.start()
        return self

    def _accept(self, lst: socket.socket) -> None:
        while True:
            try:
                sock, _ = lst.accept()
            except OSError:
                return
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with self._lock:
                self._clients.add(sock)
            threading.Thread(target=self._serve, args=(sock,), daemon=True, name="http-sim-client").start()

    def url(self, path: str | None = None, with_credentials: bool = True) -> str:
        cred = f"{self.user}:{self.password}@" if (self.user and with_credentials) else ""
        path = path or {"mjpeg": "video.mjpg", "hls": "live.m3u8"}.get(self.form, f"live.{self.form}")
        return f"http://{cred}127.0.0.1:{self.port}/{path}"

    def stop(self) -> None:
        """Take the camera off the network: close the listener (``shutdown`` wakes its thread) and every client."""
        lst, self._listener = self._listener, None
        if lst is not None:
            _close(lst)
            self._accept_thread.join(timeout=2)
        self.drop_clients()

    # ------------------------------------------------------------ fault injection
    def drop_clients(self) -> None:
        with self._lock:
            clients, self._clients = self._clients, set()
        for sock in clients:
            _close(sock)

    def hold(self) -> None:
        self._held.set()

    def release(self, lost: bool = False) -> None:
        if lost:
            self._lost_until = time.monotonic()
        self._held.clear()

    def pictures_stop(self, for_good: bool = False) -> None:
        if not self._silence:
            raise ValueError("without sound nothing is left: use hold()")
        self._picture_stops += 1
        self._pictures = not for_good

    def restart_encoder(self, **options: str) -> None:
        if self._muxer != "mpegts":
            raise ValueError(f"the form {self.form} has no other encoder")
        self._options = {**self._options, **options}

    def freeze(self) -> None:
        self._frozen_at = time.monotonic()

    def end(self) -> None:
        self._frozen_at = self._frozen_at or time.monotonic()
        self._ended = True

    def resume(self, after_next_answer: bool = False) -> None:
        self._back_soon = after_next_answer
        if not after_next_answer:
            self._frozen_at, self._ended = None, False
            self._first_segment = self._complete()


def _close(sock: socket.socket) -> None:
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    sock.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--file", required=True)
    ap.add_argument("--form", choices=sorted(FORMS), default="mjpeg")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--fps", type=float, default=10.0, help="pictures per second of the mjpeg form")
    ap.add_argument("--user")
    ap.add_argument("--password")
    args = ap.parse_args()
    cam = HttpCamera(args.file, args.form, args.port, user=args.user, password=args.password, fps=args.fps).start()
    print(f"serving {Path(args.file).name} at {cam.url(with_credentials=False)}", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        cam.stop()


if __name__ == "__main__":
    main()
