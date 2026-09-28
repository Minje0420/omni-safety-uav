from __future__ import annotations

import hashlib
import hmac
import http.client
import importlib
import ipaddress
import ssl
import time
from dataclasses import replace
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Event, Lock, Thread
from typing import Callable, Protocol
from urllib.parse import urlsplit

from .capture_protocol import MAX_TOTAL_BYTES, CaptureEnvelope, decode_capture, encode_capture
from .buffering import LatestFrameBuffer
from .config import RemotePerceptionConfig
from .models import FrameStamp, ThreatObservation
from .protocol import DecodedPerceptionResult, decode_perception_result, encode_perception_result


MAX_HTTP_BODY_BYTES = MAX_TOTAL_BYTES + 128 * 1024
SIGNATURE_HEADER = "X-Omni-Signature"


class PerceptionBackend(Protocol):
    def infer(self, capture: CaptureEnvelope) -> tuple[ThreatObservation, ...]: ...


class PerceptionClient(Protocol):
    def infer(self, capture: CaptureEnvelope) -> DecodedPerceptionResult: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class RemoteWorkerStats:
    completed: int
    failed: int
    stale_before_dispatch: int


class RemoteInferenceWorker:
    """One-in-flight sender with a latest-only mailbox to prevent network backlog."""

    def __init__(
        self,
        client: PerceptionClient,
        config: RemotePerceptionConfig,
        on_result: Callable[[DecodedPerceptionResult], None],
        on_error: Callable[[Exception], None] | None = None,
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        self._client = client
        self._max_age_ns = int(config.dispatch_reject_after_ms * 1_000_000)
        self._on_result = on_result
        self._on_error = on_error or (lambda _error: None)
        self._clock_ns = clock_ns
        self._mailbox: LatestFrameBuffer[CaptureEnvelope] = LatestFrameBuffer()
        self._stopping = Event()
        self._thread: Thread | None = None
        self._completed = 0
        self._failed = 0
        self._stale = 0
        self._stats_lock = Lock()

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("remote inference worker already started")
        self._thread = Thread(target=self._run, name="remote-perception", daemon=True)
        self._thread.start()

    def submit(self, capture: CaptureEnvelope) -> bool:
        return self._mailbox.put(capture.sequence, capture)

    def close(self, timeout_s: float = 2.0) -> None:
        self._stopping.set()
        if self._thread is not None:
            self._thread.join(timeout_s)
            if self._thread.is_alive():
                raise TimeoutError("remote inference worker did not stop")
            self._thread = None
        self._client.close()

    @property
    def stats(self) -> RemoteWorkerStats:
        with self._stats_lock:
            return RemoteWorkerStats(self._completed, self._failed, self._stale)

    @property
    def mailbox_stats(self):
        return self._mailbox.stats

    def _run(self) -> None:
        while not self._stopping.is_set():
            item = self._mailbox.wait_take(0.05)
            if item is None:
                continue
            _, capture = item
            age_ns = self._clock_ns() - capture.capture_monotonic_ns
            if age_ns < 0 or age_ns > self._max_age_ns:
                with self._stats_lock:
                    self._stale += 1
                continue
            try:
                self._on_result(self._client.infer(capture))
                with self._stats_lock:
                    self._completed += 1
            except Exception as error:
                with self._stats_lock:
                    self._failed += 1
                self._on_error(error)


def _signature(key: bytes, body: bytes) -> str:
    return hmac.new(key, body, hashlib.sha256).hexdigest()


def _valid_signature(key: bytes, body: bytes, supplied: str | None) -> bool:
    return bool(supplied) and hmac.compare_digest(_signature(key, body), supplied)


class RemotePerceptionClient:
    """Persistent, authenticated HTTP client intended for a one-slot capture worker."""

    def __init__(
        self,
        endpoint: str,
        shared_key: bytes,
        timeout_s: float = 0.5,
        ca_file: str | None = None,
    ):
        parsed = urlsplit(endpoint)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("remote endpoint must be an http(s) URL")
        if len(shared_key) < 32:
            raise ValueError("remote shared key must contain at least 32 bytes")
        if parsed.scheme == "http" and not _is_loopback(parsed.hostname):
            raise ValueError("plain HTTP is allowed only for a loopback endpoint")
        self._parsed = parsed
        self._key = shared_key
        self._timeout_s = timeout_s
        self._ca_file = ca_file
        self._connection: http.client.HTTPConnection | None = None

    def _connect(self) -> http.client.HTTPConnection:
        if self._connection is None:
            port = self._parsed.port
            if self._parsed.scheme == "https":
                self._connection = http.client.HTTPSConnection(
                    self._parsed.hostname,
                    port,
                    timeout=self._timeout_s,
                    context=ssl.create_default_context(cafile=self._ca_file),
                )
            else:
                self._connection = http.client.HTTPConnection(
                    self._parsed.hostname, port, timeout=self._timeout_s
                )
        return self._connection

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def infer(self, capture: CaptureEnvelope) -> DecodedPerceptionResult:
        body = encode_capture(capture)
        path = self._parsed.path or "/v1/perception"
        if self._parsed.query:
            path += "?" + self._parsed.query
        try:
            connection = self._connect()
            connection.request(
                "POST",
                path,
                body=body,
                headers={
                    "Content-Type": "application/vnd.omni.capture-v1",
                    "Content-Length": str(len(body)),
                    SIGNATURE_HEADER: _signature(self._key, body),
                },
            )
            response = connection.getresponse()
            encoded = response.read(MAX_HTTP_BODY_BYTES + 1)
            if response.status != 200:
                raise RuntimeError(f"remote perception returned HTTP {response.status}")
            if len(encoded) > MAX_HTTP_BODY_BYTES:
                raise RuntimeError("remote perception response exceeds size limit")
            if not _valid_signature(self._key, encoded, response.getheader(SIGNATURE_HEADER)):
                raise RuntimeError("remote perception response signature is invalid")
            result = decode_perception_result(encoded, received_monotonic_ns=time.monotonic_ns())
            if (
                result.stamp.capture_id != capture.capture_id
                or result.stamp.sequence != capture.sequence
                or result.stamp.capture_monotonic_ns != capture.capture_monotonic_ns
            ):
                raise RuntimeError("remote response does not match capture request")
            return result
        except Exception:
            self.close()
            raise


def _is_loopback(hostname: str) -> bool:
    if hostname.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


class RemotePerceptionServer(HTTPServer):
    def __init__(self, address: tuple[str, int], backend: PerceptionBackend, shared_key: bytes):
        if len(shared_key) < 32:
            raise ValueError("remote shared key must contain at least 32 bytes")
        self.backend = backend
        self.shared_key = shared_key
        super().__init__(address, RemotePerceptionHandler)


class RemotePerceptionHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: RemotePerceptionServer

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/v1/perception":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "-1"))
        except ValueError:
            length = -1
        if length <= 0 or length > MAX_HTTP_BODY_BYTES:
            self.send_error(413)
            return
        body = self.rfile.read(length)
        if len(body) != length:
            self.send_error(400)
            return
        if not _valid_signature(
            self.server.shared_key, body, self.headers.get(SIGNATURE_HEADER)
        ):
            self.send_error(401)
            return
        try:
            capture = decode_capture(body)
            started_ns = time.monotonic_ns()
            observations = tuple(
                replace(
                    observation,
                    capture_id=capture.capture_id,
                    sequence=capture.sequence,
                    capture_monotonic_ns=capture.capture_monotonic_ns,
                    received_monotonic_ns=capture.capture_monotonic_ns,
                )
                for observation in self.server.backend.infer(capture)
            )
            finished_ns = time.monotonic_ns()
            # Remote monotonic time is diagnostic only. The client overwrites
            # received_monotonic_ns in its own onboard clock domain.
            stamp = FrameStamp(
                capture.capture_id,
                capture.sequence,
                capture.capture_monotonic_ns,
                capture.capture_monotonic_ns,
            )
            encoded = encode_perception_result(
                stamp,
                observations,
                remote_started_ns=started_ns,
                remote_finished_ns=finished_ns,
            )
        except Exception as error:
            payload = str(error).encode("utf-8")[:1024]
            self.send_response(422)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/vnd.omni.perception-v1+json")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header(SIGNATURE_HEADER, _signature(self.server.shared_key, encoded))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, _format: str, *_args: object) -> None:
        return


def load_backend(factory_spec: str) -> PerceptionBackend:
    """Load `package.module:factory`, keeping ML framework code outside the safety core."""
    module_name, separator, factory_name = factory_spec.partition(":")
    if not separator or not module_name or not factory_name:
        raise ValueError("backend must use package.module:factory syntax")
    factory: Callable[[], PerceptionBackend] = getattr(importlib.import_module(module_name), factory_name)
    return factory()
