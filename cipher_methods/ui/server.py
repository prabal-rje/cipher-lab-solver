"""Serve the built workspace and cancellable FP64 jobs on loopback.

File map:
- Job store: bounded background workers, subprocess isolation and cancellation.
- HTTP boundary: Host and Origin validation, job routes and static assets.
- Startup: loopback listener and CLI arguments.
"""

from __future__ import annotations

import argparse
import json
import logging
import mimetypes
import os
import re
import socket
import subprocess
import sys
from collections.abc import Sequence
from functools import cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from secrets import token_hex
from threading import Lock, Thread, Timer
from time import monotonic
from typing import TypeGuard
from urllib.parse import SplitResult, unquote, urlsplit

from attrs import define
from attrs import evolve as replace

from .protocol import (
    JOB_TIMEOUT,
    MAX_BODY,
    Progress,
    RequestError,
    Snapshot,
    SolveRequest,
    is_object,
    load_json,
    parse_request,
    pending,
    solve_body,
)

_LOG = logging.getLogger(__name__)
_LOOPBACK = frozenset({"localhost", "127.0.0.1"})
_JOB_ROUTE = re.compile(r"/api/jobs/([0-9a-f]{32})(/cancel)?")
_JOB_TTL = 900
_MAX_JOBS = 64
_MAX_ACTIVE = 2
_WORKER_FIELDS = frozenset(pending(1, 1))
_WORKER_ENV = (
    "PATH",
    "HOME",
    "USERPROFILE",
    "SYSTEMROOT",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TZ",
    "PYTHONPATH",
    "PYTHONHOME",
    "TMPDIR",
    "TEMP",
    "CUDA_VISIBLE_DEVICES",
    "LD_LIBRARY_PATH",
    "DYLD_LIBRARY_PATH",
    "CIPHER_LAB_GPU",
    "CIPHER_BUILD_DIR",
    "XDG_CACHE_HOME",
    "CXX",
)
_MODAL_ENV = (
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
    "MODAL_PROFILE",
    "MODAL_CONFIG_PATH",
    "MODAL_IMAGE_BUILDER_VERSION",
)


# === Job store ===


@define(frozen=True, slots=True)
class _Job:
    request_settings: tuple[int, int | None]
    started: float
    process: subprocess.Popen[str] | None
    completed: Snapshot | None = None
    finished: float = 0
    latest: Progress | None = None

    def snapshot(self) -> Snapshot:
        if self.completed:
            return self.completed
        if self.latest is not None:
            return {"status": "running", "progress": self.latest}
        return {
            "status": "running",
            "progress": pending(
                *self.request_settings,
                elapsed_ms=(monotonic() - self.started) * 1_000,
            ),
        }


def worker_environment(*, modal: bool) -> dict[str, str]:
    """Return the variables that one isolated worker process receives.

    Args:
        modal: Add the user's Modal account settings.

    Examples:
        >>> worker_environment(modal=False)["PYTHONUNBUFFERED"]
        '1'
    """
    names = (*_WORKER_ENV, *_MODAL_ENV) if modal else _WORKER_ENV
    environment = {key: os.environ[key] for key in names if key in os.environ}
    environment["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "2")
    environment["PYTHONUNBUFFERED"] = "1"
    return environment


def _launch(command: tuple[str, ...]) -> subprocess.Popen[str]:
    environment = worker_environment(modal=command[-1:] == ("--modal",))
    try:
        return subprocess.Popen(
            command,
            env=environment,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            encoding="utf-8",
            cwd=Path.cwd(),
        )
    finally:
        environment.clear()


def _has_progress(value: object) -> TypeGuard[Progress]:
    return is_object(value) and value.keys() == _WORKER_FIELDS


def _worker_progress(output: str) -> Progress:
    if len(output) > 12 * MAX_BODY:
        raise RuntimeError("Worker response exceeded its size limit.")
    progress: object = json.loads(output)
    if not _has_progress(progress):
        raise RuntimeError("Worker returned an invalid result.")
    return progress


def _signal_worker(process: subprocess.Popen[str], *, kill: bool = False) -> None:
    if process.poll() is not None:
        return
    try:
        process.kill() if kill else process.terminate()
    except ProcessLookupError:
        return


def _stop_worker(process: subprocess.Popen[str]) -> None:
    _signal_worker(process)
    timer = Timer(5, _signal_worker, args=(process,), kwargs={"kill": True})
    timer.daemon = True
    timer.start()


class _Jobs:
    def __init__(self, command: tuple[str, ...]) -> None:
        self._worker = command
        self._jobs: dict[str, _Job] = {}
        self._lock = Lock()

    def start(self, request: SolveRequest, *, modal: bool) -> Snapshot:
        with self._lock:
            now = monotonic()
            self._jobs = {
                key: job
                for key, job in self._jobs.items()
                if job.process is not None or job.finished + _JOB_TTL > now
            }
            active = sum(job.process is not None for job in self._jobs.values())
            if active >= _MAX_ACTIVE or len(self._jobs) >= _MAX_JOBS:
                raise RequestError("The solver is busy. Try again after a run finishes.", 429)
            try:
                process = _launch((*self._worker, "--modal") if modal else self._worker)
            except OSError as exc:
                raise RequestError("Could not start the solver process.", 503) from exc
            job = _Job((request.settings.restarts, request.settings.steps), now, process)
            identifier = token_hex(16)
            self._jobs[identifier] = job
            try:
                Thread(
                    target=self._finish,
                    args=(identifier, process, request),
                    daemon=True,
                    name="cipher-lab-solver",
                ).start()
            except RuntimeError as exc:
                _stop_worker(process)
                self._jobs.pop(identifier, None)
                raise RequestError("Could not schedule the solver process.", 503) from exc
            return {**job.snapshot(), "jobId": identifier}

    def get(self, identifier: str) -> Snapshot:
        with self._lock:
            job = self._lookup(identifier)
            return job.snapshot()

    def cancel(self, identifier: str) -> Snapshot:
        with self._lock:
            job = self._lookup(identifier)
            if job.completed or job.process is None:
                return job.snapshot()
            snapshot: Snapshot = {"status": "cancelled", "progress": job.snapshot()["progress"]}
            self._jobs[identifier] = replace(job, completed=snapshot, finished=monotonic())
            _stop_worker(job.process)
            return snapshot

    def close(self) -> None:
        with self._lock:
            for job in self._jobs.values():
                if job.process is not None:
                    _stop_worker(job.process)

    def _lookup(self, identifier: str) -> _Job:
        job = self._jobs.get(identifier)
        if job is None or (job.process is None and job.finished + _JOB_TTL <= monotonic()):
            raise RequestError("Job not found or expired.", 404)
        return job

    def _read_updates(
        self,
        identifier: str,
        process: subprocess.Popen[str],
        request: SolveRequest,
    ) -> Progress | None:
        assert process.stdin is not None and process.stdout is not None
        with process.stdin:
            process.stdin.write(
                json.dumps(solve_body(request), ensure_ascii=False, allow_nan=False)
            )
        result = None
        while line := process.stdout.readline(12 * MAX_BODY + 1):
            progress = _worker_progress(line)
            if progress["progress"] == 1:
                result = progress
                continue
            with self._lock:
                job = self._jobs[identifier]
                if job.completed is None:
                    self._jobs[identifier] = replace(job, latest=_checkpoint(job.latest, progress))
        return result

    def _collect(
        self,
        identifier: str,
        process: subprocess.Popen[str],
        request: SolveRequest,
    ) -> Snapshot | None:
        timer = Timer(JOB_TIMEOUT, _stop_worker, args=(process,))
        timer.daemon = True
        timer.start()
        try:
            result = self._read_updates(identifier, process, request)
            if process.wait() != 0 or result is None:
                return None
            return {"status": "done", "progress": result}
        except (OSError, ValueError, RuntimeError):
            _stop_worker(process)
            _LOG.warning("Solver process returned an unusable result.")
            return None
        finally:
            timer.cancel()

    def _finish(
        self,
        identifier: str,
        process: subprocess.Popen[str],
        request: SolveRequest,
    ) -> None:
        with process:
            completed = self._collect(identifier, process, request)
        with self._lock:
            job = self._jobs[identifier]
            failed: Snapshot = {
                "status": "error",
                "progress": job.snapshot()["progress"],
                "error": "The fit failed. Check your clues, widths and context budget.",
            }
            self._jobs[identifier] = replace(
                job,
                process=None,
                latest=None,
                completed=job.completed or completed or failed,
                finished=monotonic(),
            )


def _checkpoint(previous: Progress | None, update: Progress) -> Progress:
    if previous is None or previous["reading"] is None or update["reading"] is not None:
        return update
    return {
        **previous,
        "activeStep": update["activeStep"],
        "activeStart": update["activeStart"],
        "elapsedMs": update["elapsedMs"],
        "progress": update["progress"],
    }


@cache
def _health() -> dict[str, bool | str | None]:
    from importlib.util import find_spec

    tensor = find_spec("torch") is not None
    cuda = False
    gpu_name: str | None = None
    if tensor:
        try:
            from torch import cuda as torch_cuda

            cuda = torch_cuda.is_available()
            if cuda:
                gpu_name = str(torch_cuda.get_device_name(0))
        except (OSError, ImportError, RuntimeError):
            tensor = False
    return {
        "cpu": tensor,
        "cuda": cuda,
        "gpu_name": gpu_name,
    }


# === HTTP boundary ===


class _LocalServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        port: int,
        dist: Path,
        dev_port: int,
        extra_origins: frozenset[str],
        worker: tuple[str, ...],
        allow_modal: bool,
    ) -> None:
        self.allow_modal = allow_modal
        self.dist = dist.resolve()
        self.jobs = _Jobs(worker)
        bind = "0.0.0.0" if os.environ.get("CIPHER_LAB_CONTAINER_BIND") == "1" else "127.0.0.1"
        super().__init__((bind, port), _Handler)
        self.hosts = frozenset(
            name if self.server_port == 80 else f"{name}:{self.server_port}" for name in _LOOPBACK
        ) | frozenset(f"{name}:{self.server_port}" for name in _LOOPBACK)
        self.hosts |= frozenset(urlsplit(origin).netloc.lower() for origin in extra_origins)
        browser_ports = (dev_port, 4173, self.server_port)
        self.origins = extra_origins | frozenset(
            f"http://{name}" if number == 80 else f"http://{name}:{number}"
            for name in _LOOPBACK
            for number in browser_ports
        )

    def get_request(self) -> tuple[socket.socket, tuple[str, int]]:
        client, address = super().get_request()
        client.settimeout(15)
        return client, address

    def handle_error(self, request: object, client_address: object) -> None:
        _LOG.warning("A local HTTP request ended unexpectedly.")

    def server_close(self) -> None:
        self.jobs.close()
        super().server_close()


class _Handler(BaseHTTPRequestHandler):
    @property
    def _workspace(self) -> _LocalServer:
        server = self.server
        assert isinstance(server, _LocalServer)
        return server

    def log_message(self, format: str, *args: object) -> None:
        # Keep request text out of the console.
        return

    def send_error(
        self,
        code: int,
        message: str | None = None,
        explain: str | None = None,
    ) -> None:
        super().send_error(code, "Request could not be processed.", "Check the request format.")

    def _authorized(self) -> None:
        hosts = self.headers.get_all("Host", [])
        if len(hosts) != 1 or hosts[0].lower() not in self._workspace.hosts:
            raise RequestError("Use a configured server address.", 403)
        origins = self.headers.get_all("Origin", [])
        if len(origins) > 1 or (origins and origins[0] not in self._workspace.origins):
            raise RequestError("This browser origin is not allowed.", 403)

    def _headers(
        self,
        status: int,
        length: int,
        content_type: str,
        *,
        static: bool = False,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Length", str(length))
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-cache" if static else "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Vary", "Origin")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; worker-src 'self' blob:; font-src 'self'; "
            "manifest-src 'self'; connect-src 'self' https: http://127.0.0.1:* http://localhost:*; "
            "frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        )
        origin = self.headers.get("Origin")
        if origin in self._workspace.origins:
            self.send_header("Access-Control-Allow-Origin", origin)
            if self.command == "OPTIONS":
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
                if self.headers.get("Access-Control-Request-Private-Network") == "true":
                    self.send_header("Access-Control-Allow-Private-Network", "true")
        self.end_headers()

    def _json(self, status: int, payload: object) -> None:
        encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._headers(status, len(encoded), "application/json; charset=utf-8")
        if self.command != "HEAD":
            self.wfile.write(encoded)

    def _body(self) -> dict[str, object]:
        if self.headers.get("Transfer-Encoding"):
            raise RequestError("Use a fixed-length JSON body.")
        if self.headers.get_content_type() != "application/json":
            raise RequestError("Use application/json for requests.", 415)
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or not re.fullmatch(r"[0-9]{1,10}", lengths[0]):
            raise RequestError("A valid Content-Length header is required.", 411)
        length = int(lengths[0])
        if length > MAX_BODY:
            raise RequestError("The request exceeds the byte limit.", 413)
        data = self.rfile.read(length)
        if len(data) != length:
            raise RequestError("Incomplete request body.")
        body = load_json(data)
        if not is_object(body):
            raise RequestError("The request must be a JSON object.")
        return body

    def _route(self) -> SplitResult:
        try:
            route = urlsplit(self.path)
        except ValueError as exc:
            raise RequestError("Invalid request target.") from exc
        if route.netloc or route.scheme or route.fragment or route.query:
            raise RequestError("Invalid request target.")
        return route

    def _get(self, path: str) -> None:
        if path == "/api/health":
            self._json(200, {**_health(), "modal": self._workspace.allow_modal})
            return
        match = _JOB_ROUTE.fullmatch(path)
        if match and not match[2]:
            self._json(200, self._workspace.jobs.get(match[1]))
            return
        if path.startswith("/api/"):
            raise RequestError("API route not found.", 404)
        self._static_file(path)

    def _solve(self) -> Snapshot:
        body = self._body()
        via_modal = body.pop("viaModal", False)
        if not isinstance(via_modal, bool):
            raise RequestError("viaModal must be a boolean.")
        if via_modal and not self._workspace.allow_modal:
            raise RequestError("Start your server with cipher-lab ui --modal to use Modal.", 403)
        return self._workspace.jobs.start(parse_request(body), modal=via_modal)

    def _post(self, path: str) -> None:
        if path == "/api/solve":
            self._json(202, self._solve())
            return
        match = _JOB_ROUTE.fullmatch(path)
        if not match or not match[2]:
            raise RequestError("API route not found.", 404)
        if self.headers.get("Content-Length") not in (None, "0") and self._body():
            raise RequestError("Cancel requests accept an empty JSON object.")
        self._json(200, self._workspace.jobs.cancel(match[1]))

    def _options(self, path: str) -> None:
        if not self.headers.get("Origin"):
            raise RequestError("Preflight requires an Origin.")
        expected = "POST" if path == "/api/solve" or path.endswith("/cancel") else "GET"
        if path not in {"/api/health", "/api/solve"} and not _JOB_ROUTE.fullmatch(path):
            raise RequestError("API route not found.", 404)
        method = self.headers.get("Access-Control-Request-Method")
        requested = self.headers.get("Access-Control-Request-Headers", "")
        headers = {part.strip().lower() for part in requested.split(",")} - {""}
        if method != expected or headers - {"content-type"}:
            raise RequestError("This preflight is not allowed.", 403)
        self._headers(204, 0, "text/plain")

    def _static_file(self, path: str) -> None:
        try:
            relative = unquote(path, errors="strict").lstrip("/") or "index.html"
            dist = self._workspace.dist
            file = (dist / relative).resolve()
            if not file.is_relative_to(dist) or not file.is_file():
                raise RequestError(
                    "File not found. Build the workspace bundle before serving it.",
                    404,
                )
            content_type = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
            data = file.read_bytes()
            if file.name == "index.html":
                marker = b'<meta name="cipher-lab-server" content="local">'
                data = data.replace(b"</head>", marker + b"</head>", 1)
            self._headers(200, len(data), content_type, static=True)
            if self.command != "HEAD":
                self.wfile.write(data)
        except (ValueError, OSError) as exc:
            if isinstance(exc, RequestError):
                raise
            raise RequestError("File not found.", 404) from exc

    def _dispatch(self) -> None:
        try:
            self._authorized()
            path = self._route().path
            match self.command:
                case "GET" | "HEAD":
                    self._get(path)
                case "POST":
                    self._post(path)
                case "OPTIONS":
                    self._options(path)
                case _:
                    raise RequestError("Method not allowed.", 405)
        except RequestError as exc:
            self._json(exc.status, {"error": str(exc)})
        except TimeoutError:
            self._json(408, {"error": "Request timed out."})

    do_GET = _dispatch
    do_HEAD = _dispatch
    do_POST = _dispatch
    do_OPTIONS = _dispatch


# === Startup ===


def _default_dist() -> Path:
    package = Path(__file__).resolve().parent
    built = package / "dist"
    if built.is_dir():
        return built
    return package.parent.parent / "web" / "dist"


def _origin(value: str) -> str:
    try:
        url = urlsplit(value)
        if (
            url.scheme == "https"
            and url.hostname
            and value == f"https://{url.netloc}"
            and not url.username
            and not url.password
            and (url.port is None or url.port > 0)
        ):
            return value
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use an exact HTTPS origin.") from exc
    raise argparse.ArgumentTypeError("Use an exact HTTPS origin.")


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    dist: Path | None = None,
    dev_port: int = 5173,
    origins: Sequence[str] = (),
    worker: tuple[str, ...] | None = None,
    allow_modal: bool = False,
) -> _LocalServer:
    """Bind the static and JSON server to an IPv4 loopback port.

    Args:
        host: Localhost or 127.0.0.1.
        port: Local TCP port; zero lets the OS choose.
        dist: Built Vite bundle directory.
        dev_port: Allowed Vite development port on loopback.
        origins: Exact HTTPS origins that the server can accept.
        worker: Alternate process command for an isolated worker.
        allow_modal: Allow explicitly requested jobs on the local Modal profile.

    Examples:
        >>> try:
        ...     create_server("0.0.0.0", 0)
        ... except ValueError as error:
        ...     print(error)
        The workspace binds only to 127.0.0.1 or localhost.
    """
    if host not in _LOOPBACK:
        raise ValueError("The workspace binds only to 127.0.0.1 or localhost.")
    allowed = frozenset(_origin(origin) for origin in origins)
    command = worker or (sys.executable, "-B", "-m", f"{__package__}.worker")
    return _LocalServer(port, dist or _default_dist(), dev_port, allowed, command, allow_modal)


class _Arguments(argparse.Namespace):
    host: str
    port: int
    dist: Path | None
    dev_port: int
    allow_origin: list[str]
    modal: bool


def main(argv: Sequence[str] | None = None) -> int:
    """Run the loopback workspace command.

    Examples:
        >>> callable(main)
        True
    """
    parser = argparse.ArgumentParser(prog="cipher-lab ui", description="Open the local workspace.")
    parser.add_argument("--host", choices=sorted(_LOOPBACK), default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--dist", type=Path, help="path to the built Vite bundle")
    parser.add_argument("--dev-port", type=int, default=5173)
    parser.add_argument("--allow-origin", type=_origin, action="append", default=[])
    parser.add_argument(
        "--modal", action="store_true", help="Allow jobs on your configured Modal account."
    )
    args = parser.parse_args(argv, namespace=_Arguments())
    dist = args.dist or _default_dist()
    if not (dist / "index.html").is_file():
        raise ValueError("Run npm ci and npm run build in web/ before starting the interface.")
    with create_server(
        args.host,
        args.port,
        dist=dist,
        dev_port=args.dev_port,
        origins=args.allow_origin,
        allow_modal=args.modal,
    ) as server:
        print(f"Cipher Lab is available at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
