"""Minimal typing stub for Modal's GPU and Dockerfile-based CPU runners."""

from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import Protocol, Self

class _FilePatterns(Protocol):
    def __invert__(self) -> Self: ...
    def __call__(self, path: Path) -> bool: ...

class _Image(Protocol):
    def env(self, vars: dict[str, str]) -> Self: ...
    def apt_install(self, *packages: str) -> Self: ...
    def pip_install(self, *packages: str) -> Self: ...
    def add_local_python_source(
        self, *modules: str, ignore: Callable[[Path], bool] = ...
    ) -> Self: ...
    def add_local_file(
        self, local_path: str | Path, remote_path: str, *, copy: bool = False
    ) -> Self: ...

class _Images(Protocol):
    def debian_slim(self, *, python_version: str) -> _Image: ...
    def from_dockerfile(
        self,
        path: str | Path,
        *,
        context_dir: str | Path | None = None,
        add_python: str | None = None,
        build_args: dict[str, str] = ...,
        ignore: Sequence[str] | Callable[[Path], bool] = ...,
    ) -> _Image: ...

class ModalFunctionCall[R](Protocol):
    def get(self, timeout: float | None = None, *, index: int = 0) -> R: ...
    def cancel(self, terminate_containers: bool = False) -> None: ...

class ModalFunction[**P, R](Protocol):
    def remote(self, *args: P.args, **kwargs: P.kwargs) -> R: ...
    def spawn(self, *args: P.args, **kwargs: P.kwargs) -> ModalFunctionCall[R]: ...
    def with_options(
        self,
        *,
        cpu: float | tuple[float, float] | None = None,
        memory: int | tuple[int, int] | None = None,
        timeout: int | None = None,
        max_containers: int | None = None,
        retries: int | None = None,
        scaledown_window: int | None = None,
    ) -> Self: ...
    def starmap(
        self,
        input_iterator: Iterable[Sequence[object]],
        *,
        order_outputs: bool = True,
        return_exceptions: bool = False,
    ) -> Iterator[R | BaseException]: ...

class _Decorator(Protocol):
    def __call__[**P, R](self, fn: Callable[P, R], /) -> ModalFunction[P, R]: ...

class _Endpoint(Protocol):
    def __call__[F: Callable[..., object]](self, fn: F, /) -> F: ...

class ModalApp(Protocol):
    def function(
        self,
        *,
        image: _Image,
        gpu: str | None = None,
        cpu: float | tuple[float, float] | None = None,
        memory: int | tuple[int, int] | None = None,
        timeout: int = 300,
        startup_timeout: int | None = None,
        max_containers: int | None = None,
        retries: int | None = None,
        scaledown_window: int | None = None,
    ) -> _Decorator: ...
    def local_entrypoint(self) -> _Endpoint: ...

class _Modal(Protocol):
    Image: _Images
    def FilePatternMatcher(self, *patterns: str) -> _FilePatterns: ...
    def App(self, name: str) -> ModalApp: ...

modal: _Modal | None
