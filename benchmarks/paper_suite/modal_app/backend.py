"""The Modal backend of the launcher: spawn, poll and cancel calls of the app.

``run_on_modal`` starts the app with ``app.run()``, records the app ID in the ledger,
runs ``launch.dispatch`` and leaves the app. Leaving stops the app and every call that
still runs. Only the CLI's ``run --execute`` reaches this module.

``classify`` maps one ``FunctionCall.get(timeout=0)`` to a poll result:

- the builtin ``TimeoutError``: no result yet;
- ``FunctionTimeoutError``: the call hit its function timeout;
- ``FunctionCallError``: the worker raised (its message and traceback come back as text);
- ``InternalFailure``, another ``RemoteError`` or ``OutputExpiredError``: infrastructure;
- ``modal.exception.ConnectionError``: a client network error; poll again later.

Any other SDK error propagates, and ``dispatch`` then cancels the running calls.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from typing import Final

import modal
import modal.exception

from benchmarks.paper_suite.modal_app import launch
from benchmarks.paper_suite.modal_app.billing import Ledger
from benchmarks.paper_suite.modal_app.launch import Failed, Finished, Poll, Running
from benchmarks.paper_suite.spec import Resource

__all__ = ["ModalBackend", "classify", "run_on_modal"]

type _Function = modal.Function[[dict[str, object]], str, str]
_TRACEBACK_CHARS = 3000
DEFAULT_IMAGE_BUILDER_VERSION: Final = "2025.06"


def classify(get: Callable[[], str]) -> Poll:
    """Return the poll result of one non-blocking ``get``."""
    try:
        text = get()
    except TimeoutError:
        return Running()
    except modal.exception.ConnectionError:
        return Running()
    except modal.exception.FunctionTimeoutError as error:
        return Failed("timeout", str(error))
    except modal.exception.FunctionCallError as error:
        trace = error.remote_traceback[-_TRACEBACK_CHARS:]
        return Failed("solver", f"{error.exception_repr}\n{trace}")
    except (
        modal.exception.InternalFailure,
        modal.exception.RemoteError,
        modal.exception.OutputExpiredError,
    ) as error:
        return Failed("infrastructure", f"{type(error).__name__}: {error}")
    return Finished(text)


class ModalBackend:
    """``launch.Backend`` over the six functions of the running app."""

    def __init__(self, functions: Mapping[str, _Function]) -> None:
        self._functions = functions
        self._calls: dict[str, modal.FunctionCall[str]] = {}

    def spawn(self, resource: Resource, payload: Mapping[str, object]) -> str:
        """Spawn one call and return its call ID."""
        call = self._functions[resource].spawn(dict(payload))
        self._calls[call.object_id] = call
        return call.object_id

    def poll(self, call_id: str) -> Poll:
        """Return the state of a call without waiting."""
        return classify(lambda: self._calls[call_id].get(timeout=0))

    def cancel(self, call_id: str) -> None:
        """Cancel a call and stop its container."""
        self._calls[call_id].cancel(terminate_containers=True)


def _log(message: str) -> None:
    print(message, flush=True)


def run_on_modal(run: launch.Run, workers: launch.Workers, ledger: Ledger) -> launch.Outcome:
    """Start the app, dispatch the run and stop the app; record start and stop."""
    os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", DEFAULT_IMAGE_BUILDER_VERSION)
    from benchmarks.paper_suite.modal_app.app import app, functions

    clock = launch.SystemClock()
    try:
        with modal.enable_output(), app.run():
            ledger.append({"event": "session", "at": clock.now(), "app_id": app.app_id or ""})
            backend = ModalBackend(functions)
            return launch.dispatch(run, backend, workers, clock, ledger, log=_log)
    finally:
        ledger.append({"event": "stop", "at": clock.now()})
