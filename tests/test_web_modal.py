"""Run the installed Modal endpoint locally with an in-memory GPU stand-in."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from collections.abc import AsyncIterator
from secrets import token_hex
from typing import cast
from unittest.mock import MagicMock, Mock

import pytest

from cipher_methods.ui.protocol import Snapshot, parse_request, pending
from cipher_methods.ui.server import worker_environment

pytest.importorskip("modal")
pytest.importorskip("fastapi")

from cipher_methods.ui import modal_app


class _Request:
    def __init__(self, body: dict[str, object], bearer: str) -> None:
        self.headers = {"content-type": "application/json", "authorization": f"Bearer {bearer}"}
        self._data = json.dumps(body).encode()

    async def stream(self) -> AsyncIterator[bytes]:
        yield self._data


def _send(body: dict[str, object], bearer: str, status: int = 200) -> Snapshot:
    reply = asyncio.run(modal_app.endpoint.local(_Request(body, bearer)))
    assert reply.status_code == status
    return cast(Snapshot, json.loads(reply.body))


def test_user_endpoint_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    bearer = token_hex(16)
    monkeypatch.setenv("CIPHER_LAB_JOB_SIGNING_KEY", token_hex(32))
    monkeypatch.setenv("CIPHER_LAB_ENDPOINT_TOKEN", bearer)
    gpu, calls, updates = Mock(), Mock(), Mock()
    monkeypatch.setattr(modal_app, "_updates", updates)
    monkeypatch.setattr(modal_app, "_gpu", gpu)
    monkeypatch.setattr(modal_app.modal, "FunctionCall", calls)
    gpu.spawn.return_value.object_id = "fc-" + token_hex(16)
    body: dict[str, object] = {
        "action": "start",
        "ciphertext": "101",
        "reference": "ab ba ab",
        "clues": {"1": "b"},
        "settings": {"lmOrder": 4, "charContexts": 1024},
    }
    _send(body, "", 401)
    gpu.spawn.assert_not_called()
    queued = _send(body, bearer, 202)
    request = parse_request(gpu.spawn.call_args.args[0])
    assert request.settings.use_squarem
    assert (request.settings.lm_order, request.settings.char_contexts) == (4, 1024)
    assert request.clues == (("1", "b"),)
    assert "jobId" in queued
    identifier = queued["jobId"]
    _send({"action": "poll", "jobId": identifier + "0"}, bearer, 404)
    calls.from_id.assert_not_called()
    call = calls.from_id.return_value
    call.get.side_effect = [TimeoutError(), pending(4, 32, device="cuda")]
    step = pending(100, 1000, device="cuda")
    step.update(activeStart=1, activeStep=12, progress=0.00012)
    updates.get_many.return_value = [step]
    running = _send({"action": "poll", "jobId": identifier}, bearer)
    assert running["status"] == "running" and running["progress"] == step
    updates.get_many.assert_called_once_with(
        64, block=False, partition=gpu.spawn.return_value.object_id
    )
    assert _send({"action": "poll", "jobId": identifier}, bearer)["status"] == "done"
    assert _send({"action": "cancel", "jobId": identifier}, bearer)["status"] == "cancelled"
    call.cancel.assert_called_once_with(terminate_containers=True)
    updates.clear.assert_called_with(partition=gpu.spawn.return_value.object_id)


def test_local_modal_bridge_preserves_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    queue, call, report = Mock(), Mock(), Mock()
    app = MagicMock()
    monkeypatch.setattr(modal_app.modal, "App", app)
    monkeypatch.setattr(modal_app, "_updates", queue)
    app.return_value.function.return_value.return_value.spawn.return_value = call
    call.object_id = "test-partition"
    final = pending(2, 10, device="cuda")
    first = pending(2, 10, device="cuda")
    first.update(restart=1, progress=0.5)
    queue.get_many.return_value = [first]
    call.get.side_effect = [TimeoutError(), final]
    request = parse_request({"ciphertext": "10", "reference": "ab ab"})
    assert modal_app.solve_via_modal(request, report=report) == final
    report.assert_called_once_with(first)
    queue.clear.assert_called_once_with(partition=call.object_id)


@pytest.mark.parametrize(("chosen", "expected"), [(None, "2025.06"), ("2026.10", "2026.10")])
def test_worker_names_an_image_builder_version(
    chosen: str | None, expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Current Modal clients refuse the default version of older accounts.
    monkeypatch.delenv("MODAL_IMAGE_BUILDER_VERSION", raising=False)
    if chosen:
        monkeypatch.setenv("MODAL_IMAGE_BUILDER_VERSION", chosen)
    code = (
        "import cipher_methods.ui.modal_app; from modal.config import config; "
        "print(config.get('image_builder_version'))"
    )
    worker = subprocess.run(
        [sys.executable, "-c", code],
        env=worker_environment(modal=True),
        capture_output=True,
        text=True,
        check=True,
    )
    assert worker.stdout.strip() == expected
