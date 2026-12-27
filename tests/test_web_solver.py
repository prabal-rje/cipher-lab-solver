"""Exercise the workspace contract, the fitted key and the opt-in accelerator."""

from __future__ import annotations

import json
import math
from collections.abc import Generator
from contextlib import contextmanager
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread
from time import monotonic, sleep
from typing import cast

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from cipher_methods.fast_gpu import CipherConfig, solve_cipher
from cipher_methods.ui.protocol import (
    RequestError,
    Snapshot,
    load_json,
    parse_request,
    run_solver,
    solve_body,
)
from cipher_methods.ui.server import create_server

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
_NOTE = (_EXAMPLES / "note.txt").read_text(encoding="utf-8").strip()
_REFERENCE = (_EXAMPLES / "reference.txt").read_text(encoding="utf-8").strip()
_TEXTS = {"ciphertext": _NOTE, "reference": _REFERENCE}
_BUDGETS = (256, 512, 1024, 2048)


@given(st.sampled_from(_BUDGETS), st.integers(2, 6), st.booleans())
def test_worker_round_trip(contexts: int, order: int, enabled: bool) -> None:
    settings = {"charContexts": contexts, "lmOrder": order, "useSquarem": enabled}
    request = parse_request({**_TEXTS, "settings": settings, "clues": {"23": "_"}})
    assert parse_request(load_json(json.dumps(solve_body(request)).encode())) == request
    assert request.settings.char_contexts == contexts
    assert request.settings.lm_order == order
    assert request.settings.use_squarem is enabled
    assert request.clues == (("23", "_"),)


@pytest.mark.parametrize(
    "invalid",
    [
        {"settings": {"charContexts": 513}},
        {"settings": {"lmOrder": True}},
        {"settings": {"lmOrder": 7}},
        {"settings": {"useSquarem": 1}},
        {"settings": {"boundaries": "codes"}, "clues": {"absent": "e"}},
        {"clues": {"04": "x"}},
        {"settings": {"allowNulls": False}, "clues": {"23": ""}},
    ],
)
def test_invalid_controls_fail_before_scheduling(invalid: dict[str, object]) -> None:
    with pytest.raises(RequestError):
        parse_request({**_TEXTS, **invalid})


def test_default_sdk_uses_ordinary_em() -> None:
    config = CipherConfig(
        lm_topology="char_trie",
        mean_length_policy="mdl",
        constrain_mean_length=False,
        max_code_length=2,
        max_unit_length=1,
        starts=2,
        max_updates=8,
        seed=17,
        device="cpu",
    )
    assert (config.lm_order, config.char_contexts) == (6, 512)
    with pytest.warns(UserWarning):
        default = solve_cipher(_NOTE, _REFERENCE, config=config)
        explicit = solve_cipher(_NOTE, _REFERENCE, config=config, squarem=False)
    assert default.scalar_probes == default.squarem_proposals == 0
    assert default.paths == explicit.paths
    assert default.train_objective == explicit.train_objective
    np.testing.assert_array_equal(default.all_theta, explicit.all_theta)


def test_supplied_labels_do_not_change_the_fit_or_lose_their_spelling() -> None:
    settings = {
        "boundaries": "codes",
        "maxCodeWidth": 1,
        "maxPlainWidth": 1,
        "steps": 3,
        "restarts": 2,
    }
    labels = ["Z00", "104", "0" * 40, "🔶49"]
    text = " ".join(labels * 8)
    request = parse_request(
        {**_TEXTS, "ciphertext": text, "settings": settings, "clues": {"Z00": "m", "0" * 40: "e"}}
    )
    compact = {code: str(i) for i, code in enumerate(sorted(labels))}
    assert parse_request(
        {**_TEXTS, "ciphertext": text, "settings": {**settings, "maxCodeWidth": 40}}
    ).settings.code_width == request.settings.code_width == 1
    short = parse_request(
        {
            **_TEXTS,
            "ciphertext": " ".join(compact[token] for token in text.split()),
            "settings": settings,
            "clues": {compact[code]: unit for code, unit in request.clues},
        }
    )
    with pytest.warns(UserWarning):
        result, other = run_solver(request, "cpu"), run_solver(short, "cpu")
    reading = result["reading"]
    assert reading and other["reading"]
    assert [s["code"] for s in reading["spans"]] == text.split()
    assert reading["spans"][-1]["cipherEnd"] == len("".join(text.split()))
    assert {item["code"] for item in reading["key"]} == set(labels)
    assert {s["reading"] for s in reading["spans"] if s["code"] == "Z00"} == {"m"}
    assert reading["decoded"] == other["reading"]["decoded"]
    assert result["trace"] == other["trace"]


@pytest.mark.parametrize(
    ("contexts", "order", "enabled"),
    [(256, 4, True), (512, 2, False), (1024, 5, True), (2048, 6, True)],
)
def test_web_controls_reach_the_fit(contexts: int, order: int, enabled: bool) -> None:
    settings = {
        "charContexts": contexts,
        "lmOrder": order,
        "useSquarem": enabled,
        "restarts": 2,
        "steps": 8,
        "boundaries": "codes",
    }
    spaced = " ".join(_NOTE[i : i + 2] for i in range(0, len(_NOTE), 2))
    request = parse_request(
        {
            **_TEXTS,
            "ciphertext": spaced,
            "settings": settings,
            "clues": {"23": "_"},
        }
    )
    with pytest.warns(UserWarning):
        result = run_solver(request, "cpu")
    diag, reading = result["diagnostics"], result["reading"]
    assert diag is not None and reading is not None
    assert diag["heldOutUnit"] == "element"
    assert diag["charContexts"] == contexts and 0 < diag["activeContexts"] <= contexts
    assert diag["lmOrder"] == order and diag["useSquarem"] is enabled
    assert (diag["squaremProposals"] > 0) == enabled
    assert 0 <= diag["squaremAccepts"] <= diag["squaremProposals"]
    assert result["bitsPerGlyph"] is not None and math.isfinite(result["bitsPerGlyph"])
    assert [span["code"] for span in reading["spans"]] == spaced.split()
    assert {span["reading"] for span in reading["spans"] if span["code"] == "23"} == {"_"}
    key = {row["code"]: row["reading"] for row in reading["key"]}
    assert [span["reading"] for span in reading["spans"]] == [key[code] for code in spaced.split()]
    # Eight steps of ordinary EM leave some elements with several readings in context.
    assert enabled or min(row["probability"] for row in reading["key"]) < 1.0


@contextmanager
def _serve(dist: Path | None = None) -> Generator[HTTPConnection, None, None]:
    with create_server(port=0, dist=dist) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=30)
        try:
            yield connection
        finally:
            connection.close()
            server.shutdown()
            thread.join(timeout=5)


def _start(client: HTTPConnection) -> str:
    body = {**_TEXTS, "settings": {"maxPlainWidth": 1, "steps": 32, "restarts": 4}}
    client.request("POST", "/api/solve", json.dumps(body), {"Content-Type": "application/json"})
    response = client.getresponse()
    assert response.status == 202
    return str(json.loads(response.read())["jobId"])


def _poll(client: HTTPConnection, identifier: str) -> Snapshot:
    deadline = monotonic() + 60
    while monotonic() < deadline:
        client.request("GET", f"/api/jobs/{identifier}")
        reply = client.getresponse()
        assert reply.status == 200
        snapshot = cast(Snapshot, json.loads(reply.read()))
        if snapshot["status"] != "running":
            return snapshot
        sleep(0.1)
    pytest.fail("The small workspace example exceeded 60 seconds.")


def test_http_example_and_cancellation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with _serve() as client:
        result = _poll(client, _start(client))
        assert result["status"] == "done"
        progress = result["progress"]
        diag, reading = progress["diagnostics"], progress["reading"]
        assert diag is not None and reading is not None
        assert (diag["charContexts"], diag["lmOrder"], diag["useSquarem"]) == (1024, 5, True)
        assert diag["squaremAccepts"] > 0
        assert diag["heldOutUnit"] == "glyph"
        assert "".join(item["code"] for item in reading["spans"]) == _NOTE
        assert reading["decoded"] == "meet me at the east mast at ten meet me at the mast at ten"
        identifier = _start(client)
        client.request("POST", f"/api/jobs/{identifier}/cancel")
        response = client.getresponse()
        assert response.status == 200 and json.loads(response.read())["status"] == "cancelled"
        assert _poll(client, identifier)["status"] == "cancelled"


def test_streamed_random_starts_match_the_original_fit() -> None:
    from cipher_methods.fast_gpu.wall2_cohort import interactive_schedule
    from cipher_methods.ui.protocol import Progress

    events: list[Progress] = []
    request = parse_request(
        {**_TEXTS, "settings": {"maxPlainWidth": 1, "steps": 12, "restarts": 4}}
    )
    with pytest.warns(UserWarning):
        expected = run_solver(request, "cpu")
        actual = run_solver(request, "cpu", report=events.append)
    assert interactive_schedule.get() is None
    assert events[0]["activeStep"] == 1
    partial = next(e for e in events if e["reading"])
    assert partial["restart"] == 1 and partial["progress"] == 0.25
    assert partial["reading"] and partial["reading"]["key"] and partial["diagnostics"]
    assert actual["reading"] == expected["reading"]
    assert actual["objective"] == pytest.approx(expected["objective"])
    assert actual["bitsPerGlyph"] == pytest.approx(expected["bitsPerGlyph"])
    assert [row["objective"] for row in actual["trace"]] == pytest.approx(
        [row["objective"] for row in expected["trace"]]
    )


def test_local_page_detection_and_modal_opt_in(tmp_path: Path) -> None:
    index = tmp_path / "index.html"
    raw = b"<html><head></head><body></body></html>"
    index.write_bytes(raw)
    with _serve(tmp_path) as client:
        client.request("GET", "/")
        html = client.getresponse().read()
        assert b'<meta name="cipher-lab-server" content="local">' in html
        assert index.read_bytes() == raw
        client.request("HEAD", "/")
        response = client.getresponse()
        assert int(response.getheader("Content-Length", "0")) == len(html)
        assert response.read() == b""
        client.request(
            "POST",
            "/api/solve",
            json.dumps({**_TEXTS, "viaModal": True}),
            {"Content-Type": "application/json"},
        )
        denied = client.getresponse()
        assert denied.status == 403
        assert b"--modal" in denied.read()


def test_workspace_defaults_are_independent_of_the_sdk() -> None:
    settings = parse_request(_TEXTS).settings
    assert (settings.restarts, settings.steps) == (100, 1_000)
    assert (settings.code_width, settings.plain_width) == (2, 2)
    assert (settings.char_contexts, settings.lm_order, settings.use_squarem) == (1024, 5, True)


@pytest.mark.parametrize("accelerated", [True, False])
def test_supplied_words_and_scoped_kkt_check(accelerated: bool) -> None:
    from cipher_methods.fast_gpu.wall2_cohort import interactive_kkt

    settings = {
        "boundaries": "words",
        "regularization": "none",
        "restarts": 2,
        "steps": 65,
        "maxCodeWidth": 1,
        "maxPlainWidth": 1,
        "allowNulls": False,
        "useSquarem": accelerated,
    }
    request = parse_request(
        {
            "ciphertext": "10 01 10 01 01",
            "reference": "αβ βα αβ αβ βα βα βα βα αβ βα",
            "settings": settings,
            "clues": dict(zip("10", "αβ", strict=True)),
        }
    )
    with pytest.warns(UserWarning, match="held-out scoring"):
        result = run_solver(request, "cpu")
    assert not interactive_kkt.get()
    reading = result["reading"]
    assert reading and reading["wordBreaks"] == "supplied"
    assert reading["decoded"] == "αβ βα αβ βα βα"
    assert "".join(s["cipherGap"] + s["code"] for s in reading["spans"]) == request.ciphertext
    assert result["diagnostics"] and result["diagnostics"]["stationaryStarts"] == 2
    assert {s["step"] for s in result["trace"]} == {32 if accelerated else 65}


def test_reference_alphabets_reach_cpu_decoding() -> None:
    references = _EXAMPLES.parent / "web" / "src" / "data" / "references"
    texts = {path.stem: path.read_text(encoding="utf-8") for path in references.glob("*.txt")}
    assert len(texts) == 12
    texts["fa"] = "نامه در بازار و کوچه بود. من نامه را به او دادم."
    for language, text in texts.items():
        raw = text.replace("I", "\N{LATIN SMALL LETTER DOTLESS I}") if language == "tr" else text
        reference = parse_request({"ciphertext": "01", "reference": raw}).reference
        letters = "".join(dict.fromkeys(reference.replace(" ", "")))[:2]
        # Leave a third element free to support every other letter in the inventory.
        body = {
            "ciphertext": "01 10 2 01 10 01 10",
            "reference": raw,
            "clues": dict(zip("01", letters, strict=True)),
            "settings": {
                "steps": 2,
                "restarts": 1,
                "boundaries": "words",
                "allowNulls": False,
                "maxCodeWidth": 1,
                "maxPlainWidth": 1,
            },
        }
        with pytest.warns(UserWarning) as warnings:
            result = run_solver(parse_request(body), "cpu")
        assert all(
            "held-out" in str(w.message) or "max_updates" in str(w.message) for w in warnings
        )
        reading = result["reading"]
        assert reading and reading["decoded"].startswith(letters + " " + letters[::-1]), language
        assert result["objective"] is not None and math.isfinite(result["objective"]), language
        diag = result["diagnostics"]
        assert diag and (diag["lmOrder"], diag["charContexts"]) == (5, 1024)
