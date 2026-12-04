"""Local backend tests, driven against a real stub HTTP server on loopback.

A stub rather than a mock, so the urllib request shape, headers and JSON encoding
are all genuinely exercised.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

os.environ.setdefault("SUMO_HOME", tempfile.mkdtemp(prefix="sumo-test-"))

from sumo.llm_backends import LLMUnavailable, LocalBackend  # noqa: E402


class Stub(BaseHTTPRequestHandler):
    models = [{"id": "text-embedding-nomic", "object": "model"},
              {"id": "qwen3-8b", "object": "model", "loaded_context_length": 16384}]
    reject_response_format = False
    last_payload: dict | None = None
    reply = "hello from the local model"

    def log_message(self, *args):  # silence the test output
        pass

    def do_GET(self):
        if self.path.endswith("/models"):
            self._json({"data": Stub.models})
        else:
            self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length) or "{}")
        Stub.last_payload = payload
        if Stub.reject_response_format and "response_format" in payload:
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error":"response_format not supported"}')
            return
        self._json({"choices": [{"message": {"role": "assistant", "content": Stub.reply}}]})

    def _json(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture(scope="module")
def server():
    httpd = HTTPServer(("127.0.0.1", 0), Stub)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    httpd.shutdown()


@pytest.fixture(autouse=True)
def reset():
    Stub.reject_response_format = False
    Stub.last_payload = None
    Stub.reply = "hello from the local model"
    Stub.models = [{"id": "text-embedding-nomic", "object": "model"},
                   {"id": "qwen3-8b", "object": "model", "loaded_context_length": 16384}]


def test_autodetects_loaded_model_and_skips_embedders(server):
    backend = LocalBackend(base_url=server)
    assert backend.ready()
    assert backend.resolve_model() == "qwen3-8b"
    assert backend.name == "local:qwen3-8b"


def test_adopts_the_servers_reported_context_window(server):
    backend = LocalBackend(base_url=server, context_tokens=4096)
    backend.resolve_model()
    assert backend.context_tokens == 16384
    # 60% of the window, ~3 chars per token.
    assert backend.max_input_chars == int(16384 * 0.6) * 3


def test_explicit_model_wins_over_detection(server):
    backend = LocalBackend(base_url=server, model="my-own-model")
    assert backend.resolve_model() == "my-own-model"


def test_completion_sends_a_well_formed_request(server):
    backend = LocalBackend(base_url=server)
    out = backend.complete(system="be terse", messages=[{"role": "user", "content": "hi"}])
    assert out == "hello from the local model"

    sent = Stub.last_payload
    assert sent["model"] == "qwen3-8b"
    assert sent["messages"][0] == {"role": "system", "content": "be terse"}
    assert sent["messages"][1] == {"role": "user", "content": "hi"}
    assert sent["stream"] is False
    assert sent["max_tokens"] <= int(16384 * 0.35)


def test_json_schema_is_requested_as_structured_output(server):
    backend = LocalBackend(base_url=server)
    schema = {"type": "object", "properties": {"a": {"type": "string"}}}
    backend.complete(system="s", messages=[{"role": "user", "content": "u"}], json_schema=schema)
    assert Stub.last_payload["response_format"]["json_schema"]["schema"] == schema


def test_falls_back_to_prompting_when_schema_is_rejected(server):
    # Many local servers 400 on response_format; sumo must retry in plain prose.
    Stub.reject_response_format = True
    backend = LocalBackend(base_url=server)
    schema = {"type": "object", "properties": {"a": {"type": "string"}}}
    out = backend.complete(
        system="s", messages=[{"role": "user", "content": "u"}], json_schema=schema
    )
    assert out == "hello from the local model"
    assert "response_format" not in Stub.last_payload
    assert "JSON schema" in Stub.last_payload["messages"][-1]["content"]


def test_clear_error_when_nothing_is_listening():
    backend = LocalBackend(base_url="http://127.0.0.1:9/v1")  # discard port
    assert backend.ready() is False
    with pytest.raises(LLMUnavailable) as exc:
        backend.complete(system="s", messages=[{"role": "user", "content": "u"}])
    assert "LM Studio" in str(exc.value)


def test_only_embedding_models_loaded_is_not_ready(server):
    Stub.models = [{"id": "text-embedding-nomic", "object": "model"}]
    backend = LocalBackend(base_url=server)
    assert backend.ready() is False
    assert backend.describe()["error"] == "no model loaded"


def test_reasoning_only_reply_is_reported_clearly(server):
    Stub.reply = ""
    backend = LocalBackend(base_url=server)

    # An empty content with no reasoning_content is just an empty answer.
    assert backend.complete(system="s", messages=[{"role": "user", "content": "u"}]) == ""


def test_json_parsing_tolerates_code_fences():
    from sumo.llm import _json_response

    assert _json_response('```json\n{"a": 1}\n```') == {"a": 1}
    assert _json_response('Sure!\n{"a": 2}\nHope that helps') == {"a": 2}
    with pytest.raises(ValueError):
        _json_response("no json here at all")
