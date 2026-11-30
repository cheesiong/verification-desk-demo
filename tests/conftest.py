"""Shared test setup.

Every test runs offline. A guard below makes any attempt to open a network
connection fail the test, so the suite can never call the model, the web
search or AWS, and never spends anything.
"""
import base64
import importlib.util
import io
import json
import re
import socket
import sys
import types
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


# No network ---------------------------------------------------------------
@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("A test tried to open a network connection")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


# Data ---------------------------------------------------------------------
def load(name):
    return json.loads((ROOT / "data" / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def posts():
    return load("posts.json")


@pytest.fixture(scope="session")
def evidence():
    return load("evidence.json")


@pytest.fixture(scope="session")
def registry():
    return load("notice_registry.json")


@pytest.fixture(scope="session")
def morning():
    """The whole replayed morning, as the public page shows it (with the planted quote test)."""
    from run_demo import build
    return build(quote_test=True)


@pytest.fixture(scope="session")
def morning_plain():
    """The same morning with the model's answers alone (no planted test)."""
    from run_demo import build
    return build(quote_test=False)


def case_at(data, key, minute):
    """The case `key` as the desk saw it at minute `minute` after 09:00."""
    tick = next(t for t in data["ticks"] if t["now"] == minute)
    return next((c for c in tick["cases"] if c["key"] == key), None)


# Small builders for unit tests --------------------------------------------
def post(pid, t, followers=1000, platform="x", lang="en", author=None, text="", image_text=None):
    return {"id": pid, "t": t, "followers": followers, "platform": platform, "lang": lang,
            "author": author or f"@{pid}", "text": text or f"post {pid}", "image_text": image_text}


def doc(did, text, t=0, dtype="official", source="Agency", title="Title"):
    return {"id": did, "t": t, "type": dtype, "source": source, "title": title,
            "url": f"https://example.test/{did}", "text": text}


class ScriptedLLM:
    """A stand-in model for pipeline tests. `claims` maps post id to
    (canonical claim, topic) or None for a post with no checkable claim.
    `stances` maps 'case_key::doc_id' to a list of findings."""

    def __init__(self, claims, stances=None, briefs=None):
        self.claims, self.stances, self.briefs = claims, stances or {}, briefs or {}
        self.extract_calls, self.stance_calls, self.missing = [], [], []

    def extract(self, p):
        self.extract_calls.append(p["id"])
        c = self.claims.get(p["id"])
        if c is None:
            return {"lang": p.get("lang", "en"), "check_worthy": False, "claims": []}
        return {"lang": p.get("lang", "en"), "check_worthy": True,
                "claims": [{"canonical_en": c[0], "topic": c[1]}]}

    def stance(self, key, claim, d):
        self.stance_calls.append(f"{key}::{d['id']}")
        return self.stances.get(f"{key}::{d['id']}", [{"stance": "irrelevant", "quote": "", "note": ""}])

    def brief(self, key, claim=""):
        return self.briefs.get(key, [])


# The "Try your own post" handler -------------------------------------------
def _client_error_class():
    try:
        from botocore.exceptions import ClientError
        return ClientError
    except ImportError:
        # boto3 and botocore are part of the Lambda runtime, not needed to run
        # the tests. A minimal stand-in with the same shape is enough.
        class ClientError(Exception):
            def __init__(self, error_response, operation_name):
                super().__init__(error_response["Error"]["Code"])
                self.response = error_response
                self.operation_name = operation_name
        botocore = types.ModuleType("botocore")
        exc = types.ModuleType("botocore.exceptions")
        exc.ClientError = ClientError
        botocore.exceptions = exc
        sys.modules["botocore"] = botocore
        sys.modules["botocore.exceptions"] = exc
        return ClientError


ClientError = _client_error_class()


class FakeTable:
    """An in-memory DynamoDB table that understands the four update
    expressions the handler uses, including its conditions, so the caps and
    the spending ceiling are tested exactly as written."""

    def __init__(self):
        self.items = {}
        self.calls = 0

    def update_item(self, Key, UpdateExpression, ExpressionAttributeValues, ConditionExpression=None):
        self.calls += 1
        vals = ExpressionAttributeValues
        current = self.items.get(Key["pk"], {})
        if ConditionExpression:
            m = re.fullmatch(r"attribute_not_exists\((\w+)\) OR (\w+) (<=|<) (:\w+)", ConditionExpression)
            assert m, "unexpected condition: " + ConditionExpression
            attr, attr2, op, ref = m.groups()
            assert attr == attr2
            if attr in current:
                ok = current[attr] <= vals[ref] if op == "<=" else current[attr] < vals[ref]
                if not ok:
                    raise ClientError({"Error": {"Code": "ConditionalCheckFailedException"}}, "UpdateItem")
        item = self.items.setdefault(Key["pk"], {"pk": Key["pk"]})
        m = re.fullmatch(r"ADD (\w+) (:\w+)(?: SET (\w+) = (:\w+))?", UpdateExpression)
        assert m, "unexpected update: " + UpdateExpression
        add_attr, add_ref, set_attr, set_ref = m.groups()
        item[add_attr] = item.get(add_attr, 0) + vals[add_ref]
        if set_attr:
            item[set_attr] = vals[set_ref]
        return {}

    def get(self, pk, attr):
        return self.items.get(pk, {}).get(attr, 0)


def _load_handler():
    spec = importlib.util.spec_from_file_location("tryit_handler", ROOT / "tryit" / "handler.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def handler(monkeypatch):
    """The Lambda module with a fresh in-memory counters table and no access code."""
    mod = _load_handler()
    mod._table = FakeTable()
    mod._api_key = "test-key-never-sent"
    monkeypatch.delenv("ACCESS_CODE_SHA256", raising=False)
    monkeypatch.setenv("VISITOR_SALT", "test-salt")
    return mod


def http_error(code, message="", etype="api_error"):
    body = json.dumps({"type": "error", "error": {"type": etype, "message": message}}).encode()
    return urllib.error.HTTPError("https://api.anthropic.com/v1/messages", code, "error", {}, io.BytesIO(body))


def text_reply(obj, stop="end_turn", tokens=(100, 20)):
    """A Messages API answer whose text block is `obj` as JSON (or a raw string)."""
    text = obj if isinstance(obj, str) else json.dumps(obj)
    return {"content": [{"type": "text", "text": text}], "stop_reason": stop,
            "usage": {"input_tokens": tokens[0], "output_tokens": tokens[1]}}


def search_reply(pages=(), searches=1, tool_error=None, model_text="A summary the model wrote."):
    """A web search answer. `pages` is a list of (url, title, cited_text)."""
    content = [{"type": "server_tool_use", "id": "s1", "name": "web_search", "input": {"query": "q"}}]
    if tool_error:
        content.append({"type": "web_search_tool_result", "tool_use_id": "s1",
                        "content": {"type": "web_search_tool_result_error", "error_code": tool_error}})
    else:
        content.append({"type": "web_search_tool_result", "tool_use_id": "s1", "content": []})
    content.append({"type": "text", "text": model_text,
                    "citations": [{"type": "web_search_result_location", "url": u, "title": ti, "cited_text": tx}
                                  for u, ti, tx in pages]})
    return {"content": content, "stop_reason": "end_turn",
            "usage": {"input_tokens": 3000, "output_tokens": 150,
                      "server_tool_use": {"web_search_requests": searches}}}


class FakeAPI:
    """Stands in for the Anthropic Messages API. Each kind of call (extract,
    search, stance) has its own queue of answers. An answer can be a dict
    (returned) or an exception (raised). When a queue has one answer left it
    is reused, so a test only scripts what it cares about."""

    def __init__(self, extract=None, search=None, stance=None):
        self.queues = {"extract": list(extract or []), "search": list(search or [search_reply()]),
                       "stance": list(stance or [stance_answer(("irrelevant", ""))])}
        self.bodies = []

    def kind(self, body):
        if "tools" in body:
            return "search"
        schema = body["output_config"]["format"]["schema"]
        return "extract" if "claims" in schema["properties"] else "stance"

    def __call__(self, body):
        self.bodies.append(body)
        k = self.kind(body)
        q = self.queues[k]
        assert q, f"no scripted answer for a {k} call"
        ans = q.pop(0) if len(q) > 1 else q[0]
        if isinstance(ans, BaseException):
            raise ans
        return json.loads(json.dumps(ans))

    def count(self, kind):
        return sum(1 for b in self.bodies if self.kind(b) == kind)


def extract_answer(claim, topic="public_health", check_worthy=True, lang="en"):
    return text_reply({"lang": lang, "check_worthy": check_worthy,
                       "claims": [{"canonical_en": claim, "topic": topic}] if claim else []})


def stance_answer(*findings):
    return text_reply({"findings": [{"stance": s, "quote": q, "note": "n"} for s, q in findings]})


def lambda_event(body, origin="https://cheesiong.github.io", method="POST", ip="203.0.113.7", b64=False):
    raw = body if isinstance(body, str) else json.dumps(body)
    if b64:
        raw = base64.b64encode(raw.encode()).decode()
    return {"requestContext": {"http": {"method": method, "sourceIp": ip}},
            "headers": {"Origin": origin} if origin else {},
            "body": raw, "isBase64Encoded": b64}


def reply(resp):
    return resp["statusCode"], json.loads(resp["body"])
