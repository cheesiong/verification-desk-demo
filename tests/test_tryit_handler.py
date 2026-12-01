"""Unit tests for the "Try your own post" Lambda function (tryit/handler.py).

The model, the web search and DynamoDB are all stand-ins (see conftest.py),
so these tests check every guard and error path without spending anything.
"""
import hashlib
import json
import urllib.error

import pytest

from conftest import (FakeAPI, extract_answer, http_error, lambda_event, reply, search_reply,
                      stance_answer, text_reply)

POST = {"post": "Tampines tap water is contaminated, NWB says boil for 72 hours"}


def run_handler(handler, body=POST, api=None, **event_kw):
    api = api or FakeAPI(extract=[extract_answer("Tampines tap water is contaminated")])
    model = handler.Model(post_fn=api)
    return reply(handler.lambda_handler(lambda_event(body, **event_kw), None, model=model)), api


# Request guards: refused before any counter or model call ------------------
@pytest.mark.parametrize("kw,status", [
    ({"method": "GET"}, 405),
    ({"method": "PUT"}, 405),
    ({"origin": "https://evil.example"}, 403),
    ({"origin": "https://cheesiong.github.io.evil.example"}, 403),
    ({"origin": None}, 403),
])
def test_wrong_method_or_origin_is_refused(handler, kw, status):
    (code, body), api = run_handler(handler, **kw)
    assert code == status
    assert api.bodies == [] and handler._table.calls == 0


def test_preflight_is_answered_without_work(handler):
    (code, _), api = run_handler(handler, method="OPTIONS")
    assert code == 204 and api.bodies == [] and handler._table.calls == 0


@pytest.mark.parametrize("body,msg", [
    ("not json", "Send JSON."),
    ({}, "Paste a post first."),
    ({"post": "   "}, "Paste a post first."),
    ({"post": "x" * 2001}, "Keep the post under 2000 and the source under 6000 characters."),
    ({"post": "ok", "source": "y" * 6001}, "Keep the post under 2000 and the source under 6000 characters."),
])
def test_bad_requests_are_refused_before_counting(handler, body, msg):
    (code, out), api = run_handler(handler, body=body)
    assert (code, out["error"]) == (400, msg)
    assert api.bodies == [] and handler._table.calls == 0


def test_a_base64_body_is_accepted(handler):
    (code, _), _ = run_handler(handler, b64=True)
    assert code == 200


def test_bad_base64_is_refused(handler):
    ev = lambda_event(POST)
    ev.update(body="%%%not base64", isBase64Encoded=True)
    code, out = reply(handler.lambda_handler(ev, None, model=handler.Model(post_fn=FakeAPI())))
    assert code == 400


# Found while writing these tests and fixed with cs's agreement: a request
# whose JSON is not an object, or whose fields are not text, used to raise an
# error (a 500). It now gets a clear 400, before any counter or model call.
@pytest.mark.parametrize("body,msg", [
    ("[]", "Send JSON."),
    ("\"text\"", "Send JSON."),
    ("null", "Send JSON."),
    ("{\"post\": 5}", "Send the post and source as text."),
    ("{\"post\": [\"a\"]}", "Send the post and source as text."),
    ("{\"post\": \"ok\", \"source\": 5}", "Send the post and source as text."),
    ("{\"post\": \"ok\", \"code\": {\"a\": 1}}", "Send the post and source as text."),
])
def test_non_object_or_non_text_fields_get_a_400(handler, body, msg):
    (code, out), api = run_handler(handler, body=body)
    assert (code, out["error"]) == (400, msg)
    assert api.bodies == [] and handler._table.calls == 0


def test_null_source_and_code_are_accepted(handler):
    (code, _), _ = run_handler(handler, body={**POST, "source": None, "code": None})
    assert code == 200


# Access code ----------------------------------------------------------------
def test_without_an_access_code_the_box_is_open(handler):
    assert handler.code_ok(None) and handler.code_ok("anything")


def test_access_code_when_one_is_set(handler, monkeypatch):
    monkeypatch.setenv("ACCESS_CODE_SHA256", hashlib.sha256(b"desk-2026").hexdigest())
    (code, out), api = run_handler(handler, body={**POST, "code": "wrong"})
    assert (code, out["error"]) == (401, "That access code is not right.")
    assert api.bodies == [] and handler._table.calls == 0
    (code, _), _ = run_handler(handler, body={**POST, "code": "  desk-2026 "})
    assert code == 200


# Caps and the spending ceiling --------------------------------------------
def test_ten_runs_per_visitor_then_refused(handler):
    for _ in range(handler.PER_VISITOR):
        (code, _), _ = run_handler(handler, ip="198.51.100.1")
        assert code == 200
    (code, out), api = run_handler(handler, ip="198.51.100.1")
    assert (code, out["error"]) == (429, "You have used your 10 runs for today.")
    assert api.bodies == []
    (code, _), _ = run_handler(handler, ip="198.51.100.2")   # someone else still can
    assert code == 200


def test_thirty_runs_a_day_in_total_then_refused(handler):
    for i in range(handler.PER_DAY):
        (code, _), _ = run_handler(handler, ip=f"198.51.100.{i}")
        assert code == 200
    (code, out), api = run_handler(handler, ip="198.51.100.250")
    assert (code, out["error"]) == (429, "Today's 30 runs are used up. Please try again tomorrow.")
    assert api.bodies == []


def test_a_refused_run_gives_back_its_counts_and_reserve(handler):
    t = handler._table
    for _ in range(handler.PER_VISITOR):
        run_handler(handler, ip="198.51.100.1")
    spend_before = t.get("spend", "micro_usd")
    day_before = {k: v.get("runs") for k, v in t.items.items() if k.startswith("day#")}
    run_handler(handler, ip="198.51.100.1")
    assert t.get("spend", "micro_usd") == spend_before
    assert {k: v.get("runs") for k, v in t.items.items() if k.startswith("day#")} == day_before


def test_the_spending_ceiling_switches_the_box_off(handler):
    reserve, ceiling = int(handler.RUN_RESERVE * 1e6), int(handler.CEILING * 1e6)
    handler._table.items["spend"] = {"pk": "spend", "micro_usd": ceiling - reserve + 1}
    (code, out), api = run_handler(handler)
    assert code == 503
    assert out["error"] == "The demo has used its model budget, so new runs are switched off."
    assert api.bodies == []


def test_a_run_is_allowed_right_up_to_the_ceiling(handler):
    reserve, ceiling = int(handler.RUN_RESERVE * 1e6), int(handler.CEILING * 1e6)
    handler._table.items["spend"] = {"pk": "spend", "micro_usd": ceiling - reserve}
    (code, _), _ = run_handler(handler)
    assert code == 200


def test_spend_records_what_the_run_really_cost(handler):
    (code, out), _ = run_handler(handler)
    assert code == 200
    assert handler._table.get("spend", "micro_usd") == round(out["usage"]["cost_usd"] * 1e6)
    assert out["usage"]["model"] == handler.MODEL


def test_nothing_the_visitor_types_is_stored(handler):
    secret = "My unique post text 7Q2X about Tampines water"
    run_handler(handler, body={"post": secret, "source": "my own source 9ZK"}, ip="192.0.2.44")
    stored = json.dumps(handler._table.items)
    assert "7Q2X" not in stored and "9ZK" not in stored
    assert "192.0.2.44" not in stored          # the address is kept only as a salted hash
    visitor_keys = [k for k in handler._table.items if k.startswith("visitor#")]
    assert len(visitor_keys) == 1 and len(visitor_keys[0].split("#")[-1]) == 16


def test_counters_expire_after_two_days(handler):
    run_handler(handler)
    for k, v in handler._table.items.items():
        if k != "spend":
            assert "expires" in v


# Model errors -------------------------------------------------------------
def test_a_model_that_cannot_be_reached_costs_the_visitor_nothing(handler):
    api = FakeAPI(extract=[http_error(401, "invalid x-api-key", "authentication_error")])
    (code, out), _ = run_handler(handler, api=api, ip="198.51.100.9")
    assert code == 502
    assert out["error"].startswith("Could not reach the model (401, authentication_error).")
    assert "Nothing was charged" in out["error"]
    t = handler._table
    assert t.get("spend", "micro_usd") == 0
    assert all(v.get("runs", 0) == 0 for k, v in t.items.items() if k != "spend")
    assert handler._api_key is None    # a key saved again is read on the next request
    assert api.count("extract") == 1   # a bad key is not retried


@pytest.mark.parametrize("code", [429, 500, 529])
def test_busy_errors_are_retried_once(handler, code):
    api = FakeAPI(extract=[http_error(code), extract_answer("Tampines tap water is contaminated")])
    (status, _), _ = run_handler(handler, api=api)
    assert status == 200
    assert api.count("extract") == 2


def test_a_network_failure_is_retried_then_reported(handler):
    api = FakeAPI(extract=[urllib.error.URLError("timed out")])
    (status, out), _ = run_handler(handler, api=api)
    assert status == 502
    assert "network" in out["error"]
    assert api.count("extract") == 2


# Model.ask ------------------------------------------------------------------
def test_ask_sends_no_tools_and_a_schema(handler):
    from triage.llm import STANCE_SCHEMA
    api = FakeAPI(stance=[stance_answer(("context", "q"))])
    out = handler.Model(post_fn=api).ask("prompt", STANCE_SCHEMA)
    assert out["findings"][0]["stance"] == "context"
    body = api.bodies[0]
    assert "tools" not in body
    assert body["output_config"]["format"] == {"type": "json_schema", "schema": STANCE_SCHEMA}


@pytest.mark.parametrize("bad", [text_reply("not json"), text_reply({"x": 1}, stop="refusal"),
                                 text_reply({"x": 1}, stop="max_tokens"), {"content": [], "stop_reason": "end_turn"}])
def test_ask_sets_aside_after_two_unusable_answers(handler, bad):
    from triage.llm import STANCE_SCHEMA
    api = FakeAPI(stance=[bad])
    m = handler.Model(post_fn=api)
    assert m.ask("prompt", STANCE_SCHEMA) is None
    assert len(api.bodies) == 2


def test_ask_does_not_retry_a_bad_request(handler):
    from triage.llm import STANCE_SCHEMA
    api = FakeAPI(stance=[http_error(400, "bad", "invalid_request_error")])
    m = handler.Model(post_fn=api)
    assert m.ask("prompt", STANCE_SCHEMA) is None
    assert len(api.bodies) == 1
    assert m.errors == [(400, "invalid_request_error", "bad")]


def test_cost_counts_tokens_and_searches(handler):
    m = handler.Model(post_fn=None)
    m.usage.update(input_tokens=1_000_000, output_tokens=100_000, searches=3)
    assert m.cost() == pytest.approx(handler.PRICE_IN + handler.PRICE_OUT / 10 + 3 * handler.PRICE_SEARCH)


# Web search ---------------------------------------------------------------
def test_search_may_use_only_the_search_tool_on_gov_sg(handler):
    api = FakeAPI(search=[search_reply()])
    handler.Model(post_fn=api).search_trusted("claim", "en")
    body = api.bodies[0]
    assert body["tools"] == [{"type": "web_search_20250305", "name": "web_search", "max_uses": 2,
                              "allowed_domains": ["gov.sg"]}]
    assert "user_location" not in json.dumps(body)


def test_search_keeps_only_quoted_page_text_from_allowed_sites(handler):
    api = FakeAPI(search=[search_reply(pages=[
        ("https://www.pub.gov.sg/news/1", "Water notice", "Tap water is safe to drink..."),
        ("https://www.pub.gov.sg/news/1", "Water notice", "No boil-water advisory is in place."),
        ("https://www.pub.gov.sg/news/1", "Water notice", "No boil-water advisory is in place."),
        ("https://gov.sg/article", "Gov", "…A second page."),
        ("https://gov.sg.evil.example/x", "Fake", "Spoofed text"),
        ("https://evilgov.sg/x", "Fake", "Lookalike text"),
        ("https://www.straitstimes.com/x", "News", "News text"),
        ("https://www.moh.gov.sg/empty", "Empty", "   ..."),
    ], model_text="The model's own summary must never become a source.")])
    pages, note = handler.Model(post_fn=api).search_trusted("claim", "en")
    assert note == ""
    assert [p["url"] for p in pages] == ["https://www.pub.gov.sg/news/1", "https://gov.sg/article"]
    assert pages[0]["snippets"] == ["Tap water is safe to drink", "No boil-water advisory is in place."]
    assert pages[1]["snippets"] == ["A second page."]
    assert all(p["site"] == "Singapore Government" for p in pages)
    assert "summary" not in json.dumps(pages)


def test_search_counts_its_cost(handler):
    m = handler.Model(post_fn=FakeAPI(search=[search_reply(searches=2)]))
    m.search_trusted("claim", "en")
    assert m.usage["searches"] == 2 and m.usage["calls"] == 1


@pytest.mark.parametrize("answer,expected", [
    (search_reply(), "Nothing about this claim was found on the Singapore Government sites."),
    (search_reply(tool_error="max_uses_exceeded"), "The web search could not run this time, so only the other sources were used."),
    (http_error(400, "Domains not accessible to our user agent: x.com", "invalid_request_error"),
     "The web search could not run this time because the sites do not allow the search service to read them, so only the other sources were used."),
    (http_error(529, "Overloaded", "overloaded_error"),
     "The web search could not run this time because the search service is busy, so only the other sources were used."),
    (http_error(400, "other", "invalid_request_error"),
     "The web search could not run this time, so only the other sources were used."),
    (urllib.error.URLError("timed out"), "The web search took too long, so only the other sources were used."),
    (TimeoutError(), "The web search took too long, so only the other sources were used."),
])
def test_search_failures_become_a_plain_note(handler, answer, expected):
    m = handler.Model(post_fn=FakeAPI(search=[answer]))
    pages, note = m.search_trusted("claim", "en")
    assert pages == [] and note == expected
    assert m.timeout == handler.CALL_TIMEOUT_S   # the longer search time limit is always put back


def test_search_401_clears_the_cached_key(handler):
    handler.Model(post_fn=FakeAPI(search=[http_error(401)])).search_trusted("c", "en")
    assert handler._api_key is None


# Helpers --------------------------------------------------------------------
@pytest.mark.parametrize("url,site", [
    ("https://gov.sg/x", "Singapore Government"),
    ("https://www.moh.gov.sg/x", "Singapore Government"),
    ("https://WWW.GOV.SG/x", "Singapore Government"),
    ("https://evilgov.sg/x", None),
    ("https://gov.sg.evil.example/x", None),
    ("not a url", None),
    ("", None),
])
def test_trusted_site(handler, url, site):
    assert handler.trusted_site(url) == site


@pytest.mark.parametrize("raw,clean", [
    ("Water is safe...", "Water is safe"),
    ("…water is safe…", "water is safe"),
    ("  many   spaces\n here ", "many spaces here"),
    (None, ""),
])
def test_clean_snippet(handler, raw, clean):
    assert handler.clean_snippet(raw) == clean


def test_topic_words_drop_plurals_and_generic_words(handler):
    assert handler.topic_words("Residents report rents rose 40 per cent") == {"resident", "rent", "40"}
    assert handler.topic_words("glass class") == {"glass", "class"}


# The run --------------------------------------------------------------------
def test_an_opinion_is_set_aside_and_nothing_more_runs(handler):
    api = FakeAPI(extract=[extract_answer("", check_worthy=False)])
    out = handler.run("Brunch is overrated", "", handler.Model(post_fn=api))
    assert out["summary"].startswith("No checkable claim")
    assert api.count("search") == 0 and api.count("stance") == 0


def test_an_extract_that_fails_twice_sets_the_post_aside(handler):
    api = FakeAPI(extract=[text_reply("not json")])
    out = handler.run("post", "", handler.Model(post_fn=api))
    assert out["steps"][0]["result"] == "set aside"
    assert api.count("search") == 0


def test_an_extract_the_api_never_answered_raises(handler):
    api = FakeAPI(extract=[http_error(400)])
    with pytest.raises(handler.ModelUnavailable):
        handler.run("post", "", handler.Model(post_fn=api))


def test_at_most_three_sources_are_read_visitor_first_then_web(handler):
    pages = [(f"https://gov.sg/p{i}", f"Page {i}", f"Tampines tap water text {i}") for i in range(4)]
    api = FakeAPI(extract=[extract_answer("Tampines tap water is contaminated")],
                  search=[search_reply(pages=pages)], stance=[stance_answer(("context", "Tampines tap water text"))])
    out = handler.run("post", "Tampines tap water is fine", handler.Model(post_fn=api))
    found = out["steps"][1]["found"]
    assert [f["kind"] for f in found] == ["yours", "web", "web"]
    assert api.count("stance") == 3


def test_a_quote_that_runs_across_two_snippets_is_rejected(handler):
    pages = [("https://gov.sg/a", "A", "Water is safe"), ("https://gov.sg/a", "A", "to drink today")]
    api = FakeAPI(extract=[extract_answer("Tampines tap water is contaminated")],
                  search=[search_reply(pages=pages)], stance=[stance_answer(("refutes", "Water is safe to drink today"))])
    out = handler.run("post", "", handler.Model(post_fn=api))
    [finding] = [f for f in out["steps"][2]["findings"] if f["url"] == "https://gov.sg/a"]
    assert finding["quote"] == "Water is safe to drink today"
    assert finding["kept"] is False
    assert out["steps"][3]["status"] == "Unsupported"


def test_a_demo_source_sharing_one_common_word_is_not_used(handler):
    # "survey" alone links this claim to the demo's hawker survey source.
    api = FakeAPI(extract=[extract_answer("A survey found cats prefer jazz", topic="other")])
    out = handler.run("post", "", handler.Model(post_fn=api))
    assert out["steps"][1]["found"] == []
    assert api.count("stance") == 0
