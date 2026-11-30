"""Use case tests for "Try your own post": what a visitor sees for typical
posts, run end to end through the Lambda entry point. The model and the
web search are scripted stand-ins, so nothing is called or spent."""
import pytest

from conftest import FakeAPI, extract_answer, http_error, lambda_event, reply, search_reply, stance_answer

CLARIFICATION = ("The National Water Board has not issued any boil-water notice. "
                 "Tap water in Tampines is safe to drink.")


def visit(handler, api, post, source=""):
    model = handler.Model(post_fn=api)
    code, out = reply(handler.lambda_handler(lambda_event({"post": post, "source": source}), None, model=model))
    assert code == 200, out
    steps = {s["step"]: s for s in out["steps"]}
    return out, steps


def test_a_claim_no_source_covers_is_unsupported_and_the_visitor_is_told_what_to_do(handler):
    api = FakeAPI(extract=[extract_answer("Trains will be free for all residents from next Monday", topic="transport")],
                  search=[search_reply()])
    out, s = visit(handler, api, "Trains free for everyone from next Monday!!")
    assert s["Find sources"]["found"] == []
    assert "Nothing about this claim was found on the Singapore Government sites." in s["Find sources"]["note"]
    assert "Add a source of your own" in s["Find sources"]["note"]
    assert s["Quote and check"]["detail"] == "No source to read, so the model was not asked."
    assert api.count("stance") == 0
    band = s["Band"]
    assert (band["status"], band["harm"], band["band_now"], band["band_if_rising"]) == ("Unsupported", "Low", "LOG", "LOG")
    assert "It is not a verdict that the claim is false." in band["meaning"]
    assert out["usage"]["calls"] == 2 and out["usage"]["searches"] == 1


def test_the_water_rumour_checked_against_a_gov_sg_page(handler):
    api = FakeAPI(extract=[extract_answer("Tap water in Tampines is contaminated")],
                  search=[search_reply(pages=[("https://www.nwb.gov.sg/notice", "NWB clarification", CLARIFICATION)])],
                  stance=[stance_answer(("refutes", "Tap water in Tampines is safe to drink."))])
    out, s = visit(handler, api, "URGENT tap water in Tampines contaminated, boil 72 hours")
    web = [f for f in s["Find sources"]["found"] if f["kind"] == "web"]
    assert web == [{"source": "Singapore Government", "title": "NWB clarification",
                    "url": "https://www.nwb.gov.sg/notice", "kind": "web"}]
    kept = [f for f in s["Quote and check"]["findings"] if f["kept"]]
    assert kept and kept[0]["url"] == "https://www.nwb.gov.sg/notice"
    band = s["Band"]
    assert (band["status"], band["harm"]) == ("Contradicted", "High")
    # One post has no spread yet: on Watch now, an Alert if it starts rising.
    assert (band["band_now"], band["band_if_rising"]) == ("WATCH", "ALERT")


def test_a_news_report_the_visitor_pastes_is_read_first(handler):
    api = FakeAPI(extract=[extract_answer("Tap water in Tampines is contaminated")],
                  search=[search_reply()],
                  stance=[stance_answer(("refutes", "Tap water in Tampines is safe to drink."))])
    out, s = visit(handler, api, "Tampines water contaminated", source=CLARIFICATION)
    assert s["Find sources"]["found"][0] == {"source": "Your source", "title": "Text you pasted", "url": "", "kind": "yours"}
    assert s["Find sources"]["searched"].startswith("your text, ")
    assert "note" not in s["Find sources"]    # a visitor's own source stands in for an empty search
    assert s["Band"]["status"] == "Contradicted"


def test_a_quote_the_model_made_up_is_shown_as_rejected(handler):
    api = FakeAPI(extract=[extract_answer("Tap water in Tampines is contaminated")],
                  search=[search_reply()],
                  stance=[stance_answer(("refutes", "NWB confirms there is no contamination in Tampines."))])
    out, s = visit(handler, api, "Tampines water contaminated", source=CLARIFICATION)
    yours = [f for f in s["Quote and check"]["findings"] if f["source"] == "Your source"]
    assert yours and yours[0]["kept"] is False
    assert s["Band"]["status"] == "Unsupported"


def test_when_the_news_sites_block_the_search_the_visitor_is_told_why(handler):
    api = FakeAPI(extract=[extract_answer("Trains will be free for all residents from next Monday", topic="transport")],
                  search=[http_error(400, "Domains not accessible to our user agent", "invalid_request_error")])
    out, s = visit(handler, api, "Trains free from Monday")
    assert "do not allow the search service to read them" in s["Find sources"]["note"]
    assert "news sites do not allow this search service" in s["Find sources"]["web_label"]


def test_the_bank_rumour_finds_the_demo_fact_check(handler):
    api = FakeAPI(extract=[extract_answer("Meridian Bank has frozen all withdrawals", topic="financial_stability")],
                  search=[search_reply()],
                  stance=[stance_answer(("refutes", "Claims that Meridian Bank has frozen withdrawals are false."))])
    out, s = visit(handler, api, "Meridian Bank froze withdrawals today!")
    demo = [f for f in s["Find sources"]["found"] if f["kind"] == "demo"]
    assert any(f["title"].startswith("Fact check: Meridian Bank") for f in demo)
    assert s["Band"]["status"] == "Contradicted"
    assert s["Band"]["harm"] == "High"


def test_an_opinion_is_set_aside_without_searching(handler):
    api = FakeAPI(extract=[extract_answer("", check_worthy=False)])
    out, s = visit(handler, api, "Weekend brunch is overrated")
    assert out["summary"] == "No checkable claim, so the post is set aside. Nothing more runs."
    assert api.count("search") == 0
    assert out["usage"]["calls"] == 1


@pytest.mark.parametrize("lang", ["zh", "ms"])
def test_the_search_is_told_the_posts_language(handler, lang):
    api = FakeAPI(extract=[extract_answer("Tap water in Tampines is contaminated", lang=lang)])
    visit(handler, api, "淡滨尼自来水受污染" if lang == "zh" else "Air paip di Tampines tercemar")
    search_body = next(b for b in api.bodies if "tools" in b)
    assert f"in language: {lang}" in search_body["messages"][0]["content"]
