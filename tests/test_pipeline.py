"""Unit tests for the whole pipeline as of one moment (triage/pipeline.py):
time-aware evidence, the desk's capacity cap, sticky alerts and the funnel."""
from triage import pipeline
from conftest import ScriptedLLM, doc, post


def narrative(key, t, claim, topic="public_health", followers=1000):
    """Two posts on different platforms and in different languages: spread is Rising."""
    posts = [post(f"{key}1", t, platform="x", lang="en", followers=followers),
             post(f"{key}2", t + 1, platform="telegram", lang="zh", followers=followers)]
    claims = {p["id"]: (claim, topic) for p in posts}
    return posts, claims


def build(*narratives, stances=None, briefs=None):
    posts, claims = [], {}
    for ps, cl in narratives:
        posts += ps
        claims.update(cl)
    return posts, ScriptedLLM(claims, stances, briefs)


WATER = narrative("w", 0, "Tampines tap water contaminated")
BANK = narrative("b", 0, "Meridian Bank froze withdrawals", topic="financial_stability", followers=5000)
FLU = narrative("f", 0, "Flu batch hospitalised children")
RENT = narrative("r", 0, "Private rents rose forty", topic="economy")


# Unrelated sources, so keyword search has a realistic corpus to rank against.
FILLER = [doc(f"filler{i}", f"Community festival {w} draws a record crowd", t=-100)
          for i, w in enumerate("east west north south central".split())]


def by_key(state):
    return {c["key"]: c for c in state["cases"]}


# Time-aware --------------------------------------------------------------
def test_posts_from_the_future_are_not_seen():
    posts, llm = build(WATER)
    state = pipeline.run(posts, [], llm, now=0)
    assert state["funnel"]["posts"] == 1
    assert llm.extract_calls == ["w1"]


def test_a_source_cannot_be_used_before_it_was_published():
    clar = doc("clar", "Tampines tap water is safe and not contaminated", t=160)
    finding = [{"stance": "refutes", "quote": "Tampines tap water is safe", "note": ""}]
    posts, llm = build(WATER, stances={"w1::clar": finding})
    before = by_key(pipeline.run(posts, [clar] + FILLER, llm, now=150))["w1"]
    after = by_key(pipeline.run(posts, [clar] + FILLER, llm, now=160))["w1"]
    assert before["status"] == "Unsupported" and before["findings"] == []
    assert after["status"] == "Contradicted"
    assert after["findings"][0]["doc_id"] == "clar"
    assert "w1::clar" in llm.stance_calls


# Banding -----------------------------------------------------------------
def test_case_record_has_what_the_console_shows():
    posts, llm = build(WATER, briefs={"w1": ["Call the agency"]})
    c = by_key(pipeline.run(posts, [], llm, now=5))["w1"]
    assert c["band"] == "ALERT"
    assert c["harm"] == "High" and c["spread"] == "Rising" and c["status"] == "Unsupported"
    assert c["n_posts"] == 2
    assert c["suggested_checks"] == ["Call the agency"]
    assert set(c["posts"][0]) == {"id", "t", "platform", "author", "followers", "text", "lang"}


def test_suggested_checks_only_for_open_questions():
    clar = doc("clar", "Tampines tap water is safe", t=0)
    posts, llm = build(WATER, stances={"w1::clar": [{"stance": "refutes", "quote": "Tampines tap water is safe", "note": ""}]},
                       briefs={"w1": ["x"]})
    assert by_key(pipeline.run(posts, [clar] + FILLER, llm, now=5))["w1"]["suggested_checks"] == []


def test_an_unknown_topic_counts_as_low_harm():
    posts, llm = build(narrative("u", 0, "Something odd happened", topic="not_a_topic"))
    c = by_key(pipeline.run(posts, [], llm, now=5))["u1"]
    assert c["harm"] == "Low" and c["band"] == "LOG"


def test_funnel_counts():
    posts, llm = build(WATER, RENT)
    posts.append(post("opinion", 0))   # no checkable claim
    state = pipeline.run(posts, [], llm, now=5)
    assert state["funnel"] == {"posts": 5, "check_worthy": 4, "narratives": 2, "alerts": 1}


# Capacity cap ------------------------------------------------------------
def test_alerts_beyond_capacity_wait_on_watch():
    posts, llm = build(WATER, BANK, FLU)
    state = pipeline.run(posts, [], llm, now=5, capacity=2)
    bands = {k: c["band"] for k, c in by_key(state).items()}
    assert sorted(bands.values()) == ["ALERT", "ALERT", "WATCH"]
    held = [c for c in state["cases"] if c["band"] == "WATCH"][0]
    assert held["rule"].endswith("(held: desk at capacity)")
    assert state["funnel"]["alerts"] == 2


def test_the_cap_keeps_the_most_reach_first_when_harm_and_spread_tie():
    posts, llm = build(WATER, BANK)          # both high harm and rising; the bank posts reach further
    state = pipeline.run(posts, [], llm, now=5, capacity=1)
    assert by_key(state)["b1"]["band"] == "ALERT"
    assert by_key(state)["w1"]["band"] == "WATCH"


def test_an_alert_already_sent_keeps_its_place_under_the_cap():
    posts, llm = build(WATER, BANK)
    state = pipeline.run(posts, [], llm, now=5, capacity=1, open_alerts={"w1"})
    assert by_key(state)["w1"]["band"] == "ALERT"
    assert by_key(state)["b1"]["band"] == "WATCH"


def test_capacity_zero_holds_every_new_alert():
    posts, llm = build(WATER)
    assert by_key(pipeline.run(posts, [], llm, now=5, capacity=0))["w1"]["band"] == "WATCH"


# Sticky alerts -----------------------------------------------------------
def burst():
    """A high-reach post and two small ones on one platform: Rising at
    minute 5, back to Low by minute 200."""
    posts = [post("h1", 0, followers=200_000, author="@big"), post("h2", 1, followers=10), post("h3", 2, followers=10)]
    return posts, ScriptedLLM({p["id"]: ("Tampines tap water contaminated", "public_health") for p in posts})


def test_an_open_alert_stays_open_when_spread_falls():
    posts, llm = burst()
    first = by_key(pipeline.run(posts, [], llm, now=5))["h1"]
    assert (first["spread"], first["band"]) == ("Rising", "ALERT")
    c = by_key(pipeline.run(posts, [], llm, now=200, open_alerts={"h1"}))["h1"]
    assert c["spread"] == "Low"
    assert c["band"] == "ALERT"
    assert "alert stays open until an editor closes it" in c["rule"]


def test_a_supported_claim_releases_its_open_alert():
    src = doc("s", "Tampines tap water contaminated, says the agency", t=0)
    posts, llm = build(WATER, stances={"w1::s": [{"stance": "supports", "quote": "Tampines tap water contaminated", "note": ""}]})
    c = by_key(pipeline.run(posts, [src] + FILLER, llm, now=5, open_alerts={"w1"}))["w1"]
    assert c["status"] == "Supported" and c["band"] == "LOG"


def test_without_an_open_alert_a_cooled_case_drops_back():
    posts, llm = burst()
    assert by_key(pipeline.run(posts, [], llm, now=200))["h1"]["band"] == "WATCH"


# Reference lookup is wired in ---------------------------------------------
def test_reference_lookup_runs_only_with_a_registry(registry):
    posts = [post("a", 0, platform="x", lang="en", text="NWB-URGENT-07 boil water"),
             post("b", 1, platform="telegram", lang="zh", text="NWB-URGENT-07")]
    llm = ScriptedLLM({"a": ("Tampines tap water contaminated", "public_health"),
                       "b": ("Tampines tap water contaminated", "public_health")})
    with_reg = by_key(pipeline.run(posts, [], llm, now=5, registry=registry))["a"]
    without = by_key(pipeline.run(posts, [], llm, now=5))["a"]
    assert with_reg["ref_checks"][0]["found"] is False
    assert without["ref_checks"] == []
    # A missing reference is a clue, not evidence: the status is unchanged.
    assert with_reg["status"] == without["status"] == "Unsupported"
