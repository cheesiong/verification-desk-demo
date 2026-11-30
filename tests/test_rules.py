"""Unit tests for the published triage rules (triage/rules.py).

The rules, not the model, set every priority, so each branch is pinned here.
"""
import itertools

import pytest

from triage import rules
from conftest import post

STATUSES = ["Unsupported", "Contradicted", "Disputed", "Already fact-checked", "Supported"]
HARMS = ["High", "Medium", "Low"]
LEVELS = ["Low", "Rising", "Surging"]


# Harm comes from the topic -------------------------------------------------
@pytest.mark.parametrize("topic,harm", [
    ("public_health", "High"), ("financial_stability", "High"), ("elections", "High"),
    ("race_religion", "High"), ("economy", "Medium"), ("transport", "Low"), ("other", "Low"),
])
def test_harm_is_set_by_topic(topic, harm):
    assert rules.HARM[topic] == harm


def test_every_topic_the_model_may_return_has_a_harm_level():
    from triage.llm import TOPICS
    assert set(TOPICS) == set(rules.HARM)


# Reach -------------------------------------------------------------------
def test_reach_rate_is_zero_before_a_post_appears():
    assert rules.reach_rate([post("a", 50, followers=10_000)], 40) == 0


def test_reach_rate_falls_as_a_post_ages():
    p = [post("a", 0, followers=10_000)]
    rates = [rules.reach_rate(p, t) for t in (10, 30, 60, 120)]
    assert rates == sorted(rates, reverse=True)
    assert rates[0] > 0


def test_reach_rate_grows_with_followers():
    assert rules.reach_rate([post("a", 0, followers=100_000)], 10) > rules.reach_rate([post("a", 0, followers=1_000)], 10)


# Spread ------------------------------------------------------------------
def test_one_small_post_is_low_spread_with_no_signals():
    level, signals = rules.spread([post("a", 0, followers=500)], 5)
    assert (level, signals) == ("Low", [])


def test_posts_outside_the_last_half_hour_do_not_count_as_recent():
    ps = [post(str(i), i, followers=10) for i in range(5)]
    level, signals = rules.spread(ps, 60)
    assert not any("in the last 30 minutes" in s for s in signals)


def test_five_recent_posts_is_a_signal():
    ps = [post(str(i), 50 + i, followers=10) for i in range(5)]
    _, signals = rules.spread(ps, 60)
    assert "5 posts in the last 30 minutes" in signals


def test_accelerating_needs_more_posts_than_the_half_hour_before():
    steady = [post(f"o{i}", 5 + i, followers=10) for i in range(3)] + [post(f"n{i}", 35 + i, followers=10) for i in range(3)]
    rising = [post(f"o{i}", 5 + i, followers=10) for i in range(1)] + [post(f"n{i}", 35 + i, followers=10) for i in range(3)]
    assert not any(s.startswith("accelerating") for s in rules.spread(steady, 60)[1])
    assert "accelerating: 1 then 3 posts per half hour" in rules.spread(rising, 60)[1]


def test_crossing_platforms_and_languages_are_signals():
    ps = [post("a", 0, platform="x", lang="en", followers=10), post("b", 1, platform="telegram", lang="zh", followers=10)]
    level, signals = rules.spread(ps, 5)
    assert "crossed platforms: telegram, x" in signals
    assert "crossed languages: en, zh" in signals
    assert level == "Rising"


def test_a_high_reach_account_is_a_signal():
    _, signals = rules.spread([post("a", 0, followers=rules.HIGH_REACH, author="@big")], 5)
    assert "picked up by high-reach account @big" in signals


def test_growing_reach_is_a_signal_only_above_the_minimum():
    _, big = rules.spread([post("a", 25, followers=50_000)], 30)
    _, small = rules.spread([post("a", 25, followers=100)], 30)
    assert any(s.startswith("reach still growing") for s in big)
    assert not any(s.startswith("reach still growing") for s in small)


def _spread_with(n):
    """Posts that give exactly n spread signals at minute 100."""
    ps = [post("a", 0, followers=10, platform="x", lang="en")]
    if n >= 1:
        ps.append(post("b", 1, followers=10, platform="telegram", lang="en"))      # crossed platforms
    if n >= 2:
        ps.append(post("c", 2, followers=10, platform="x", lang="ms"))             # crossed languages
    if n >= 3:
        ps.append(post("d", 3, followers=rules.HIGH_REACH, author="@big"))         # high-reach account, reach now falling
    if n >= 4:
        ps += [post(f"e{i}", 80 + i, followers=10) for i in range(3)]              # accelerating: 0 then 3
    return rules.spread(ps, 100)


@pytest.mark.parametrize("n,level", [(0, "Low"), (1, "Low"), (2, "Rising"), (3, "Rising"), (4, "Surging")])
def test_spread_level_counts_signals(n, level):
    lv, signals = _spread_with(n)
    assert len(signals) == n, signals
    assert lv == level


# Evidence status ----------------------------------------------------------
def f(stance, doc_type="official"):
    return {"stance": stance, "doc_type": doc_type}


@pytest.mark.parametrize("findings,status", [
    ([], "Unsupported"),
    ([f("context")], "Unsupported"),
    ([f("supports")], "Supported"),
    ([f("refutes")], "Contradicted"),
    ([f("refutes"), f("supports")], "Disputed"),
    ([f("refutes", "fact_check")], "Already fact-checked"),
    ([f("refutes", "fact_check"), f("supports")], "Already fact-checked"),
    ([f("supports", "fact_check")], "Supported"),
])
def test_evidence_status(findings, status):
    assert rules.evidence_status(findings) == status


# Band --------------------------------------------------------------------
def test_supported_claims_are_only_logged():
    for h, lv in itertools.product(HARMS, LEVELS):
        assert rules.band("Supported", h, lv)[0] == "LOG"


@pytest.mark.parametrize("level,band", [("Low", "WATCH"), ("Rising", "ALERT"), ("Surging", "ALERT")])
def test_known_falsehood_alerts_once_it_spreads(level, band):
    for h in HARMS:
        b, rule = rules.band("Already fact-checked", h, level)
        assert b == band
    assert "existing fact check" in rules.band("Already fact-checked", "Low", "Rising")[1]


@pytest.mark.parametrize("status", ["Unsupported", "Contradicted", "Disputed"])
@pytest.mark.parametrize("harm,level,band", [
    ("High", "Low", "WATCH"), ("High", "Rising", "ALERT"), ("High", "Surging", "ALERT"),
    ("Medium", "Low", "LOG"), ("Medium", "Rising", "WATCH"), ("Medium", "Surging", "ALERT"),
    ("Low", "Low", "LOG"), ("Low", "Rising", "LOG"), ("Low", "Surging", "LOG"),
])
def test_band_table(status, harm, level, band):
    b, rule = rules.band(status, harm, level)
    assert b == band
    assert rule.startswith(status)


def test_false_does_not_mean_urgent():
    """A contradicted claim with medium harm and low spread is only logged."""
    assert rules.band("Contradicted", "Medium", "Low")[0] == "LOG"


def test_every_combination_returns_a_band_and_a_reason():
    for s, h, lv in itertools.product(STATUSES, HARMS, LEVELS):
        b, rule = rules.band(s, h, lv)
        assert b in ("ALERT", "WATCH", "LOG")
        assert isinstance(rule, str) and rule
