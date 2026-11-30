"""Use case tests: the sample morning, replayed from the recorded live model
answers, must play out exactly as the README and the live page describe.
Each test is one moment an editor would see.

Minutes count from 09:00, so minute 20 is 09:20.
"""
import pytest

from triage import rules, stages
from conftest import case_at, load

WATER, BANK, FLU, RENTS, LINE_A, LINE_B = "p01", "p11", "p21", "p24", "p15", "p16"


def first_seen(data, key):
    return next(t["now"] for t in data["ticks"] if any(c["key"] == key for c in t["cases"]))


def bands(data, key):
    return [c["band"] for t in data["ticks"] for c in t["cases"] if c["key"] == key]


# The water rumour ------------------------------------------------------------
def test_0910_water_notice_is_on_watch_with_no_supporting_source(morning):
    c = case_at(morning, WATER, 10)
    assert (c["band"], c["status"], c["harm"]) == ("WATCH", "Unsupported", "High")
    assert not any(f["stance"] == "supports" for f in c["findings"])


def test_0920_water_notice_alerts_on_harm_and_spread_not_post_count(morning):
    c = case_at(morning, WATER, 20)
    assert c["band"] == "ALERT"
    assert c["rule"] == "Unsupported claim, high potential harm, spread is rising"
    assert c["topic"] == "public_health"
    signals = " | ".join(c["spread_signals"])
    assert "accelerating" in signals
    assert "crossed platforms" in signals and "crossed languages" in signals
    assert "posts in the last 30 minutes" not in signals   # the number of posts is not the trigger
    assert morning["first_alert"][WATER] == 20


def test_water_alert_comes_160_minutes_before_peak_reach(morning):
    peak = max(morning["history"][WATER], key=lambda x: x[1])[0]
    assert peak == 180                                       # 12:00
    assert peak - morning["first_alert"][WATER] == 160


def test_fake_notice_reference_is_flagged_but_does_not_change_the_status(morning):
    c = case_at(morning, WATER, 20)
    [ref] = c["ref_checks"]
    assert ref["ref"] == "NWB-URGENT-07"
    assert ref["found"] is False
    assert ref["on_channel"] == ["NWB/2026/114"]
    assert c["status"] == "Unsupported"


def test_planted_false_quote_is_rejected_by_the_quote_check(morning):
    c = case_at(morning, WATER, 20)
    planted = [d for d in c["dropped"] if d.get("test")]
    assert len(planted) == 1
    assert planted[0]["quote"] == "NWB confirms there is no contamination in Tampines."
    assert planted[0]["reason"] == "quote not found in source"
    assert not any(f.get("test") for f in c["findings"])
    # Without the check, the made-up quote would have marked the case Contradicted.
    assert rules.evidence_status(c["findings"] + planted) == "Contradicted"
    assert c["status"] == "Unsupported"


def test_without_the_planted_test_there_is_no_planted_finding(morning_plain):
    for t in morning_plain["ticks"]:
        for c in t["cases"]:
            assert not any(d.get("test") for d in c["dropped"] + c["findings"])


def test_1130_still_unsupported_then_1140_contradicted_by_the_clarification(morning, evidence):
    assert case_at(morning, WATER, 150)["status"] == "Unsupported"
    c = case_at(morning, WATER, 160)
    assert (c["band"], c["status"]) == ("ALERT", "Contradicted")
    refutes = [f for f in c["findings"] if f["stance"] == "refutes"]
    assert refutes and all(f["doc_id"] == "ev10" for f in refutes)
    ev10 = next(d for d in evidence if d["id"] == "ev10")
    assert ev10["t"] == 160
    for f in refutes:
        assert stages.norm(f["quote"]) in stages.norm(ev10["text"])


def test_water_alert_stays_open_to_the_end_of_the_morning(morning):
    b = bands(morning, WATER)
    first = b.index("ALERT")
    assert set(b[first:]) == {"ALERT"}


# The bank rumour --------------------------------------------------------------
def test_1000_bank_rumour_matches_the_existing_fact_check_and_alerts(morning):
    assert first_seen(morning, BANK) == 30
    assert case_at(morning, BANK, 30)["band"] == "WATCH"
    c = case_at(morning, BANK, 60)
    assert (c["band"], c["status"]) == ("ALERT", "Already fact-checked")
    assert "reuse the existing fact check" in c["rule"]
    assert any(f["doc_type"] == "fact_check" and f["doc_id"] == "ev03" for f in c["findings"])
    assert morning["first_alert"][BANK] == 60


def test_bank_alert_lead_time_is_30_minutes(morning):
    peak = max(morning["history"][BANK], key=lambda x: x[1])[0]
    assert peak - morning["first_alert"][BANK] == 30


def test_bank_alert_stays_open_when_its_spread_cools(morning):
    c = case_at(morning, BANK, 80)
    assert c["spread"] == "Low"
    assert c["band"] == "ALERT"
    assert c["rule"].endswith("(alert stays open until an editor closes it)")


# Logged, not alerted ----------------------------------------------------------
def test_rents_claim_is_contradicted_but_only_logged(morning):
    c = case_at(morning, RENTS, 60)
    assert (c["band"], c["status"], c["harm"]) == ("LOG", "Contradicted", "Medium")
    assert set(bands(morning, RENTS)) == {"LOG"}
    assert RENTS not in morning["first_alert"]


def test_flu_batch_stays_on_watch_all_morning(morning):
    assert set(bands(morning, FLU)) == {"WATCH"}
    end = case_at(morning, FLU, 240)
    assert (end["harm"], end["spread"]) == ("High", "Low")
    assert end["rule"].startswith("Unsupported claim with high potential harm but low spread")


def test_train_delay_is_supported_and_logged_as_two_items(morning):
    # Clustering uses word overlap, so the North Line rumour shows as two items.
    for key in (LINE_A, LINE_B):
        assert set(bands(morning, key)) == {"LOG"}
    assert case_at(morning, LINE_B, 20)["status"] == "Supported"


def test_opinions_never_become_cases(morning):
    keys = {c["key"] for t in morning["ticks"] for c in t["cases"]}
    posts_in_cases = {p["id"] for t in morning["ticks"] for c in t["cases"] for p in c["posts"]}
    for opinion in ("p18", "p19", "p20"):
        assert opinion not in keys and opinion not in posts_in_cases


def test_funnel_at_1300(morning):
    assert morning["ticks"][-1]["funnel"] == {"posts": 30, "check_worthy": 27, "narratives": 6, "alerts": 2}


# Shift review (the numbers evaluate.py and the console report) ----------------
def test_shift_review(morning):
    review = morning["console"]["review"]
    assert [a["key"] for a in review["alerted"]] == [WATER, BANK]
    assert [a["lead"] for a in review["alerted"]] == [160, 30]
    assert review["precision"] == 1.0
    assert [m["key"] for m in review["missed"]] == [FLU]
    assert review["missed"][0]["band"] == "WATCH"


# Invariants over the whole morning ---------------------------------------------
def test_desk_never_gets_more_alerts_than_its_capacity(morning):
    for t in morning["ticks"]:
        assert sum(c["band"] == "ALERT" for c in t["cases"]) <= morning["capacity"]


def test_every_kept_quote_is_in_its_source_word_for_word(morning, evidence):
    text = {d["id"]: stages.norm(d["text"]) for d in evidence}
    for t in morning["ticks"]:
        for c in t["cases"]:
            for f in c["findings"]:
                assert stages.norm(f["quote"]) in text[f["doc_id"]]


def test_no_source_or_post_is_used_before_it_existed(morning):
    for t in morning["ticks"]:
        for c in t["cases"]:
            assert all(f["doc_t"] <= t["now"] for f in c["findings"])
            assert all(p["t"] <= t["now"] for p in c["posts"])


def test_every_case_carries_the_rule_that_set_its_band(morning):
    for t in morning["ticks"]:
        for c in t["cases"]:
            base = rules.band(c["status"], c["harm"], c["spread"])
            assert c["rule"].startswith(base[1])


def test_console_rubric_is_the_rules_themselves(morning):
    grid = morning["console"]["rubric"]
    for s, by_harm in grid.items():
        for h, by_level in by_harm.items():
            for lv, cell in by_level.items():
                assert cell == list(rules.band(s, h, lv))


def test_every_post_has_a_recorded_answer(capsys):
    from run_demo import build
    build(quote_test=True)
    assert "WARNING" not in capsys.readouterr().out


def test_the_replay_is_deterministic(morning):
    from run_demo import build
    assert build(quote_test=True) == morning


def test_gold_labels_cover_every_narrative_the_morning_produces(morning):
    gold = {k for k in load("gold.json") if not k.startswith("_")}
    keys = {c["key"] for t in morning["ticks"] for c in t["cases"]}
    assert keys - {LINE_B} == gold   # the second North Line item is the documented split
