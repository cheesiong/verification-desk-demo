"""Unit tests for the pipeline steps in triage/stages.py:
extract (with duplicate reuse), group, keyword search, the quote check and
the notice reference lookup."""
import pytest

from triage import stages
from conftest import ScriptedLLM, doc, post


# Tokens ------------------------------------------------------------------
def test_tokens_lowercase_and_drop_stop_words_and_single_letters():
    assert stages.tokens("The Tap WATER in Tampines is a mess, says X") == ["tap", "water", "tampines", "mess"]


def test_tokens_keep_numbers_and_hyphenated_references():
    assert stages.tokens("Batch FL-22 sent 3 kids") == ["batch", "fl-22", "sent", "kids"]


def test_norm_collapses_whitespace_and_case():
    assert stages.norm("  Boil   WATER\n for 72 hours ") == "boil water for 72 hours"


# Extract -----------------------------------------------------------------
def test_extract_calls_the_model_once_per_post():
    llm = ScriptedLLM({"a": ("Claim A", "other"), "b": ("Claim B", "other")})
    out = stages.extract([post("a", 0, text="one"), post("b", 1, text="two")], llm)
    assert llm.extract_calls == ["a", "b"]
    assert [o["id"] for o in out] == ["a", "b"]
    assert out[0]["claims"][0]["canonical_en"] == "Claim A"


def test_an_exact_copy_reuses_the_earlier_answer_but_still_counts():
    llm = ScriptedLLM({"a": ("Claim A", "other")})
    ps = [post("a", 0, text="Tap water   contaminated"), post("b", 5, text="tap water contaminated")]
    out = stages.extract(ps, llm)
    assert llm.extract_calls == ["a"]          # copy not sent to the model again
    assert len(out) == 2                       # but still in the stream, so it counts towards spread
    assert out[1]["id"] == "b" and out[1]["t"] == 5
    assert out[1]["claims"] == out[0]["claims"]


def test_same_text_with_different_image_text_is_not_a_copy():
    llm = ScriptedLLM({"a": ("Claim A", "other"), "b": ("Claim B", "other")})
    stages.extract([post("a", 0, text="look", image_text="notice 1"),
                    post("b", 1, text="look", image_text="notice 2")], llm)
    assert llm.extract_calls == ["a", "b"]


# Group -------------------------------------------------------------------
def items(*specs):
    out = []
    for pid, t, claim in specs:
        p = post(pid, t)
        if claim is None:
            out.append({**p, "check_worthy": False, "claims": []})
        else:
            out.append({**p, "check_worthy": True, "claims": [{"canonical_en": claim, "topic": "public_health"}]})
    return out


def test_posts_about_the_same_claim_are_grouped():
    cases = stages.cluster(items(("a", 0, "Tampines tap water is contaminated"),
                                 ("b", 5, "Tap water in Tampines contaminated, boil it"),
                                 ("c", 9, "Meridian Bank froze withdrawals")))
    assert [[p["id"] for p in c["posts"]] for c in cases] == [["a", "b"], ["c"]]


def test_a_case_is_named_after_its_earliest_post_whatever_the_input_order():
    cases = stages.cluster(items(("late", 30, "Tampines tap water is contaminated"),
                                 ("early", 2, "Tampines tap water contaminated")))
    assert len(cases) == 1
    assert cases[0]["key"] == "early"
    assert cases[0]["claim"] == "Tampines tap water contaminated"


def test_posts_with_no_checkable_claim_are_left_out():
    cases = stages.cluster(items(("a", 0, None), ("b", 1, "Meridian Bank froze withdrawals")))
    assert [c["key"] for c in cases] == ["b"]


def test_grouping_threshold():
    pair = items(("a", 0, "red green blue yellow"), ("b", 1, "red green cyan magenta"))
    assert len(stages.cluster(pair, threshold=0.5)) == 1   # 2 of 4 words shared
    assert len(stages.cluster(pair, threshold=0.6)) == 2


def test_atomic_claims_are_deduplicated_and_capped_at_six():
    its = []
    words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet".split()
    for i in range(10):
        p = {**post(f"p{i}", i), "check_worthy": True,
             "claims": [{"canonical_en": "Tampines tap water contaminated", "topic": "public_health"},
                        {"canonical_en": f"Residents near block {words[i]} affected", "topic": "public_health"}]}
        its.append(p)
    c = stages.cluster(its)[0]
    assert c["atomic_claims"][0] == "Tampines tap water contaminated"
    assert len(c["atomic_claims"]) == 6
    assert len(set(c["atomic_claims"])) == 6


def test_atomic_claims_that_differ_only_in_stop_words_count_once():
    its = [{**post("a", 0), "check_worthy": True, "claims": [{"canonical_en": "Water is contaminated", "topic": "other"}]},
           {**post("b", 1), "check_worthy": True, "claims": [{"canonical_en": "The water was contaminated", "topic": "other"}]}]
    assert stages.cluster(its)[0]["atomic_claims"] == ["Water is contaminated"]


# Keyword search ----------------------------------------------------------
DOCS = [doc("water", "NWB says Tampines tap water is safe to drink", title="Water clarification"),
        doc("bank", "Meridian Bank reports steady profit", title="Bank results"),
        doc("rent", "The private rental index rose 4 per cent", title="Rental index")]


def test_search_ranks_the_matching_source_first():
    res = stages.BM25(DOCS).search("Tampines tap water contaminated")
    assert res[0]["id"] == "water"
    assert "bank" not in [d["id"] for d in res]


def test_search_drops_weak_matches_and_limits_results():
    idx = stages.BM25(DOCS)
    assert idx.search("completely unrelated words") == []
    assert len(idx.search("water bank rental", k=2, min_score=0)) == 2


def test_search_over_no_sources_returns_nothing():
    assert stages.BM25([]).search("anything") == []


# The quote check ---------------------------------------------------------
class Reader:
    def __init__(self, findings):
        self.findings = findings

    def stance(self, key, claim, d):
        return self.findings


SRC = doc("ev", "NWB has not issued any boil-water notice.\nTap water in Tampines is safe to drink.",
          source="National Water Board", title="Clarification", t=160)


def test_a_quote_copied_from_the_source_is_kept_with_its_source_details():
    kept, dropped = stages.verify({"key": "k", "claim": "c"}, [SRC],
                                  Reader([{"stance": "refutes", "quote": "Tap water in Tampines is safe to drink.", "note": "n"}]))
    assert dropped == []
    assert kept[0]["doc_id"] == "ev"
    assert kept[0]["source"] == "National Water Board"
    assert kept[0]["doc_type"] == "official"
    assert kept[0]["doc_t"] == 160


def test_the_check_ignores_case_and_line_breaks_but_nothing_else():
    q = "notice.  TAP WATER in tampines"
    kept, _ = stages.verify({"key": "k", "claim": "c"}, [SRC], Reader([{"stance": "refutes", "quote": q, "note": ""}]))
    assert len(kept) == 1


@pytest.mark.parametrize("quote", [
    "NWB confirms there is no contamination in Tampines.",   # invented
    "Tap water in Tampines is safe.",                        # shortened, so changed
    "Tap water in Tampines is safe to drink!",               # punctuation changed
    "",                                                      # no quote at all
])
def test_a_quote_not_found_word_for_word_is_rejected(quote):
    kept, dropped = stages.verify({"key": "k", "claim": "c"}, [SRC],
                                  Reader([{"stance": "refutes", "quote": quote, "note": ""}]))
    assert kept == []
    assert dropped[0]["reason"] == "quote not found in source"
    assert dropped[0]["quote"] == quote


def test_irrelevant_findings_are_neither_kept_nor_reported():
    kept, dropped = stages.verify({"key": "k", "claim": "c"}, [SRC],
                                  Reader([{"stance": "irrelevant", "quote": "zzz", "note": ""}]))
    assert kept == [] and dropped == []


def test_each_source_is_read_separately():
    seen = []

    class R:
        def stance(self, key, claim, d):
            seen.append((key, claim, d["id"]))
            return []
    stages.verify({"key": "k", "claim": "the claim"}, [SRC, doc("other", "x")], R())
    assert seen == [("k", "the claim", "ev"), ("k", "the claim", "other")]


# Reference lookup --------------------------------------------------------
REG = {"agencies": {"NWB": {"name": "National Water Board", "channel": "https://nwb.example/notices",
                            "notices": [{"ref": "NWB/2026/114", "t": -30, "title": "Maintenance"},
                                        {"ref": "NWB-2026-200", "t": 100, "title": "Later notice"}]}}}


def test_a_cited_reference_missing_from_the_channel_is_flagged():
    ps = [post("a", 5, text="NWB-URGENT-07 says boil water"), post("b", 9, text="see NWB-URGENT-07")]
    [r] = stages.lookup_refs(ps, REG, now=60)
    assert r["ref"] == "NWB-URGENT-07"
    assert r["found"] is False
    assert r["posts"] == 2
    assert r["first_post"] == "a" and r["first_cited"] == 5
    assert r["agency"] == "National Water Board"


def test_a_real_reference_is_found_including_in_image_text():
    [r] = stages.lookup_refs([post("a", 0, image_text="Ref: NWB/2026/114")], REG, now=0)
    assert r["found"] is True


def test_a_notice_counts_only_once_it_was_published():
    ps = [post("a", 0, text="NWB-2026-200")]
    assert stages.lookup_refs(ps, REG, now=50)[0]["found"] is False
    assert stages.lookup_refs(ps, REG, now=100)[0]["found"] is True


def test_no_registry_or_no_reference_means_no_lookup():
    assert stages.lookup_refs([post("a", 0, text="NWB-URGENT-07")], None, 0) == []
    assert stages.lookup_refs([post("a", 0, text="no reference here")], REG, 0) == []
