"""The triage rubric. Everything here is plain, published rules.
No model output is used as a score."""
import math

HARM = {"public_health": "High", "financial_stability": "High", "elections": "High",
        "race_religion": "High", "economy": "Medium", "transport": "Low", "other": "Low"}

HIGH_REACH = 100_000
MIN_REACH_RATE = 400  # estimated new views per 10 minutes


def reach_rate(posts, t):
    """Estimated new views in the 10 minutes ending at t (a simple decay model)."""
    def views(p, x):
        return 0 if x < p["t"] else p["followers"] * 0.3 * (1 - math.exp(-(x - p["t"]) / 45))
    return round(sum(views(p, t) - views(p, t - 10) for p in posts))


def spread(posts, now):
    last = [p for p in posts if now - 30 < p["t"] <= now]
    prev = [p for p in posts if now - 60 < p["t"] <= now - 30]
    signals = []
    if len(last) >= 5:
        signals.append(f"{len(last)} posts in the last 30 minutes")
    if len(last) >= 3 and len(last) > len(prev):
        signals.append(f"accelerating: {len(prev)} then {len(last)} posts per half hour")
    platforms = sorted({p["platform"] for p in posts})
    if len(platforms) >= 2:
        signals.append("crossed platforms: " + ", ".join(platforms))
    langs = sorted({p["lang"] for p in posts})
    if len(langs) >= 2:
        signals.append("crossed languages: " + ", ".join(langs))
    big = [p for p in posts if p["followers"] >= HIGH_REACH]
    if big:
        signals.append("picked up by high-reach account " + big[0]["author"])
    now_rate, then_rate = reach_rate(posts, now), reach_rate(posts, now - 30)
    if now_rate >= MIN_REACH_RATE and now_rate > then_rate:
        signals.append(f"reach still growing: about {now_rate:,} new views per 10 minutes")
    n = len(signals)
    level = "Surging" if n >= 4 else "Rising" if n >= 2 else "Low"
    return level, signals


def evidence_status(findings):
    refutes = [f for f in findings if f["stance"] == "refutes"]
    supports = [f for f in findings if f["stance"] == "supports"]
    if any(f["doc_type"] == "fact_check" for f in refutes):
        return "Already fact-checked"
    if refutes and supports:
        return "Disputed"
    if refutes:
        return "Contradicted"
    if supports:
        return "Supported"
    return "Unsupported"


def band(status, harm, level):
    """Returns (band, the rule that fired)."""
    if status == "Supported":
        return "LOG", "Supported by a trusted source, so no verification needed"
    if status == "Already fact-checked":
        if level != "Low":
            return "ALERT", "Known falsehood is resurfacing and spreading: reuse the existing fact check"
        return "WATCH", "Known falsehood resurfacing with low spread"
    if harm == "High" and level != "Low":
        return "ALERT", f"{status} claim, high potential harm, spread is {level.lower()}"
    if harm == "High":
        return "WATCH", f"{status} claim with high potential harm but low spread: promote if it accelerates"
    if harm == "Medium" and level == "Surging":
        return "ALERT", f"{status} claim, medium harm, surging"
    if harm == "Medium" and level == "Rising":
        return "WATCH", f"{status} claim, medium harm, rising"
    return "LOG", f"{status} claim, {harm.lower()} harm, {level.lower()} spread"
