from . import stages, rules

RANK = {"High": 2, "Medium": 1, "Low": 0, "Surging": 2, "Rising": 1}


def run(all_posts, evidence, llm, now, capacity=3, open_alerts=(), registry=None):
    """Run the whole pipeline as of minute `now`. Only posts and evidence
    that existed at that moment are visible."""
    posts = [p for p in all_posts if p["t"] <= now]
    docs = [d for d in evidence if d["t"] <= now]
    items = stages.extract(posts, llm)
    cases = stages.cluster(items)
    index = stages.BM25(docs)
    out = []
    for c in cases:
        # Search with every atomic claim, so evidence about any part can surface.
        retrieved = index.search(" ".join(c["atomic_claims"]))
        kept, dropped = stages.verify(c, retrieved, llm)
        status = rules.evidence_status(kept)
        harm = rules.HARM.get(c["topic"], "Low")
        level, signals = rules.spread(c["posts"], now)
        b, rule = rules.band(status, harm, level)
        # An alert stays open until an editor closes it, so cases do not
        # flicker in and out of the queue as spread rises and falls.
        if b != "ALERT" and c["key"] in open_alerts and status != "Supported":
            b, rule = "ALERT", rule + " (alert stays open until an editor closes it)"
        out.append({
            "key": c["key"], "claim": c["claim"], "atomic_claims": c["atomic_claims"],
            "topic": c["topic"], "harm": harm, "status": status,
            "spread": level, "spread_signals": signals, "band": b, "rule": rule,
            "findings": kept, "dropped": dropped,
            "sources_checked": [{"id": d["id"], "source": d["source"], "title": d["title"]} for d in retrieved],
            "suggested_checks": llm.brief(c["key"], c["claim"]) if status in ("Unsupported", "Disputed") else [],
            "ref_checks": stages.lookup_refs(c["posts"], registry, now) if registry else [],
            "n_posts": len(c["posts"]),
            "posts": [{k: p[k] for k in ("id", "t", "platform", "author", "followers", "text", "lang")} for p in c["posts"]],
            "reach_rate": rules.reach_rate(c["posts"], now),
        })
    # Step 5, the cap: the desk receives at most `capacity` alerts a day.
    # Alerts already sent keep their place, because a chat alert cannot be
    # taken back. New ones fill what is left, highest harm and spread first,
    # and the rest wait on Watch.
    alerts = sorted([c for c in out if c["band"] == "ALERT"],
                    key=lambda c: (c["key"] not in open_alerts, -RANK[c["harm"]],
                                   -RANK.get(c["spread"], 0), -c["reach_rate"]))
    for c in alerts[capacity:]:
        c["band"], c["rule"] = "WATCH", c["rule"] + " (held: desk at capacity)"
    return {"now": now,
            "funnel": {"posts": len(posts), "check_worthy": sum(1 for i in items if i["check_worthy"]),
                       "narratives": len(out), "alerts": sum(1 for c in out if c["band"] == "ALERT")},
            "cases": out}
