"""Pipeline steps 2 to 4 of the six in the proposal:
Collect, Extract, Group, Verify, Rank, Hand over.

Collect is data/posts.json, Rank is rules.py and pipeline.py, and Hand over
is the console. Each step here is kept small. The comments say what the
production equivalent on AWS would be.
"""
import hashlib
import math
import re

STOP = set("""a an the is are was were be been has have had of in on at to for from by with and or
that this it its as according says say said about into their there all any some new will just""".split())


def tokens(text):
    return [w for w in re.findall(r"[a-z0-9\-]+", text.lower()) if w not in STOP and len(w) > 1]


# Step 2. Extract -------------------------------------------------------------
def extract(posts, llm):
    """One model call per post. An exact copy of an earlier post (same text
    and image text) is matched by content hash and reuses that answer, so it
    is never sent to the model again. It still counts towards spread.
    Production: Claude Sonnet 5 on Bedrock in Singapore, through the gateway."""
    out, seen = [], {}
    for p in posts:
        h = hashlib.sha256((norm(p["text"]) + "\n" + norm(p.get("image_text") or "")).encode()).hexdigest()
        if h not in seen:
            seen[h] = llm.extract(p)
        out.append({**p, **seen[h]})
    return out


# Step 3. Group ---------------------------------------------------------------
def cluster(items, threshold=0.6):
    """Group posts into narratives by overlap of their central claim.

    The demo compares word overlap of the English canonical claim.
    Production: multilingual embeddings in OpenSearch, same greedy idea.
    """
    cases = []
    for it in sorted(items, key=lambda x: x["t"]):
        if not it["check_worthy"]:
            continue
        tk = set(tokens(it["claims"][0]["canonical_en"]))
        best, best_s = None, 0.0
        for c in cases:
            s = len(tk & c["seed_tokens"]) / max(1, min(len(tk), len(c["seed_tokens"])))
            if s > best_s:
                best, best_s = c, s
        if best and best_s >= threshold:
            best["posts"].append(it)
        else:
            cases.append({"key": it["id"], "seed_tokens": tk, "posts": [it],
                          "claim": it["claims"][0]["canonical_en"],
                          "topic": it["claims"][0]["topic"]})
    for c in cases:
        seen, atomic = set(), []
        for p in c["posts"]:
            for cl in p["claims"]:
                k = frozenset(tokens(cl["canonical_en"]))
                if k not in seen:
                    seen.add(k)
                    atomic.append(cl["canonical_en"])
        c["atomic_claims"] = atomic[:6]
    return cases


# Step 4. Verify: retrieve, then read and check each quote --------------------
class BM25:
    """Keyword search over the evidence corpus. Production: OpenSearch hybrid."""

    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = docs
        self.tok = [tokens(d["title"] + " " + d["text"]) for d in docs]
        self.avg = sum(len(t) for t in self.tok) / max(1, len(docs))
        self.k1, self.b = k1, b
        self.df = {}
        for t in self.tok:
            for w in set(t):
                self.df[w] = self.df.get(w, 0) + 1

    def search(self, query, k=4, min_score=1.5):
        q = tokens(query)
        n = len(self.docs)
        scored = []
        for d, t in zip(self.docs, self.tok):
            s = 0.0
            for w in q:
                f = t.count(w)
                if not f:
                    continue
                idf = math.log(1 + (n - self.df[w] + 0.5) / (self.df[w] + 0.5))
                s += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(t) / self.avg))
            if s >= min_score:
                scored.append((s, d))
        scored.sort(key=lambda x: -x[0])
        return [d for _, d in scored[:k]]


def norm(s):
    return re.sub(r"\s+", " ", s).strip().lower()


def verify(case, docs, llm):
    """Ask the model for findings, then keep only those whose quote really
    appears in the source. This check is plain code, not a model."""
    kept, dropped = [], []
    for d in docs:
        for f in llm.stance(case["key"], case["claim"], d):
            if f["stance"] == "irrelevant":
                continue
            rec = {**f, "doc_id": d["id"], "source": d["source"], "title": d["title"],
                   "url": d["url"], "doc_type": d["type"], "doc_t": d["t"]}
            if f["quote"] and norm(f["quote"]) in norm(d["text"]):
                kept.append(rec)
            else:
                dropped.append({**rec, "reason": "quote not found in source"})
    return kept, dropped


# Step 4 (code only). Reference lookup ---------------------------------------
def lookup_refs(case_posts, registry, now):
    """When posts cite a notice reference from a known agency, look it up on
    that agency's own notices channel as it stood at `now`. Plain code, no
    model. A reference that is not there is a clue for the editor that the
    notice may be fake. It never changes the evidence status.
    Production: a scheduled fetch of each agency's notices page into a table."""
    out = {}
    for prefix, ag in (registry or {}).get("agencies", {}).items():
        pat = re.compile(r"\b" + re.escape(prefix) + r"[-/][A-Z0-9]+(?:[-/][A-Z0-9]+)*")
        live = {n["ref"].upper(): n for n in ag["notices"] if n["t"] <= now}
        for p in sorted(case_posts, key=lambda x: x["t"]):
            for ref in pat.findall((p.get("text") or "") + " " + (p.get("image_text") or "")):
                r = out.setdefault(ref.upper(), {"ref": ref.upper(), "agency": ag["name"], "channel": ag["channel"],
                                                 "first_cited": p["t"], "first_post": p["id"], "posts": 0,
                                                 "found": ref.upper() in live,
                                                 "on_channel": sorted(live)})
                r["posts"] += 1
    return list(out.values())
