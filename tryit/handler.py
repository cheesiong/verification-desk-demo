"""Try your own post: one AWS Lambda function behind a Function URL.

A visitor pastes a post (and optionally a source text). The function runs the
demo's real steps on it: the model extracts the claims, BM25 finds sources in
the demo's synthetic set plus the pasted text, the model quotes each source,
plain code checks every quote, and the published rules set the band.

Same prompts and rules as the demo: no tools, input fenced as data and cut to
2,000 characters, a JSON schema on every answer, one retry and then set aside,
and a time limit on every call.

Guards against a large bill, all checked before any model call:
  - an optional access code (only its SHA-256 is stored, in an environment
    variable). The public demo runs without one.
  - requests only from the page's own address
  - 10 runs per visitor per day and 50 runs in total per day
  - a spending counter: once the recorded model cost reaches the ceiling
    (US$20 by default), every request is refused
Nothing the visitor types is stored. DynamoDB holds counters only, and the
visitor counter is keyed by a salted hash of the address, kept for two days.

No third-party packages: the model is called over HTTPS with urllib, and
boto3 is part of the Lambda runtime.
"""
import datetime
import hashlib
import hmac
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
# In the Lambda bundle, triage/ and data/ sit next to this file. Run from the
# repository, they are one folder up.
ROOT = HERE if (HERE / "triage").exists() else HERE.parent
sys.path.insert(0, str(ROOT))
from triage import stages, rules  # noqa: E402
from triage.llm import (EXTRACT_PROMPT, STANCE_PROMPT, EXTRACT_SCHEMA, STANCE_SCHEMA,  # noqa: E402
                        POST_LIMIT, SOURCE_LIMIT, fence)

MODEL = os.environ.get("MODEL", "claude-sonnet-5")
# US$ per million tokens, used for the spending counter. Set from the price list.
PRICE_IN = float(os.environ.get("PRICE_IN_PER_MTOK", "2"))
PRICE_OUT = float(os.environ.get("PRICE_OUT_PER_MTOK", "10"))
CEILING = float(os.environ.get("SPEND_CEILING_USD", "20"))
PER_VISITOR, PER_DAY = int(os.environ.get("PER_VISITOR_PER_DAY", "10")), int(os.environ.get("PER_DAY", "50"))
ORIGIN = os.environ.get("ALLOWED_ORIGIN", "https://cheesiong.github.io")
MAX_SOURCES, CALL_TIMEOUT_S, MIN_SHARED = 3, 30, 2
# The most one run can cost (4 calls at their token limits). Held back before
# the run so two runs at once cannot pass the ceiling together.
RUN_RESERVE = 0.10

EVIDENCE = json.loads((ROOT / "data/evidence.json").read_text(encoding="utf-8"))

_api_key = None
_table = None


def api_key():
    """The Anthropic API key, read once from an SSM SecureString parameter."""
    global _api_key
    if _api_key is None:
        import boto3
        p = boto3.client("ssm").get_parameter(Name=os.environ["API_KEY_PARAM"], WithDecryption=True)
        _api_key = p["Parameter"]["Value"].strip()
    return _api_key


def table():
    global _table
    if _table is None:
        import boto3
        _table = boto3.resource("dynamodb").Table(os.environ["TABLE"])
    return _table


# Counters ------------------------------------------------------------------
class Refused(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status, self.message = status, message


def take_run(visitor):
    """Count this run against the caps, atomically. Raises Refused if a cap
    is reached. Returns the keys to settle the spend against afterwards."""
    from botocore.exceptions import ClientError
    t = table()
    day = datetime.date.today().isoformat()
    expires = int(time.time()) + 2 * 86400
    reserve = int(RUN_RESERVE * 1e6)
    ceiling = int(CEILING * 1e6)
    # Spend in micro-dollars, for the whole life of the demo.
    try:
        t.update_item(Key={"pk": "spend"},
                      UpdateExpression="ADD micro_usd :r",
                      ConditionExpression="attribute_not_exists(micro_usd) OR micro_usd <= :limit",
                      ExpressionAttributeValues={":r": reserve, ":limit": ceiling - reserve})
    except ClientError as e:
        if e.response["Error"]["Code"] == "ConditionalCheckFailedException":
            raise Refused(503, "The demo has used its model budget, so new runs are switched off.")
        raise
    taken = []
    try:
        for pk, cap, msg in ((f"day#{day}", PER_DAY, f"Today's {PER_DAY} runs are used up. Please try again tomorrow."),
                             (f"visitor#{day}#{visitor}", PER_VISITOR, f"You have used your {PER_VISITOR} runs for today.")):
            try:
                t.update_item(Key={"pk": pk}, UpdateExpression="ADD runs :one SET expires = :e",
                              ConditionExpression="attribute_not_exists(runs) OR runs < :cap",
                              ExpressionAttributeValues={":one": 1, ":cap": cap, ":e": expires})
                taken.append(pk)
            except ClientError as e:
                if e.response["Error"]["Code"] == "ConditionalCheckFailedException":
                    raise Refused(429, msg)
                raise
    except Refused:
        give_back(taken)
        settle(0)
        raise
    return taken


def give_back(taken):
    for pk in taken:
        table().update_item(Key={"pk": pk}, UpdateExpression="ADD runs :m", ExpressionAttributeValues={":m": -1})


def settle(actual_usd):
    """Replace the reserve with what the run really cost."""
    table().update_item(Key={"pk": "spend"}, UpdateExpression="ADD micro_usd :d",
                        ExpressionAttributeValues={":d": int(round(actual_usd * 1e6)) - int(RUN_RESERVE * 1e6)})


# Model --------------------------------------------------------------------
class ModelUnavailable(Exception):
    pass


class Model:
    def __init__(self, post_fn=None):
        self.usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0}
        self.errors = []  # calls that never got an answer: (HTTP status or kind, short reason)
        self.post_fn = post_fn or self._post

    def _post(self, body):
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages", data=json.dumps(body).encode(),
            headers={"x-api-key": api_key(), "anthropic-version": "2023-06-01",
                     "content-type": "application/json",
                     # urllib's default user agent is refused by some edge filters.
                     "user-agent": "verification-desk-demo/1.0"})
        with urllib.request.urlopen(req, timeout=CALL_TIMEOUT_S) as r:
            return json.loads(r.read())

    def ask(self, prompt, schema, max_tokens=1500):
        for _ in (1, 2):
            try:
                resp = self.post_fn({
                    "model": MODEL, "max_tokens": max_tokens,
                    "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": schema}},
                    "messages": [{"role": "user", "content": prompt}]})
            except urllib.error.HTTPError as e:
                # The API answered with an error. Log the status and the API's own
                # error type, never the visitor's text, and stop on errors a retry
                # cannot fix (bad key, bad request, no credit).
                try:
                    err = json.loads(e.read()).get("error", {})
                except (ValueError, OSError):
                    err = {}
                self.errors.append((e.code, err.get("type", ""), (err.get("message") or "")[:200]))
                if e.code == 401:
                    # Read the key again on the next request, so a key saved again
                    # in SSM is picked up without a redeploy.
                    global _api_key
                    _api_key = None
                print(json.dumps({"model_error": e.code, "type": err.get("type"), "message": err.get("message")}))
                if e.code not in (429, 500, 502, 503, 529):
                    break
                continue
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                self.errors.append(("network", type(e).__name__, str(e)[:200]))
                print(json.dumps({"model_error": "network", "type": type(e).__name__, "message": str(e)[:200]}))
                continue
            self.usage["calls"] += 1
            u = resp.get("usage", {})
            self.usage["input_tokens"] += u.get("input_tokens", 0)
            self.usage["output_tokens"] += u.get("output_tokens", 0)
            if resp.get("stop_reason") in ("refusal", "max_tokens"):
                continue
            try:
                return json.loads(next(b["text"] for b in resp["content"] if b["type"] == "text"))
            except (StopIteration, KeyError, json.JSONDecodeError):
                continue
        return None  # retried once and still unusable: set aside, never guessed

    def cost(self):
        return (self.usage["input_tokens"] * PRICE_IN + self.usage["output_tokens"] * PRICE_OUT) / 1e6


# The run ------------------------------------------------------------------
# Words too common to show that a source is about the same thing as a claim.
GENERIC = set("""found survey said says after before last year years month week day today new more most
many people report reports reported rose fell up down due over under also still says per cent percent
time first one two three""".split())


def topic_words(text):
    """Distinct content words, with a plain plural 's' removed."""
    return {w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
            for w in stages.tokens(text)} - GENERIC


def run(post_text, source_text, model):
    steps = []
    ext = model.ask(EXTRACT_PROMPT.format(text=fence(post_text, POST_LIMIT), image_text="none"), EXTRACT_SCHEMA)
    if ext is None:
        if model.errors and not model.usage["calls"]:
            raise ModelUnavailable(model.errors[-1])
        return {"steps": [{"step": "Extract", "result": "set aside",
                           "detail": "The model's answer failed the checks twice, so the post was set aside."}]}
    claims = ext["claims"]
    steps.append({"step": "Extract", "lang": ext["lang"], "check_worthy": ext["check_worthy"] and bool(claims),
                  "claims": claims})
    if not (ext["check_worthy"] and claims):
        return {"steps": steps, "summary": "No checkable claim, so the post is set aside. Nothing more runs."}

    claim, topic = claims[0]["canonical_en"], claims[0]["topic"]
    docs = list(EVIDENCE)
    yours = None
    if source_text and source_text.strip():
        yours = {"id": "yours", "t": 0, "type": "visitor", "source": "Your source", "title": "Text you pasted",
                 "url": "", "text": source_text[:SOURCE_LIMIT]}
    query = " ".join(c["canonical_en"] for c in claims)
    # Keyword search can surface a source that shares one common word with the
    # claim ("survey", "record"). Keep a demo source only if it shares at least
    # MIN_SHARED distinct words with the claims, so unrelated sources are not
    # read or shown.
    q = topic_words(query)
    found = [d for d in stages.BM25(docs).search(query, k=MAX_SOURCES)
             if len(q & topic_words(d["title"] + " " + d["text"])) >= MIN_SHARED]
    if yours:
        found = [yours] + found[:MAX_SOURCES - 1]
    step = {"step": "Find sources",
            "searched": f"the {len(EVIDENCE)} invented demo sources" + (" and your text" if yours else "")
                        + ". It does not search the web",
            "found": [{"source": d["source"], "title": d["title"]} for d in found]}
    if not found:
        step["note"] = ("None of the demo sources covers this topic. Paste a source text, such as an official "
                        "statement or a news report, and run again to check the claim against it.")
    steps.append(step)

    case = {"key": "yours", "claim": claim}
    findings = []

    class Reader:
        @staticmethod
        def stance(_key, c, d):
            out = model.ask(STANCE_PROMPT.format(claim=c, source=d["source"], title=d["title"],
                                                 text=fence(d["text"], SOURCE_LIMIT)), STANCE_SCHEMA)
            return out["findings"] if out else []

    kept, dropped = stages.verify(case, found, Reader)
    for f in kept + dropped:
        findings.append({"source": f["source"], "stance": f["stance"], "quote": f["quote"], "note": f["note"],
                         "kept": f in kept})
    steps.append({"step": "Quote and check", "findings": findings,
                  "detail": "Code kept a finding only if its quote appears word for word in the source."
                            if found else "No source to read, so the model was not asked."})

    status = rules.evidence_status([{**f, "doc_type": "official"} for f in kept])
    harm = rules.HARM.get(topic, "Low")
    band_low, rule_low = rules.band(status, harm, "Low")
    band_rising, rule_rising = rules.band(status, harm, "Rising")
    steps.append({"step": "Band", "status": status, "topic": topic, "harm": harm,
                  "band_now": band_low, "rule_now": rule_low,
                  "band_if_rising": band_rising, "rule_if_rising": rule_rising,
                  "detail": "One post has no spread yet, so spread is taken as low. "
                            "The second band is what the same rules give if it starts rising.",
                  "meaning": ("Unsupported means none of the sources searched backs the claim. It is not a verdict "
                              "that the claim is false." if status == "Unsupported" else
                              "The status says what the sources searched say, never whether the claim is true."),
                  "harm_note": f"Harm comes from the topic ({topic.replace('_', ' ')}), as in the published rules: "
                               "how much damage the claim could do if it were false."})
    return {"steps": steps}


# Lambda entry point -------------------------------------------------------
def respond(status, body):
    # CORS headers are set by the Function URL configuration.
    return {"statusCode": status, "headers": {"content-type": "application/json"},
            "body": json.dumps(body, ensure_ascii=False)}


def code_ok(code):
    """With no code configured the box is open to anyone on the page, and the
    caps and the spending ceiling are the only limits."""
    want = os.environ.get("ACCESS_CODE_SHA256", "")
    if not want:
        return True
    got = hashlib.sha256((code or "").strip().encode()).hexdigest()
    return hmac.compare_digest(want, got)


def lambda_handler(event, context, model=None):
    http = event.get("requestContext", {}).get("http", {})
    if http.get("method") == "OPTIONS":
        return respond(204, {})
    if http.get("method") != "POST":
        return respond(405, {"error": "Use POST."})
    headers = {k.lower(): v for k, v in (event.get("headers") or {}).items()}
    if headers.get("origin") != ORIGIN:
        return respond(403, {"error": "Requests are accepted only from the demo page."})
    try:
        raw = event.get("body") or "{}"
        if event.get("isBase64Encoded"):
            import base64
            raw = base64.b64decode(raw).decode()
        body = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return respond(400, {"error": "Send JSON."})
    if not code_ok(body.get("code")):
        return respond(401, {"error": "That access code is not right."})
    post = (body.get("post") or "").strip()
    if not post:
        return respond(400, {"error": "Paste a post first."})
    if len(post) > POST_LIMIT or len(body.get("source") or "") > SOURCE_LIMIT:
        return respond(400, {"error": f"Keep the post under {POST_LIMIT} and the source under {SOURCE_LIMIT} characters."})

    salt = os.environ.get("VISITOR_SALT", "")
    visitor = hashlib.sha256((salt + http.get("sourceIp", "")).encode()).hexdigest()[:16]
    try:
        taken = take_run(visitor)
    except Refused as r:
        return respond(r.status, {"error": r.message})

    model = model or Model()
    try:
        out = run(post, body.get("source") or "", model)
    except ModelUnavailable as e:
        give_back(taken)  # a run the model never answered does not count
        code, kind, _ = e.args[0]
        return respond(502, {"error": f"Could not reach the model ({code}{', ' + kind if kind else ''}). "
                                      "Nothing was charged. Please try again later.",
                             "usage": {**model.usage, "model": MODEL}})
    finally:
        settle(model.cost())
    out["usage"] = {**model.usage, "cost_usd": round(model.cost(), 4), "model": MODEL}
    return respond(200, out)
