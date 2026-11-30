# Verification Desk demo

[![tests](https://github.com/cheesiong/verification-desk-demo/actions/workflows/tests.yml/badge.svg)](https://github.com/cheesiong/verification-desk-demo/actions/workflows/tests.yml)

**An independent demonstration with synthetic data.** It is not affiliated with or endorsed by any news organisation or agency. Tampines is a real Singapore town and is used only as a setting. The posts, accounts, agencies (including the National Water Board), notices and rumours are all invented.

Live page: https://cheesiong.github.io/verification-desk-demo/

This is a small working slice of a misinformation triage engine for a newsroom verification desk. It replays one fictional morning, from 09:00 to 13:00, of 30 social posts in English, Chinese and Malay. It shows what an editor would see at each moment.

It runs six steps: Collect, Extract, Group, Verify, Rank and Hand over. The model only reads and quotes. Code checks the model's work and sets the priority, and an editor makes every call.

## The model answers are real

The model answers on the page come from one live run of **Claude Sonnet 5 through the Anthropic API on 30 November 2026**. The run made 53 calls, with about 39,000 input and 5,200 output tokens, which comes to roughly US$0.13. They are stored in `data/recorded_live.json`. The page replays them, so it makes no calls of its own and costs nothing to keep online. The "Demo data" chip names the model, where it ran and the date.

Four live runs were made before this one was kept. Each run exposed a weakness, and the fix went into the prompts:

- **The model added real names that the posts never used.** It expanded an abbreviation into a real agency's name and brought in health systems from other countries. The prompts now say to use only the names in the post, and to describe any other body generically.
- **Opinions were marked as checkable.** A complaint with no checkable fact is now set aside.
- **A source that didn't mention the claim was read as a refutation.** The rule is now that a source refutes a claim only when it says the claim is false, or states a fact that can't be true at the same time.

Even with that rule, the model still read a routine maintenance notice as settling the water rumour. That notice has been taken out of the sample sources. It is a useful finding for a real build: a test set needs official pages that sit near a claim without addressing it.

## Run it

You need Python 3.9 or later and nothing else. There are no network calls and no credentials.

    python3 run_demo.py --quote-test     # replays the morning, writes out/console.html
    python3 evaluate.py --quote-test     # prints precision, lead time and misses
    ./build_page.sh                      # rebuilds docs/index.html, the public page

Then open `out/console.html` in a browser. The page runs on a live clock. The morning plays itself at one 10-minute step every 30 seconds, holds at 13:00 for 3 minutes, then starts again from 09:00. Anyone who opens the page sees events arrive without pressing anything. Click the clock to step through time yourself.

`--quote-test` adds one planted test finding, explained below. Leave it out to see the model's answers alone.

### Calling the model yourself

    python3 -m venv .venv
    .venv/bin/pip install "anthropic[bedrock]"
    DEMO_MODEL=claude-sonnet-5 .venv/bin/python3 run_demo.py --live
    .venv/bin/python3 record_live.py

The SDK finds your Anthropic credential itself. Keep it in your shell or the `ant` CLI, never in a file in this folder. `DEMO_PROVIDER=bedrock` calls Claude Sonnet 5 on Amazon Bedrock instead (see `RECORD_LIVE.md`). Answers are cached in `out/live_cache.json`, so a second run is free. Live answers vary from run to run.

Live calls follow the same rules as the design's model gateway:
- The model has no tools.
- Post text, image text and source text go into the prompt fenced as data and cut to a set length.
- Every call has a time limit, and every answer must match a JSON schema.
- An answer that fails is retried once and then set aside, never guessed. A refusal is set aside too.

## Testing

    python3 -m pip install -r requirements-dev.txt
    python3 -m pytest

The suite has 231 tests and runs in about a second. It makes no network calls and spends nothing: a guard fails any test that tries to open a connection, and the model, the web search and the AWS counters table are replaced by scripted stand-ins. GitHub Actions runs it on Python 3.9, 3.12 and 3.13 for every push.

**Unit tests**
- `test_rules.py`: harm by topic, every spread signal and level, every evidence status, and the full band table, including "false does not mean urgent".
- `test_stages.py`: duplicate posts reuse one model answer but still count, grouping, keyword search, the quote check (exact quotes kept, invented, shortened or empty quotes rejected) and the notice reference lookup.
- `test_pipeline.py`: time-aware evidence (no post or source before it existed), the desk's capacity cap, alerts staying open until an editor closes them, and the funnel counts.
- `test_llm.py`: input fenced as data, the recorded replay, and the live client's gateway rules (no tools, a JSON schema, one retry and then set aside, cached answers), with the SDK replaced by a stand-in.
- `test_tryit_handler.py`: every guard of the "Try your own post" function, checked before any model call: method, origin, request size, the optional access code, 10 runs per visitor, 30 a day, the US$20 ceiling, counts given back when a run is refused or the model cannot be reached, and nothing the visitor typed being stored. Also the web search keeping only page text from gov.sg and turning every failure into a plain note.

**Use case tests**
- `test_scenarios.py` replays the morning and checks each moment in "What to look for": Watch at 09:10, the alert at 09:20 and why it fired, 160 minutes of lead time, the fake notice reference, the planted quote rejected, Contradicted at 11:40, the bank rumour matched to its fact check, rents only logged, the flu batch held on Watch, and the shift review numbers. It also checks rules that must hold at every step: never more alerts than the cap, every kept quote found word for word in its source.
- `test_tryit_scenarios.py` runs typical visitor posts end to end: a claim no source covers, the water rumour against a gov.sg page or a pasted report, a made-up quote rejected, news sites blocking the search, and an opinion set aside.
- `test_cli.py` runs the commands above and checks that `build_page.sh` rebuilds `docs/index.html`, the live page, byte for byte. The page and the code cannot drift apart.

Four tests are marked as expected failures. They record one known gap in the "Try your own post" function: a request whose JSON is not an object, or whose post is not text, gets a server error instead of a clear "bad request". It is refused before any counter or model call, so it costs nothing.

## Try your own post

`tryit/` is a small AWS Lambda function behind the page's "Try your own post" button. A visitor pastes a post. The function then runs the same steps on it with Claude Sonnet 5:
- The model extracts the claim.
- A live public web search looks for what official Singapore Government sites (gov.sg) say about the claim. This is its own step and its own call, which may use the search tool and nothing else. The model's written answer is thrown away. What is kept is the page text the search service returned word for word, with each page's title and link. Singapore's main news sites block the search service's crawler, so they are not searched, and that choice is respected. A visitor who wants to check against a news report adds it as their own source.
- A visitor can also add a source of their own, for a page the search cannot reach or to test the engine. Demo sources are used only when they share the claim's topic words.
- The model quotes each source in a call with no tools, and plain code checks each quote against the source text.
- The rules set the band.

It is open to anyone on the page, with these guards checked before any model call:
- Requests accepted only from this page.
- 10 runs per visitor and 30 runs a day.
- A spending counter that switches it off at US$20. Each run costs about US$0.03 to 0.08, most of it the search results the model reads.

Nothing the visitor types is stored. `tryit/DEPLOY.md` has the steps, and `tryit/teardown.sh` removes everything.

## What to look for

- **09:10, Watch.** The Tampines water notice is on Watch from its first posts, with no trusted source supporting it.
- **09:20, Alert.** The rule that fires is an unsupported claim on a high-harm topic whose spread is rising. The topic is public health, posting is accelerating, and the claim has crossed two platforms and two languages. The number of posts is not the trigger. Peak reach is at 12:00, so the alert comes 160 minutes before it.
- **The reference check.** The posts cite notice NWB-URGENT-07. Plain code looks it up on the agency's (fictional) notices page and doesn't find it. The card says so as a clue for the editor. It doesn't change the status, because a missing reference is a reason to look, not proof.
- **The planted test.** One finding was added on purpose to the model's real answers. It quotes a sentence that isn't in the source. The quote check rejects it, and the console labels it "Planted test". Without that check the case would have been marked "Contradicted" on a made-up basis. The live run itself produced no false quote, so the test is planted to show the check working. It is in `data/quote_check_test.json`.
- **11:40, Contradicted.** The agency publishes a clarification and the status changes to "Contradicted", with the official quote. If someone has taken the case, that person is told, and nobody else is pinged. The gap between 09:20 and 11:40 is the value of early warning.
- **10:00, the bank rumour.** It matches an existing fact check and is alerted, with the old fact check attached.
- **Rents rose 40 per cent.** Contradicted by official figures, but low spread and medium harm, so it is only logged. False does not mean urgent.
- **Flu vaccine batch.** High harm but hardly spreading, so it stays on Watch and never reaches the desk. `evaluate.py` reports it as "not alerted". That is the trade-off the spread thresholds control.

`evaluate.py` gives a precision of 100% (2 of 2 alerts were worth checking) and lead times of 160 and 30 minutes. With five narratives, these numbers show the method. They are not a performance claim.

## How it maps to a production design

| Step | Demo file | Production on AWS |
|---|---|---|
| 1 Collect | `data/posts.json` | Collectors and licensed feeds into a stream, raw copies in S3 |
| 2 Extract | `triage/stages.py` extract, `triage/llm.py` | Claude Sonnet 5 on Amazon Bedrock, through a model gateway |
| 3 Group | `triage/stages.py` cluster | Multilingual embeddings in OpenSearch |
| 4 Verify | `triage/stages.py` BM25, verify and reference lookup | OpenSearch hybrid search, then the model quotes each source and code checks the quote, in a Step Functions workflow |
| 5 Rank | `triage/rules.py`, `triage/pipeline.py` | Same rules, versioned and stored with each case. The cap and sticky alerts live in the case service on Aurora PostgreSQL |
| 6 Hand over | `out/console.html` | Editor console on ECS, one chat alert per case through SQS and a notifier Lambda |

## What is real and what is simplified

**Real**
- All of these run as code: clustering, retrieval, the quote check, the reference lookup, the rubric, the capacity cap, time-aware evidence (a source can't be used before it was published) and the evaluation script.
- The model calls come from one live run. The extraction, the quoted findings and the suggested checks were all recorded from it.

**Simplified**
- Clustering uses word overlap instead of embeddings, so the North Line rumour shows as two items.
- Reach is a simple decay model.
- The rule thresholds were set by hand for this sample.
- Existing fact checks go through the same retrieval and quote step as other sources. A production design would find them by search and have an editor confirm the match.

**Scaled down**
- The desk cap is 3 alerts for this five-narrative morning, instead of 30 a day.
- Alerts already sent keep their place. New ones beyond the cap wait on Watch.

**Not in the sample**
- Images and video appear as text already read from them.
- No post carries a prompt injection attempt.
- The live run drafted no suggested checks for the water card, so that card has none.

## The console

`out/console.html` is one self-contained file. It has no network calls, no build step and nothing to install. Everything it shows comes from the pipeline run that wrote it. The public copy asks search engines not to index it.

- **Queue and case view.** Every narrative shows its priority, evidence status, harm, spread, languages, posts and owner. The case view explains why the engine put it there. Its tabs cover Evidence (quotes grouped by source, with each source opening with the quote highlighted), Spread, Posts, Rubric and Activity.
- **Editor actions.** You can take a case, keep watching, dismiss, change priority with a reason, close with an outcome, or add a note. "Acting as" switches between desk seats. Actions live only in the open page.
- **Audit trail, Intake and Shift review.** The shift review opens at 13:00 and shows precision, lead time and misses, computed the same way as `evaluate.py`.

Each colour has one meaning:
- Red is an alert that needs someone now.
- Orange is Watch or caution.
- Blue is something you can click.

Evidence status, harm and spread are never coloured. The status is "Unsupported" or "Contradicted", never "false": it describes the evidence, not the truth.

On Apple devices the page uses the system font. Elsewhere it uses Inter, embedded from `fonts/` under the SIL Open Font License.

## Licence

The code is under the MIT licence (`LICENSE`). The fonts in `fonts/` are under the SIL Open Font License (`fonts/OFL.txt`).
