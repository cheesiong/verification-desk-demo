"""Replays the sample morning in 10-minute steps and writes the editor console.

    python3 run_demo.py            # offline replay, writes out/console.html
    python3 run_demo.py --live     # same pipeline, calling Claude (needs ANTHROPIC_API_KEY)
"""
import json
import sys
from pathlib import Path
from triage import llm as llm_mod, pipeline, rules

HERE = Path(__file__).parent
START_HOUR, END_MIN, STEP = 9, 240, 10
# The proposal caps the desk at 30 alerts a day. This sample morning has five
# narratives instead of about 200 a day, so the cap is scaled down to 3.
CAPACITY, PLANNED_CAP = 3, 30


def clock(m):
    return f"{START_HOUR + m // 60:02d}:{m % 60:02d}"


def build(live=False, recording=None, quote_test=False):
    posts = json.loads((HERE / "data/posts.json").read_text(encoding="utf-8"))
    evidence = json.loads((HERE / "data/evidence.json").read_text(encoding="utf-8"))
    llm = (llm_mod.LiveLLM(HERE / "out/live_cache.json") if live
           else llm_mod.RecordedLLM(HERE / (recording or "data/recorded_live.json"),
                                    HERE / "data/quote_check_test.json" if quote_test else None))
    # The agency notices channel for the reference lookup. Optional: without
    # the file the lookup is off and the replay is unchanged.
    reg_path = HERE / "data/notice_registry.json"
    registry = json.loads(reg_path.read_text(encoding="utf-8")) if reg_path.exists() else None
    ticks, first_alert, history = [], {}, {}
    for now in range(0, END_MIN + 1, STEP):
        state = pipeline.run(posts, evidence, llm, now, CAPACITY, set(first_alert), registry)
        for c in state["cases"]:
            if c["band"] == "ALERT":
                first_alert.setdefault(c["key"], now)
            history.setdefault(c["key"], []).append([now, c["reach_rate"]])
            c["first_alert"] = first_alert.get(c["key"])
        ticks.append(state)
    if llm.missing:
        print("WARNING: no recording for", sorted(set(llm.missing)))
    if getattr(llm, "set_aside", None):
        print("WARNING: set aside after one retry (no usable answer):", sorted(set(llm.set_aside)))
    data = {"start_hour": START_HOUR, "step": STEP, "capacity": CAPACITY, "planned_cap": PLANNED_CAP,
            "ticks": ticks, "history": history, "first_alert": first_alert,
            "mode": mode_of(llm, live)}
    data["console"] = console_extras(data, posts, evidence, llm)
    return data


def mode_of(llm, live):
    if live:
        return f"live model ({llm.model}, {llm.where})"
    about = getattr(llm, "about", None)
    if about:
        return f"recorded from a live run of {about['model']} on {about['where']}, {about['date']}"
    return "recorded responses"


def console_extras(data, posts, evidence, llm):
    """Extra read-only material for the editor console. Nothing here changes
    the pipeline result; it exposes inputs and rubric the console displays."""
    stream = []
    for p in posts:
        e = llm.extract(p)  # same answer the pipeline used (recorded, or cached in live mode)
        stream.append({"id": p["id"], "t": p["t"], "platform": p["platform"], "author": p["author"],
                       "followers": p["followers"], "text": p["text"], "image_text": p.get("image_text"),
                       "lang": e["lang"], "check_worthy": e["check_worthy"]})
    # The rubric as code, evaluated over every combination, so the console
    # shows the real rules rather than a copy of them.
    rubric = {s: {h: {lv: list(rules.band(s, h, lv)) for lv in ("Low", "Rising", "Surging")}
                  for h in ("High", "Medium", "Low")}
              for s in ("Unsupported", "Contradicted", "Disputed", "Already fact-checked", "Supported")}
    # Hindsight review, computed exactly as evaluate.py does. Only meaningful
    # once the whole morning has been replayed.
    gold = json.loads((HERE / "data/gold.json").read_text(encoding="utf-8"))
    final = {c["key"]: c for c in data["ticks"][-1]["cases"]}
    alerted = []
    for k, t in data["first_alert"].items():
        peak_t = max(data["history"][k], key=lambda x: x[1])[0]
        alerted.append({"key": k, "name": gold.get(k, {}).get("name", k), "first_alert": t, "peak": peak_t,
                        "lead": peak_t - t, "worth_checking": gold.get(k, {}).get("worth_checking")})
    missed = [{"key": k, "name": g["name"], "band": final[k]["band"], "rule": final[k]["rule"]}
              for k, g in gold.items()
              if not k.startswith("_") and g["worth_checking"] and k not in data["first_alert"] and k in final]
    good = sum(1 for a in alerted if a["worth_checking"])
    review = {"alerted": alerted, "missed": missed, "good": good,
              "precision": good / max(1, len(alerted)),
              "judged": {k: g for k, g in gold.items() if not k.startswith("_")}}
    return {"posts": stream, "evidence": evidence, "rubric": rubric, "review": review,
            "harm_by_topic": rules.HARM}



def font_faces():
    """Inline the Inter subsets in fonts/ as data URLs, so the console stays one file with no network calls.
    Without the folder the page falls back to the system font stack."""
    import base64
    weights = {"Regular": 400, "Medium": 500, "SemiBold": 600, "Bold": 700}
    css = []
    for name, w in weights.items():
        f = HERE / "fonts" / f"Inter-{name}.woff2"
        if f.exists():
            b64 = base64.b64encode(f.read_bytes()).decode("ascii")
            css.append(f'@font-face{{font-family:Inter;font-style:normal;font-weight:{w};font-display:block;'
                       f'src:url(data:font/woff2;base64,{b64}) format("woff2")}}')
    return "\n".join(css)


if __name__ == "__main__":
    rec = sys.argv[sys.argv.index("--recording") + 1] if "--recording" in sys.argv else None
    data = build(live="--live" in sys.argv, recording=rec, quote_test="--quote-test" in sys.argv)
    if "--public" in sys.argv:
        # Built for the public web page: adds the independence statement to the
        # "Demo data" chip and the status line, and asks search engines not to index it.
        data["public"] = True
        if "--tryit-url" in sys.argv:
            # Shows the "Try your own post" button, which calls this function URL.
            data["tryit_url"] = sys.argv[sys.argv.index("--tryit-url") + 1]
            # --tryit-open: the function takes no access code, so the box asks for none.
            data["tryit_open"] = "--tryit-open" in sys.argv
        tpl_extra = '<meta name="robots" content="noindex, nofollow, noarchive">'
    else:
        tpl_extra = ""
    print("Mode:", data["mode"])
    out = HERE / "out"
    out.mkdir(exist_ok=True)
    (out / "timeline.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tpl = (HERE / "console_template.html").read_text(encoding="utf-8")
    tpl = tpl.replace("/*__FONTS__*/", font_faces())
    if tpl_extra:
        tpl = tpl.replace("<title>Verification Desk</title>", tpl_extra + "<title>Verification Desk (demo)</title>", 1)
    (out / "console.html").write_text(
        tpl.replace("/*__DATA__*/null", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")), encoding="utf-8")
    print("Band of each narrative over the morning (first tick it appears, then each change):")
    last = {}
    for t in data["ticks"]:
        for c in t["cases"]:
            sig = (c["band"], c["status"], c["spread"])
            if last.get(c["key"]) != sig:
                print(f"  {clock(t['now'])}  {c['band']:5}  {c['status']:20} harm={c['harm']:6} spread={c['spread']:7} {c['claim']}")
                last[c["key"]] = sig
    print("Wrote", out / "console.html")
