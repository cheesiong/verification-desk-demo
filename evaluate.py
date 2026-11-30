"""Scores the replay against editor judgement in data/gold.json.

Three numbers the desk would track:
  precision at capacity  share of alerted narratives an editor says were worth checking
  lead time              minutes between the first alert and the narrative's peak reach
  misses                 narratives worth checking that never reached Alert
This is a harness on five sample narratives, so the numbers illustrate the
method. They are not a performance claim.
"""
import json
from pathlib import Path
import sys
from run_demo import build, clock

gold = json.loads((Path(__file__).parent / "data/gold.json").read_text(encoding="utf-8"))
rec = sys.argv[sys.argv.index("--recording") + 1] if "--recording" in sys.argv else None
data = build(recording=rec, quote_test="--quote-test" in sys.argv)
alerted = data["first_alert"]
good = [k for k in alerted if gold[k]["worth_checking"]]
print(f"Alerted narratives: {len(alerted)}; worth checking per editor: {len(good)}")
print(f"Precision at capacity {data['capacity']}: {len(good) / max(1, len(alerted)):.0%}")
for k, t in alerted.items():
    peak_t = max(data["history"][k], key=lambda x: x[1])[0]
    print(f"  {gold[k]['name']}: first alert {clock(t)}, peak reach {clock(peak_t)}, lead time {peak_t - t} min")
final = {c["key"]: c for c in data["ticks"][-1]["cases"]}
for k, g in gold.items():
    if k.startswith("_") or not g["worth_checking"] or k in alerted:
        continue
    print(f"  Not alerted: {g['name']} (ended the morning as {final[k]['band']}: {final[k]['rule']})")
