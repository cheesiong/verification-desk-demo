"""Turns the answers of one live run into a recording the offline replay can use.

    DEMO_PROVIDER=bedrock python3 run_demo.py --live   # calls the model, fills out/live_cache.json
    python3 record_live.py                             # writes data/recorded_live.json
    python3 run_demo.py --recording data/recorded_live.json

The recording holds the model's answers exactly as they came back. Nothing is
edited, so the replay shows real model output while staying free and
repeatable. Answers set aside in the live run (no usable answer after one
retry) stay set aside.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
cache = json.loads((HERE / "out/live_cache.json").read_text(encoding="utf-8"))
meta = cache.get("_meta")
if not meta:
    sys.exit("out/live_cache.json has no _meta block. Run run_demo.py --live first.")
rec = {"_about": meta, "extract": {}, "stance": {}, "brief": {}}
for key, val in cache.items():
    if key == "_meta":
        continue
    kind, rest = key.split("::", 1)
    if kind == "extract":
        if not val["claims"]:
            val = {**val, "check_worthy": False}
        rec["extract"][rest] = val
    elif kind == "stance":
        rec["stance"][rest] = val["findings"]
    elif kind == "brief":
        rec["brief"][rest] = val["checks"]
out = HERE / "data/recorded_live.json"
out.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"Wrote {out}: {len(rec['extract'])} extractions, {len(rec['stance'])} source readings, "
      f"{len(rec['brief'])} suggested-check drafts, from {meta['model']} ({meta['where']}) on {meta['date']}")
