#!/bin/sh
# Rebuilds the public page (docs/index.html) from the recorded live run.
set -e
cd "$(dirname "$0")"
python3 run_demo.py --public --quote-test --recording data/recorded_live.json
cp out/console.html docs/index.html
echo "Wrote docs/index.html"
