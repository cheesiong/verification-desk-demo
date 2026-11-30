#!/bin/sh
# Rebuilds the public page (docs/index.html) from the recorded live run.
set -e
cd "$(dirname "$0")"
python3 run_demo.py --public --quote-test --recording data/recorded_live.json --tryit-url https://2q5i74tro74euucjpr4hmm6mfu0ytnqy.lambda-url.ap-southeast-1.on.aws/ --tryit-open
cp out/console.html docs/index.html
echo "Wrote docs/index.html"
