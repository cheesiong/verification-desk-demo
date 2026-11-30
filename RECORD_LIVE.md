# Recording the live model run

Run once, from this folder, on a machine signed in to AWS with access to
Claude Sonnet 5 on Amazon Bedrock in ap-southeast-1. About 50 small calls,
well under US$1.

    python3 -m venv .venv
    .venv/bin/pip install "anthropic[bedrock]"
    rm -f out/live_cache.json
    DEMO_PROVIDER=bedrock AWS_REGION=ap-southeast-1 .venv/bin/python3 run_demo.py --live
    python3 record_live.py
    python3 evaluate.py --recording data/recorded_live.json
    ./build_page.sh

The first command prints the band of each narrative over the morning. Keep that
output, the evaluate.py output and out/live_cache.json's _meta block.

If the account has no in-Region access to the plain model ID (a 403 saying the
model "is not available for this account"), the global profile works instead:
add DEMO_MODEL=global.anthropic.claude-sonnet-5. The page then says the answers
came through the global profile, which may process requests outside Singapore.
