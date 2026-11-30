# Deploying "try your own post"

One Lambda function in ap-southeast-1 that calls Claude Sonnet 5 through the
Anthropic API. Run these steps on a machine signed in to your AWS account.
Never paste the API key or the access code into a chat or a file.

## 1. Create the API key and cap it (Anthropic Console)

1. Console > Settings > Workspaces: create a workspace, for example `verification-desk-demo`.
2. Set that workspace's monthly spend limit to US$20.
3. Create an API key in that workspace. Copy it.

## 2. Store the key in AWS (encrypted, never in a file)

    printf "Anthropic API key (not shown): "; stty -echo; read KEY; stty echo; echo
    printf %s "$KEY" | aws ssm put-parameter --region ap-southeast-1 \
      --name /verification-desk-demo/anthropic-api-key --type SecureString \
      --value file:///dev/stdin; KEY=

## 3. Deploy

    ./deploy.sh

It asks for an access code (press Return for none) and an email for the AWS budget alarm. It prints the function URL.

## 4. Switch the page on

    python3 run_demo.py --public --quote-test --tryit-url <function URL>
    cp out/console.html docs/index.html

## What it creates

A DynamoDB table of counters (on demand), the Lambda function (at most 2 runs
at once), its Function URL (only the Pages address may call it), an IAM role,
a 7-day log group, an S3 bucket holding the code bundle, and a US$5 monthly
AWS budget alarm.

## Guards

- No access code on the public demo (optional, set by deploy.sh). `update.sh` redeploys code changes without one.
- 10 runs per visitor per day, 50 runs per day in total. A visitor is one network address, so people in one office share a count.
- A spending counter in code: once recorded model cost reaches US$20, every
  request is refused. The workspace limit in step 1 is a second stop.
- Nothing the visitor types is stored or logged.

## Cost

About US$0 while idle. About US$0.03 to 0.08 per run: up to two web searches at
US$0.01 each, the search results the model reads, and four short checking
calls. Worst case at the caps, about US$4 a day, and never more than US$20 in
total. The web search tool must be allowed for the workspace in the Anthropic
Console (it is on by default). If it is off, runs still work, with a note that
the search could not run.

## Removing it

    ./teardown.sh

Then revoke the API key in the Anthropic Console.
