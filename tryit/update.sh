#!/bin/sh
# Updates the deployed function with the code in this folder, without asking
# anything. Keeps the alarm email and other settings from the first deploy.
# ACCESS_CODE_SHA256 empty (the default here) means no access code.
set -e
cd "$(dirname "$0")"
REGION=${AWS_REGION:-ap-southeast-1}
STACK=${STACK:-verification-desk-demo}
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
BUCKET="$STACK-code-$ACCOUNT-$REGION"
BUILD=$(mktemp -d)
cp handler.py "$BUILD/"; cp -R ../triage "$BUILD/triage"; mkdir "$BUILD/data"; cp ../data/evidence.json "$BUILD/data/"
find "$BUILD" -name __pycache__ -prune -exec rm -rf {} +
(cd "$BUILD" && zip -qr bundle.zip .)
KEY="tryit-$(shasum -a 256 "$BUILD/bundle.zip" | cut -c1-12).zip"
aws s3 cp "$BUILD/bundle.zip" "s3://$BUCKET/$KEY" --region "$REGION" >/dev/null
aws cloudformation deploy --region "$REGION" --stack-name "$STACK" --template-file template.yaml \
  --capabilities CAPABILITY_IAM --parameter-overrides CodeBucket="$BUCKET" CodeKey="$KEY" \
  AccessCodeSha256="${ACCESS_CODE_SHA256:-}" PerVisitorPerDay="${PER_VISITOR:-10}" PerDay="${PER_DAY:-30}"
rm -rf "$BUILD"
echo "Updated."
